#!/usr/bin/env python3
"""Train Full-Structure Interface-Outward AllostericEquiRefiner (`FR-E` series).

Key features:
  - Partial-`gt_mask`-safe loss across all N residues:
      * GT-supervised terms strictly mask by `gm = gt_mask & valid_mask`:
          L_contact_f1 (4-atom 5A F1 + 0.35 * CB 8A F1) + L_fape_iface (5x on CDR-H3 & <6A contacts)
          + L_fape_local_intra (K=16 local 5-atom FAPE) + L_distal_dock + L_eq_id
      * GT-free physics/elastic terms cover 100% of `valid_mask` (even ~gt_mask):
          L_elastic_strain (shell-graded intra-partner coherence) + L_clash_all (inter T5 + intra non-bonded)
          + L_cov_full (adaptive d_CN preservation across all N-1 bonds) + (1 - w_eq) * L_mpnn
  - 4-Branch physical training mixture on Train(833) ONLY (zero external data):
      35% raw EDM | 25% symmetric bidirectional rigid+Fv | 22% surgical single-loop clash ("Loop-Fix") | 18% equilibrium fixed-point
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dhn_jit.geometry.se3 import (  # noqa: E402
    _so3_exp_batch,
    apply_se3,
    augment_antigen_se3,
    backbone_frames,
    backbone_geometry_loss,
    build_gt_interface_mask,
    build_virtual_cb,
    canonicalize_decoy_ensemble,
    compute_epitope_rigid_target,
    compute_irmsd,
    kabsch_transform,
    sample_gt_basin_input,
)
from dhn_jit.models.allosteric_equi_refiner import (  # noqa: E402
    AllostericEquiRefiner,
    apply_relative_peptide_closure,
    infer_subchains_and_roles,
    reconstruct_exact_rigid_frames,
)
from dhn_jit.training.recovery import atomic_json  # noqa: E402
from eval_metrics_v2 import (  # noqa: E402
    K_IFACE,
    compute_single_metrics,
    eval_anti_goodhart_gates,
    summarize_eval_rows,
)
from extract_mpnn_force_cache import _load_mpnn  # noqa: E402
from train_force_refiner import (  # noqa: E402
    _collate_refiner_batch,
    _flat_items_from_cache,
    compute_batched_gt_free_forces,
    compute_mpnn_manifold_loss,
    compute_soft_fnat_f1_loss,
)


@torch.no_grad()
def build_covalent_complete_native(
    gt: torch.Tensor,            # [L, 4, 3]
    gt_mask: torch.Tensor,       # [L]
    decoy0: torch.Tensor,        # [L, 4, 3]
    ct: torch.Tensor,            # [L]
    pb: torch.Tensor,            # [L-1]
    chain_ids: Sequence[str],
) -> torch.Tensor:
    """Create covalent-complete native template x1_full for Train(833) Loop-Fix & Equilibrium augmentations.

    Never alters `gt_mask` supervision flags; only fills missing `~gt_mask` scaffold segments by Kabsch-aligning
    decoy0 subchains onto resolved `gt_mask` atoms of the same subchain, followed by splice closure.
    """
    if bool(gt_mask.all().item()):
        return gt.clone()
    L = gt.shape[0]
    x_full = decoy0.clone()
    # Global fallback transform onto resolved GT atoms
    if int(gt_mask.sum().item()) >= 4:
        Rg, tg = kabsch_transform(decoy0[None, :, 1, :], gt[None, :, 1, :], mask=gt_mask.unsqueeze(0))
        x_full = apply_se3(decoy0.unsqueeze(0), Rg, tg)[0]
    # Per-chain alignment onto each chain's resolved GT atoms
    for ucid in sorted(set(chain_ids)):
        cm = torch.tensor([c == ucid for c in chain_ids], dtype=torch.bool)
        cm_gt = cm & gt_mask
        if int(cm_gt.sum().item()) >= 4:
            Rc, tc = kabsch_transform(decoy0[None, :, 1, :], gt[None, :, 1, :], mask=cm_gt.unsqueeze(0))
            xc = apply_se3(decoy0.unsqueeze(0), Rc, tc)[0]
            x_full = torch.where(cm[:, None, None], xc, x_full)
    # Overwrite resolved residues with exact crystal coords, then gently heal splice junctions ONLY on ~gt_mask
    out = torch.where(gt_mask[:, None, None], gt, x_full)
    vm1 = torch.ones((1, L), dtype=torch.bool)
    # Lock resolved residues after splice closure so crystal coords never shift
    for _ in range(3):
        closed = apply_relative_peptide_closure(out.unsqueeze(0), out.unsqueeze(0), pb.unsqueeze(0), vm1, step_size=0.35, n_steps=1)[0]
        out = torch.where(gt_mask[:, None, None], gt, closed)
    return out


def _build_complete_templates_per_complex(tr_items: List[Dict[str, Any]]) -> None:
    cache: Dict[str, torch.Tensor] = {}
    for it in tr_items:
        ck = it["complex_key"]
        if ck not in cache:
            cache[ck] = build_covalent_complete_native(
                it["gt"].float(),
                it["gt_mask"].bool(),
                it["decoy"].float(),
                it["chain_type"].long(),
                it["peptide_bond_mask"].bool(),
                it["chain_ids"],
            )
        it["x1_full"] = cache[ck]


@torch.no_grad()
def perturb_single_loop_clash(
    x_nat: torch.Tensor,     # [L, 4, 3]
    ct: torch.Tensor,        # [L]
    cdr: torch.Tensor,       # [L]
    valid: torch.Tensor,     # [L]
    pb: torch.Tensor,        # [L-1]
    chain_ids: Sequence[str],
    rng: random.Random,
    return_mask: bool = False,
) -> Any:
    """Create a realistic localized single-loop steric/conformational mismatch on x1_full (keeping 85% iface native)."""
    L = x_nat.shape[0]
    dev = x_nat.device
    meta = infer_subchains_and_roles(x_nat.unsqueeze(0), ct.unsqueeze(0), cdr.unsqueeze(0), valid.unsqueeze(0), pb.unsqueeze(0), [chain_ids])
    r7 = meta["role7"][0]
    d_inter = meta["d_inter_cb"][0]

    # Candidate contiguous loop islands
    cands: List[Tuple[int, int, int]] = []  # (start, end, weight)
    # CDR-H3 / CDR-L3 / CDR1-2
    for target_r, w in [(1, 6), (3, 3), (2, 2), (4, 2)]:
        m = (r7 == target_r) & valid
        s = None
        for i in range(L + 1):
            ok = (i < L) and bool(m[i].item()) and (s is None or chain_ids[i] == chain_ids[s])
            if ok and s is None:
                s = i
            elif (not ok) and s is not None:
                if i - s >= 4:
                    cands.append((s, i, w))
                s = i if (i < L and bool(m[i].item())) else None
    # Epitope loops (<7.5 A)
    m_ep = (ct == 1) & (d_inter < 7.5) & valid
    s = None
    for i in range(L + 1):
        ok = (i < L) and bool(m_ep[i].item()) and (s is None or chain_ids[i] == chain_ids[s])
        if ok and s is None:
            s = i
        elif (not ok) and s is not None:
            if i - s >= 4:
                cands.append((s, i, 3))
            s = i if (i < L and bool(m_ep[i].item())) else None

    if not cands:
        x_fb = augment_antigen_se3(x_nat.unsqueeze(0), ct.unsqueeze(0), valid.unsqueeze(0), prob=1.0, rad_min=-0.25, rad_max=0.25, tan_std=0.25, rot_deg=1.5)[0]
        return (x_fb, valid.clone()) if return_mask else x_fb

    weights = [c[2] for c in cands]
    s_idx, e_idx, _ = rng.choices(cands, weights=weights, k=1)[0]
    if e_idx - s_idx > 12:
        mid = (s_idx + e_idx) // 2
        s_idx = mid - 5
        e_idx = mid + 6

    x_out = x_nat.clone()
    # Keep global rigid pose exact for surgical Loop-Fix when return_mask=True; mild jitter only in legacy val call
    if (not return_mask) and rng.random() < 0.6:
        x_out = augment_antigen_se3(x_out.unsqueeze(0), ct.unsqueeze(0), valid.unsqueeze(0), prob=1.0, rad_min=-0.18, rad_max=0.18, tan_std=0.12, rot_deg=0.8)[0]

    ca = x_out[:, 1, :]
    is_ag_loop = int(ct[s_idx].item()) == 1
    partner_m = valid & (ct == (0 if is_ag_loop else 1))
    loop_center = ca[s_idx:e_idx].mean(dim=0)
    if partner_m.any():
        partner_near = partner_m & ((ca - loop_center).norm(dim=-1) < 12.0)
        p_c = ca[partner_near].mean(dim=0) if partner_near.any() else ca[partner_m].mean(dim=0)
        inward_dir = (p_c - loop_center)
        inward_dir = inward_dir / inward_dir.norm().clamp_min(1e-6)
    else:
        inward_dir = x_out.new_tensor([1.0, 0.0, 0.0])

    # Random orthogonal tangent direction
    rnd_v = torch.randn(3, device=dev)
    rnd_v = rnd_v - (rnd_v * inward_dir).sum() * inward_dir
    tan_dir = rnd_v / rnd_v.norm().clamp_min(1e-6)
    # 55% inward/tangential clash-inducing push, 45% outward retraction
    sign_in = 1.0 if rng.random() < 0.55 else -0.7
    mag_t = rng.uniform(0.75, 1.75)
    dt_peak = mag_t * (sign_in * 0.7 * inward_dir + 0.7 * tan_dir)
    rot_axis = torch.randn(3, device=dev)
    rot_axis = rot_axis / rot_axis.norm().clamp_min(1e-6)
    om_peak = rot_axis * (rng.uniform(4.0, 11.0) * math.pi / 180.0)

    u_w = torch.zeros((1, L, 3), device=dev)
    th_w = torch.zeros((1, L, 3), device=dev)
    sl = max(0, s_idx - 1)
    sr = min(L - 1, e_idx)
    span = max(2, sr - sl)
    for p in range(s_idx, e_idx):
        tau = float(p - sl) / float(span)
        arch = math.sin(math.pi * tau) ** 2
        u_w[0, p] = arch * dt_peak
        th_w[0, p] = arch * om_peak

    x_pert = reconstruct_exact_rigid_frames(x_out.unsqueeze(0), u_w, th_w, valid.unsqueeze(0))
    x_pert = apply_relative_peptide_closure(x_pert, x_out.unsqueeze(0), pb.unsqueeze(0), valid.unsqueeze(0), step_size=0.35, n_steps=3)[0]
    if not return_mask:
        return x_pert
    loop_m = torch.zeros(L, dtype=torch.bool, device=dev)
    loop_m[s_idx:e_idx] = True
    d_to_loop = torch.cdist(ca, ca[loop_m]).amin(dim=-1)
    relax_m = valid & (loop_m | ((ct == ct[s_idx]) & (d_to_loop < 10.0)))
    return x_pert, relax_m


def compute_soft_cb_f1_loss(
    pred_bb: torch.Tensor,
    gt_bb: torch.Tensor,
    chain_type: torch.Tensor,
    aatype: torch.Tensor,
    gt_mask: torch.Tensor,
    sample_weights: torch.Tensor,
    tau: float = 0.50,
    cutoff: float = 8.0,
) -> torch.Tensor:
    """Differentiable virtual-Cbeta @ 8A F1 loss aligned with eval_metrics_v2 `cb_f1`."""
    B = pred_bb.shape[0]
    cb_pr = build_virtual_cb(pred_bb)
    cb_gt = build_virtual_cb(gt_bb).detach()
    has_cb = gt_mask & (aatype != 5) & (aatype < 20)
    losses = []
    for b in range(B):
        ab = (chain_type[b] == 0) & has_cb[b]
        ag = (chain_type[b] == 1) & has_cb[b]
        if (not ab.any()) or (not ag.any()):
            losses.append(pred_bb.new_zeros(()))
            continue
        d_nat = torch.cdist(cb_gt[b, ab], cb_gt[b, ag], compute_mode="donot_use_mm_for_euclid_dist")
        nat = (d_nat < cutoff).float()
        n_nat = nat.sum()
        if n_nat < 1.0:
            losses.append(pred_bb.new_zeros(()))
            continue
        d_pr = torch.sqrt(((cb_pr[b, ab].unsqueeze(1) - cb_pr[b, ag].unsqueeze(0)).square().sum(dim=-1)) + 1e-12)
        p_pr = torch.sigmoid((cutoff - d_pr) / tau)
        tp = (p_pr * nat).sum()
        f1 = (2.0 * tp + 1e-4) / (n_nat + p_pr.sum() + 1e-4)
        losses.append(1.0 - f1)
    st = torch.stack(losses)
    sw = sample_weights.to(dtype=st.dtype, device=st.device)
    return (st * sw).sum() / sw.sum().clamp_min(1.0)


def compute_weighted_interface_fape_all5(
    pred_bb: torch.Tensor,
    target_bb: torch.Tensor,
    active_mask: torch.Tensor,  # [B, N] & gm
    focus_mask: torch.Tensor,   # [B, N] subset of active_mask (CDR-H3 + <6A tight contacts)
    chain_type: torch.Tensor,
    sample_weights: torch.Tensor,
    clamp_dist: float = 10.0,
    length_scale: float = 10.0,
) -> torch.Tensor:
    """Weighted 5-atom FAPE upweighting inter-chain focus (CDR-H3 / tight contacts) by 5x, general inter by 3x."""
    B, N = pred_bb.shape[:2]
    dev = pred_bb.device
    R_p, t_p = backbone_frames(pred_bb)
    R_t, t_t = backbone_frames(target_bb)
    pts_p = torch.cat([pred_bb, build_virtual_cb(pred_bb).unsqueeze(-2)], dim=-2)
    pts_t = torch.cat([target_bb, build_virtual_cb(target_bb).unsqueeze(-2)], dim=-2)

    m_cnt = active_mask.sum(dim=1)
    m_max = max(1, int(m_cnt.max().item()))
    idx = torch.zeros((B, m_max), dtype=torch.long, device=dev)
    val = torch.zeros((B, m_max), dtype=torch.bool, device=dev)
    foc = torch.zeros((B, m_max), dtype=torch.bool, device=dev)
    ct_m = torch.zeros((B, m_max), dtype=torch.long, device=dev)
    for b in range(B):
        nz = torch.nonzero(active_mask[b], as_tuple=False).squeeze(-1)
        k = int(nz.numel())
        if k > 0:
            idx[b, :k] = nz
            val[b, :k] = True
            foc[b, :k] = focus_mask[b, nz]
            ct_m[b, :k] = chain_type[b, nz]

    b1 = torch.arange(B, device=dev).unsqueeze(1)
    Rm_p, tm_p, Pm_p = R_p[b1, idx], t_p[b1, idx], pts_p[b1, idx]
    Rm_t, tm_t, Pm_t = R_t[b1, idx], t_t[b1, idx], pts_t[b1, idx]

    dp = Pm_p[:, None, :, :, :] - tm_p[:, :, None, None, :]
    lp = torch.einsum("bfpax,bfxc->bfpac", dp, Rm_p)
    dt = Pm_t[:, None, :, :, :] - tm_t[:, :, None, None, :]
    lt = torch.einsum("bfpax,bfxc->bfpac", dt, Rm_t)
    err = torch.clamp(torch.sqrt((lp - lt).square().sum(dim=-1) + 1e-4), max=clamp_dist) / length_scale  # [B, M, M, 5]

    inter = ct_m.unsqueeze(2) != ct_m.unsqueeze(1)
    pair_foc = foc.unsqueeze(2) | foc.unsqueeze(1)
    w_pair = torch.where(inter & pair_foc, pred_bb.new_tensor(5.0), torch.where(inter, pred_bb.new_tensor(3.0), torch.where(pair_foc, pred_bb.new_tensor(1.5), pred_bb.new_tensor(1.0))))
    pm = (val.unsqueeze(2) & val.unsqueeze(1)).float() * w_pair
    pm5 = pm.unsqueeze(-1).expand_as(err)
    if sample_weights is not None:
        pm5 = pm5 * sample_weights.view(B, 1, 1, 1)
    return (err * pm5).sum() / pm5.sum().clamp_min(1.0)


def compute_local_intra_fape_all5(
    pred_bb: torch.Tensor,
    target_bb: torch.Tensor,
    ref_x0: torch.Tensor,
    chain_type: torch.Tensor,
    gm: torch.Tensor,
    sample_weights: torch.Tensor,
    k_loc: int = 16,
    clamp_dist: float = 4.0,
) -> torch.Tensor:
    """Sparse O(N * K_loc) intra-chain 5-atom local FAPE across ALL resolved `gm` residues (hinge-invariant)."""
    B, N = pred_bb.shape[:2]
    dev = pred_bb.device
    with torch.no_grad():
        ca0 = ref_x0[:, :, 1, :].detach()
        d0 = torch.cdist(ca0, ca0, compute_mode="donot_use_mm_for_euclid_dist")
        same_c = (chain_type.unsqueeze(2) == chain_type.unsqueeze(1)) & gm.unsqueeze(2) & gm.unsqueeze(1) & (d0 < 16.0)
        k = min(k_loc, N)
        neg_v, nbr = torch.topk(-d0.masked_fill(~same_c, 1e6), k=k, dim=-1)
        nbr_ok = (-neg_v) < 16.0
        nbr = torch.where(nbr_ok, nbr, 0)

    Rp, tp = backbone_frames(pred_bb)
    Rt, tt = backbone_frames(target_bb)
    ptsp = torch.cat([pred_bb, build_virtual_cb(pred_bb).unsqueeze(-2)], dim=-2)
    ptst = torch.cat([target_bb, build_virtual_cb(target_bb).unsqueeze(-2)], dim=-2)

    b2 = torch.arange(B, device=dev)[:, None, None]
    lp = torch.einsum("bnkax,bnxc->bnkac", ptsp[b2, nbr] - tp[:, :, None, None, :], Rp)
    lt = torch.einsum("bnkax,bnxc->bnkac", ptst[b2, nbr] - tt[:, :, None, None, :], Rt)
    err = torch.clamp(torch.sqrt((lp - lt).square().sum(dim=-1) + 1e-4), max=clamp_dist) / clamp_dist
    w = (nbr_ok & gm.unsqueeze(-1)).float().unsqueeze(-1).expand_as(err) * sample_weights.view(B, 1, 1, 1)
    return (err * w).sum() / w.sum().clamp_min(1.0)


def compute_shell_elastic_strain_loss(
    pred_bb: torch.Tensor,
    ref_x0: torch.Tensor,
    chain_type: torch.Tensor,
    cdr_mask: torch.Tensor,
    d_locus: torch.Tensor,
    valid: torch.Tensor,
    sample_weights: torch.Tensor,
    k_el: int = 16,
) -> torch.Tensor:
    """GT-free shell-graded intra-partner distance + relative-frame orientation strain across ALL `valid` residues."""
    B, N = pred_bb.shape[:2]
    dev = pred_bb.device
    with torch.no_grad():
        ca0 = ref_x0[:, :, 1, :].detach()
        d0_all = torch.cdist(ca0, ca0, compute_mode="donot_use_mm_for_euclid_dist")
        idx_s = torch.arange(N, device=dev)
        non_adj = (idx_s.unsqueeze(1) - idx_s.unsqueeze(0)).abs() >= 2
        same_p = (chain_type.unsqueeze(2) == chain_type.unsqueeze(1)) & valid.unsqueeze(2) & valid.unsqueeze(1) & non_adj.unsqueeze(0) & (d0_all < 12.0)
        k = min(k_el, max(1, N - 1))
        neg_v, nbr = torch.topk(-d0_all.masked_fill(~same_p, 1e6), k=k, dim=-1)
        d0_n = (-neg_v).clamp_max(12.0)
        nbr_ok = (-neg_v) < 12.0
        nbr = torch.where(nbr_ok, nbr, 0)

        k_res = torch.where(cdr_mask & (chain_type == 0), pred_bb.new_tensor(0.08), 0.20 + 0.80 * torch.sigmoid((d_locus - 10.0) / 3.0)) * valid.float()
        b2 = torch.arange(B, device=dev)[:, None, None]
        k_ij = 0.5 * (k_res.unsqueeze(-1) + k_res[b2, nbr]) * nbr_ok.float()
        R0, _ = backbone_frames(ref_x0.detach())
        R0_rel = torch.matmul(R0.unsqueeze(2).transpose(-2, -1), R0[b2, nbr])

    ca_p = pred_bb[:, :, 1, :]
    b2 = torch.arange(B, device=dev)[:, None, None]
    dp_n = torch.sqrt((ca_p.unsqueeze(2) - ca_p[b2, nbr]).square().sum(dim=-1) + 1e-12)
    dist_str = F.huber_loss(dp_n, d0_n, delta=0.15, reduction="none")

    Rp, _ = backbone_frames(pred_bb)
    Rp_rel = torch.matmul(Rp.unsqueeze(2).transpose(-2, -1), Rp[b2, nbr])
    near85 = (d0_n < 8.5) & nbr_ok
    rot_str = (Rp_rel - R0_rel).square().sum(dim=(-2, -1)) * near85.float()

    w_tot = k_ij * sample_weights.view(B, 1, 1)
    return ((dist_str + 0.25 * rot_str) * w_tot).sum() / w_tot.sum().clamp_min(1.0)


def compute_recall_balanced_fnat_loss(
    pred_bb: torch.Tensor,
    gt_bb: torch.Tensor,
    chain_type: torch.Tensor,
    gt_mask: torch.Tensor,
    sample_weights: torch.Tensor,
    w_recall: float = 0.0,
    cutoff: float = 5.0,
) -> torch.Tensor:
    """Symmetric 4-atom inter-chain contact F1 loss (with optional gentle recall blend)."""
    B = pred_bb.shape[0]
    losses = []
    for b in range(B):
        ab = (chain_type[b] == 0) & gt_mask[b]
        ag = (chain_type[b] == 1) & gt_mask[b]
        if (not ab.any()) or (not ag.any()):
            losses.append(pred_bb.new_zeros(()))
            continue
        with torch.no_grad():
            d_ca_gt = torch.cdist(gt_bb[b, ab, 1], gt_bb[b, ag, 1], compute_mode="donot_use_mm_for_euclid_dist")
            d_ca_pr = torch.cdist(pred_bb[b, ab, 1].detach(), pred_bb[b, ag, 1].detach(), compute_mode="donot_use_mm_for_euclid_dist")
            ab_keep = (d_ca_gt.amin(dim=1) < 16.0) | (d_ca_pr.amin(dim=1) < 16.0)
            ag_keep = (d_ca_gt.amin(dim=0) < 16.0) | (d_ca_pr.amin(dim=0) < 16.0)
        if (not ab_keep.any()) or (not ag_keep.any()):
            losses.append(pred_bb.new_zeros(()))
            continue
        gt_ab = gt_bb[b, ab][ab_keep].reshape(-1, 3)
        gt_ag = gt_bb[b, ag][ag_keep].reshape(-1, 3)
        pr_ab = pred_bb[b, ab][ab_keep].reshape(-1, 3)
        pr_ag = pred_bb[b, ag][ag_keep].reshape(-1, 3)
        with torch.no_grad():
            d_nat = torch.cdist(gt_ab, gt_ag, compute_mode="donot_use_mm_for_euclid_dist")
            nat = (d_nat < cutoff).float()
            n_nat = nat.sum()
        if n_nat < 1.0:
            losses.append(pred_bb.new_zeros(()))
            continue
        d_pr = torch.sqrt(((pr_ab.unsqueeze(1) - pr_ag.unsqueeze(0)).square().sum(dim=-1)) + 1e-12)
        p_rec = torch.sigmoid((cutoff - d_pr) / 0.30)
        rec = (p_rec * nat).sum() / n_nat
        p_f1 = torch.sigmoid((cutoff - d_pr) / 0.35)
        tp = (p_f1 * nat).sum()
        f1 = (2.0 * tp + 1e-4) / (n_nat + p_f1.sum() + 1e-4)
        losses.append(w_recall * (1.0 - rec) + (1.0 - w_recall) * (1.0 - f1))
    st = torch.stack(losses)
    sw = sample_weights.to(dtype=st.dtype, device=st.device)
    return (st * sw).sum() / sw.sum().clamp_min(1.0)


def compute_excess_inter_and_intra_clash_loss(
    pred_bb: torch.Tensor,
    gt_full_bb: torch.Tensor,
    chain_type: torch.Tensor,
    cdr_mask: torch.Tensor,
    d_locus: torch.Tensor,
    valid: torch.Tensor,
    gt_mask: torch.Tensor,
    aatype: torch.Tensor,
    sample_weights: torch.Tensor,
    inter_only: bool = False,
) -> torch.Tensor:
    """Strictly native-excess steric clash barrier: ZERO outward repulsion on crystal native contacts!"""
    B, N = pred_bb.shape[:2]
    dev = pred_bb.device
    atoms5 = torch.cat([pred_bb.float(), build_virtual_cb(pred_bb.float()).unsqueeze(-2)], dim=-2)
    with torch.no_grad():
        gt5 = torch.cat([gt_full_bb.detach().float(), build_virtual_cb(gt_full_bb.detach().float()).unsqueeze(-2)], dim=-2)
    has_cb = valid & (aatype != 5) & (aatype < 20)

    T5_inter = pred_bb.new_full((5, 5), 3.06)
    T5_inter[0, 3] = 2.66; T5_inter[3, 0] = 2.66; T5_inter[1, 1] = 3.61
    T5_inter[4, :4] = 2.80; T5_inter[:4, 4] = 2.80; T5_inter[4, 4] = 3.15

    T5_intra = pred_bb.new_full((5, 5), 2.85)
    T5_intra[0, 3] = 2.50; T5_intra[3, 0] = 2.50; T5_intra[1, 1] = 3.45
    T5_intra[4, :4] = 2.80; T5_intra[:4, 4] = 2.80; T5_intra[4, 4] = 3.05

    idx_s = torch.arange(N, device=dev)
    non_adj3 = (idx_s.unsqueeze(1) - idx_s.unsqueeze(0)).abs() >= 3
    act_zone = valid & ((d_locus <= 10.0) | (cdr_mask & (chain_type == 0)))

    per_b = []
    for b in range(B):
        e_b = pred_bb.new_zeros(())
        ab_m = (chain_type[b] == 0) & valid[b]
        ag_m = (chain_type[b] == 1) & valid[b]
        if ab_m.any() and ag_m.any():
            a_ab_all = atoms5[b, ab_m]; a_ag_all = atoms5[b, ag_m]
            with torch.no_grad():
                dp = torch.cdist(a_ab_all[:, 1].detach(), a_ag_all[:, 1].detach(), compute_mode="donot_use_mm_for_euclid_dist")
                nab = (dp < 14.0).any(dim=1); nag = (dp < 14.0).any(dim=0)
            if nab.any() and nag.any():
                a_ab = a_ab_all[nab]; a_ag = a_ag_all[nag]
                d = torch.sqrt(((a_ab[:, None, :, None, :] - a_ag[None, :, None, :, :]).square().sum(dim=-1)) + 1e-12)
                r_ok = torch.ones((a_ab.shape[0], 5), dtype=torch.bool, device=dev); r_ok[:, 4] = has_cb[b, ab_m][nab]
                c_ok = torch.ones((a_ag.shape[0], 5), dtype=torch.bool, device=dev); c_ok[:, 4] = has_cb[b, ag_m][nag]
                pm = r_ok[:, None, :, None] & c_ok[None, :, None, :]
                with torch.no_grad():
                    g_ab = gt5[b, ab_m][nab]; g_ag = gt5[b, ag_m][nag]
                    dg = torch.sqrt(((g_ab[:, None, :, None, :] - g_ag[None, :, None, :, :]).square().sum(dim=-1)) + 1e-12)
                    gm_pair = gt_mask[b, ab_m][nab][:, None, None, None] & gt_mask[b, ag_m][nag][None, :, None, None]
                    t_base = T5_inter.view(1, 1, 5, 5)
                    t_eff = torch.where(gm_pair, torch.minimum(t_base, (dg - 0.02).clamp_min(2.40)), t_base)
                e_b = e_b + (F.relu(t_eff - d) * pm.float()).square().sum() / 10.0

        if (not inter_only) and act_zone[b].any():
            with torch.no_grad():
                d_in = torch.cdist(atoms5[b, :, 1].detach(), atoms5[b, :, 1].detach(), compute_mode="donot_use_mm_for_euclid_dist")
                same_c = (chain_type[b].unsqueeze(1) == chain_type[b].unsqueeze(0)) & valid[b].unsqueeze(1) & valid[b].unsqueeze(0)
                pair_in = same_c & non_adj3 & (act_zone[b].unsqueeze(1) | act_zone[b].unsqueeze(0)) & (d_in < 6.5)
                ii, jj = torch.nonzero(torch.triu(pair_in, diagonal=1), as_tuple=True)
            if ii.numel() > 0:
                a_i = atoms5[b, ii]; a_j = atoms5[b, jj]
                d_ij = torch.sqrt(((a_i[:, :, None, :] - a_j[:, None, :, :]).square().sum(dim=-1)) + 1e-12)
                ri = torch.ones((ii.numel(), 5), dtype=torch.bool, device=dev); ri[:, 4] = has_cb[b, ii]
                cj = torch.ones((jj.numel(), 5), dtype=torch.bool, device=dev); cj[:, 4] = has_cb[b, jj]
                pm_in = ri[:, :, None] & cj[:, None, :]
                with torch.no_grad():
                    gi = gt5[b, ii]; gj = gt5[b, jj]
                    dg_ij = torch.sqrt(((gi[:, :, None, :] - gj[:, None, :, :]).square().sum(dim=-1)) + 1e-12)
                    gm_in = (gt_mask[b, ii] & gt_mask[b, jj])[:, None, None]
                    t_in_b = T5_intra.view(1, 5, 5)
                    t_in_eff = torch.where(gm_in, torch.minimum(t_in_b, (dg_ij - 0.02).clamp_min(2.35)), t_in_b)
                e_b = e_b + 0.5 * (F.relu(t_in_eff - d_ij) * pm_in.float()).square().sum() / 10.0
        per_b.append(e_b)
    st = torch.stack(per_b)
    sw = sample_weights.to(dtype=st.dtype, device=dev)
    return (st * sw).sum() / sw.sum().clamp_min(1.0)


def compute_all5_inter_and_intra_clash_loss(
    pred_bb: torch.Tensor,
    chain_type: torch.Tensor,
    cdr_mask: torch.Tensor,
    d_locus: torch.Tensor,
    valid: torch.Tensor,
    aatype: torch.Tensor,
    sample_weights: torch.Tensor,
) -> torch.Tensor:
    """Crystal-calibrated inter-chain 5-atom barrier T5=[3.06,2.66,3.61,2.80,3.15] + intra non-bonded barrier."""
    B, N = pred_bb.shape[:2]
    dev = pred_bb.device
    atoms5 = torch.cat([pred_bb.float(), build_virtual_cb(pred_bb.float()).unsqueeze(-2)], dim=-2)
    has_cb = valid & (aatype != 5) & (aatype < 20)

    T5_inter = pred_bb.new_full((5, 5), 3.06)
    T5_inter[0, 3] = 2.66; T5_inter[3, 0] = 2.66; T5_inter[1, 1] = 3.61
    T5_inter[4, :4] = 2.80; T5_inter[:4, 4] = 2.80; T5_inter[4, 4] = 3.15

    T5_intra = pred_bb.new_full((5, 5), 2.85)
    T5_intra[0, 3] = 2.50; T5_intra[3, 0] = 2.50; T5_intra[1, 1] = 3.45
    T5_intra[4, :4] = 2.90; T5_intra[:4, 4] = 2.90; T5_intra[4, 4] = 3.10

    idx_s = torch.arange(N, device=dev)
    non_adj3 = (idx_s.unsqueeze(1) - idx_s.unsqueeze(0)).abs() >= 3
    act_zone = valid & ((d_locus <= 10.0) | (cdr_mask & (chain_type == 0)))

    per_b = []
    for b in range(B):
        e_b = pred_bb.new_zeros(())
        ab_m = (chain_type[b] == 0) & valid[b]
        ag_m = (chain_type[b] == 1) & valid[b]
        if ab_m.any() and ag_m.any():
            a_ab_all = atoms5[b, ab_m]; a_ag_all = atoms5[b, ag_m]
            with torch.no_grad():
                dp = torch.cdist(a_ab_all[:, 1].detach(), a_ag_all[:, 1].detach(), compute_mode="donot_use_mm_for_euclid_dist")
                nab = (dp < 14.0).any(dim=1); nag = (dp < 14.0).any(dim=0)
            if nab.any() and nag.any():
                a_ab = a_ab_all[nab]; a_ag = a_ag_all[nag]
                d = torch.sqrt(((a_ab[:, None, :, None, :] - a_ag[None, :, None, :, :]).square().sum(dim=-1)) + 1e-12)
                r_ok = torch.ones((a_ab.shape[0], 5), dtype=torch.bool, device=dev); r_ok[:, 4] = has_cb[b, ab_m][nab]
                c_ok = torch.ones((a_ag.shape[0], 5), dtype=torch.bool, device=dev); c_ok[:, 4] = has_cb[b, ag_m][nag]
                pm = r_ok[:, None, :, None] & c_ok[None, :, None, :]
                e_b = e_b + (F.relu(T5_inter.view(1, 1, 5, 5) - d) * pm.float()).square().sum() / 10.0

        # Intra-chain non-bonded barrier around active loops (prevents CDR-H3 collapsing into CDR1/framework)
        if act_zone[b].any():
            with torch.no_grad():
                d_in = torch.cdist(atoms5[b, :, 1].detach(), atoms5[b, :, 1].detach(), compute_mode="donot_use_mm_for_euclid_dist")
                same_c = (chain_type[b].unsqueeze(1) == chain_type[b].unsqueeze(0)) & valid[b].unsqueeze(1) & valid[b].unsqueeze(0)
                pair_in = same_c & non_adj3 & (act_zone[b].unsqueeze(1) | act_zone[b].unsqueeze(0)) & (d_in < 6.5)
                ii, jj = torch.nonzero(torch.triu(pair_in, diagonal=1), as_tuple=True)
            if ii.numel() > 0:
                a_i = atoms5[b, ii]; a_j = atoms5[b, jj]
                d_ij = torch.sqrt(((a_i[:, :, None, :] - a_j[:, None, :, :]).square().sum(dim=-1)) + 1e-12)  # [P, 5, 5]
                ri = torch.ones((ii.numel(), 5), dtype=torch.bool, device=dev); ri[:, 4] = has_cb[b, ii]
                cj = torch.ones((jj.numel(), 5), dtype=torch.bool, device=dev); cj[:, 4] = has_cb[b, jj]
                pm_in = ri[:, :, None] & cj[:, None, :]
                e_b = e_b + 0.5 * (F.relu(T5_intra.view(1, 5, 5) - d_ij) * pm_in.float()).square().sum() / 10.0
        per_b.append(e_b)
    st = torch.stack(per_b)
    sw = sample_weights.to(dtype=st.dtype, device=dev)
    return (st * sw).sum() / sw.sum().clamp_min(1.0)


@torch.no_grad()
def _interchain_c5_totals(coords: torch.Tensor, ct: torch.Tensor, valid: torch.Tensor, aa: torch.Tensor) -> torch.Tensor:
    B = coords.shape[0]
    dev = coords.device
    atoms5 = torch.cat([coords.float(), build_virtual_cb(coords.float()).unsqueeze(-2)], dim=-2)
    has_cb = valid & (aa != 5) & (aa < 20)
    T5 = coords.new_full((5, 5), 2.95)
    T5[0, 3] = 2.55; T5[3, 0] = 2.55; T5[1, 1] = 3.55; T5[4, :4] = 3.00; T5[:4, 4] = 3.00; T5[4, 4] = 3.20
    out = coords.new_zeros((B,))
    for b in range(B):
        ab = (ct[b] == 0) & valid[b]; ag = (ct[b] == 1) & valid[b]
        if not (ab.any() and ag.any()):
            continue
        dp = torch.cdist(atoms5[b, ab, 1], atoms5[b, ag, 1], compute_mode="donot_use_mm_for_euclid_dist")
        nab = (dp < 14.0).any(dim=1); nag = (dp < 14.0).any(dim=0)
        if not (nab.any() and nag.any()):
            continue
        aab = atoms5[b, ab][nab]; aag = atoms5[b, ag][nag]
        d = torch.sqrt(((aab[:, None, :, None, :] - aag[None, :, None, :, :]).square().sum(dim=-1)) + 1e-12)
        rok = torch.ones((aab.shape[0], 5), dtype=torch.bool, device=dev); rok[:, 4] = has_cb[b, ab][nab]
        cok = torch.ones((aag.shape[0], 5), dtype=torch.bool, device=dev); cok[:, 4] = has_cb[b, ag][nag]
        out[b] = (F.relu(T5.view(1, 1, 5, 5) - d) * (rok[:, None, :, None] & cok[None, :, None, :]).float()).square().sum() * 0.5
    return out


def _collate_with_x1_full(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    b = _collate_refiner_batch(items)
    max_n = b["gt"].shape[1]
    x1_full = torch.zeros((len(items), max_n, 4, 3), dtype=torch.float32)
    for i, it in enumerate(items):
        n = int(it["num_residues"])
        x1_full[i, :n] = torch.as_tensor(it["x1_full"])
    b["x1_full"] = x1_full
    return b


def compute_allosteric_loss(
    model: nn.Module,
    batch: Dict[str, Any],
    mpnn: Any,
    pmu: Any,
    rng: random.Random,
    w_clash: float = 1.8,
    w_elastic: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute Stage-1 + Stage-2 supervised allosteric refinement, clash, covalent, and equilibrium loss."""
    dev = batch["decoys"].device
    gt = batch["gt"].float()
    x1_tmpl = batch["x1_full"].float()
    aa = batch["aatype"]
    ct = batch["chain_type"]
    cdr = batch["cdr_mask"]
    anchor = batch["anchor_mask"]
    valid = batch["valid_mask"]
    pb = batch["peptide_bond_mask"]
    gt_mask = batch["gt_mask"] & valid
    has_gt_frame = (anchor & gt_mask).sum(dim=1) >= 3
    B, N = ct.shape

    canon = canonicalize_decoy_ensemble(batch["decoys"].float(), anchor_mask=anchor, gt=gt, valid_mask=valid, gt_mask=gt_mask)
    x0_raw = canon.decoys_canon[:, 0].clone()
    x1 = canon.gt_canon
    assert x1 is not None
    # Align x1_tmpl to x1 on gt_mask (same canonical frame!)
    x1_full = torch.zeros_like(x1)
    for b in range(B):
        gm_b = gt_mask[b : b + 1]
        if int(gm_b.sum().item()) >= 3:
            Rb, tb = kabsch_transform(x1_tmpl[b : b + 1, :, 1, :], x1[b : b + 1, :, 1, :], mask=gm_b)
            xf = apply_se3(x1_tmpl[b : b + 1], Rb, tb)[0]
            x1_full[b] = torch.where(gm_b[0, :, None, None], x1[b], xf)
        else:
            x1_full[b] = x1[b]

    # 5-Regime physical training mixture per sample (Train(833) ONLY, zero external data):
    # 35% raw EDM | 25% outward-biased rigid+Fv | 10% Rigid-Docked EDM | 12% surgical Loop-Fix | 18% Equilibrium
    with torch.no_grad():
        meta_raw = infer_subchains_and_roles(x0_raw, ct, cdr, valid, pb, chain_ids=batch["chain_ids"])
        x0_ag_dock0, has_ag_dock0, _ = compute_epitope_rigid_target(x0_raw, x1, ct, gt_mask, cutoff=20.0)

    x0_in = x0_raw.clone()
    was_aug = [False] * B
    rig_active = [True] * B
    is_eq_branch = [False] * B
    is_exact_eq = [False] * B
    is_loopfix = [False] * B
    relax_masks = torch.ones((B, N), dtype=torch.bool, device=dev)

    for b in range(B):
        u = rng.random()
        if u < 0.35:
            # Regime 0: Raw EDM
            continue
        elif u < 0.60:
            # Regime 1: Outward-biased bidirectional rigid + VL Fv tilt perturbation (matches FR-D2 radial distribution!)
            x0_in[b : b + 1] = augment_antigen_se3(
                x0_in[b : b + 1], chain_type=ct[b : b + 1], valid_mask=valid[b : b + 1],
                prob=1.0, rad_min=-0.55, rad_max=0.25, tan_std=0.35, rot_deg=2.5, iface_cutoff=12.0,
            )
            if float(meta_raw["has_vl"][b].item()) > 0.5 and rng.random() < 0.5:
                vl_m = (meta_raw["sub_role"][b : b + 1] == 1) & valid[b : b + 1]
                piv = x0_in[b : b + 1, :, 1, :][vl_m].mean(dim=0, keepdim=True)
                ax = torch.randn((1, 3), device=dev); ax = ax / ax.norm().clamp_min(1e-6)
                R_fv = _so3_exp_batch(ax * (rng.uniform(-1.5, 1.5) * math.pi / 180.0))
                x_vl = torch.einsum("bnac,bxc->bnax", x0_in[b : b + 1] - piv[:, None, None, :], R_fv) + piv[:, None, None, :]
                x0_in[b : b + 1] = torch.where(vl_m[:, :, None, None], x_vl, x0_in[b : b + 1])
            was_aug[b] = True
        elif u < 0.70 and bool(has_ag_dock0[b].item()) and bool(has_gt_frame[b].item()):
            # Regime 2a: Rigid-Docked EDM (optimal global Ag+VL rigid pose, real internal EDM CDR3/loop errors!)
            x_d = x0_ag_dock0[b : b + 1].clone()
            vl_fw = (meta_raw["sub_role"][b : b + 1] == 1) & (~cdr[b : b + 1]) & gt_mask[b : b + 1]
            if int(vl_fw.sum().item()) >= 4:
                Rv, tv = kabsch_transform(x_d[:, :, 1, :], x1[b : b + 1, :, 1, :], mask=vl_fw)
                x_vl_d = apply_se3(x_d, Rv, tv)
                vl_all = (meta_raw["sub_role"][b : b + 1] == 1) & valid[b : b + 1]
                x_d = torch.where(vl_all[:, :, None, None], x_vl_d, x_d)
            x0_in[b] = x_d[0]
            was_aug[b] = True
            rig_active[b] = False
        elif u < 0.82:
            # Regime 2b: Surgical single-loop clash/deformation on native template x1_full (global pose exact!)
            x_lc, rm_b = perturb_single_loop_clash(
                x1_full[b], ct[b], cdr[b], valid[b], pb[b], batch["chain_ids"][b], rng, return_mask=True
            )
            x0_in[b] = x_lc
            relax_masks[b] = rm_b
            was_aug[b] = True
            rig_active[b] = False
            is_loopfix[b] = True
        else:
            # Regime 3: Crystal / Sub-A Equilibrium fixed-point
            if rng.random() < 0.60:
                x0_in[b] = x1_full[b].clone()
                rig_active[b] = False
                is_exact_eq[b] = True
            else:
                x0_in[b : b + 1] = sample_gt_basin_input(
                    x1_full[b : b + 1], x1_full[b : b + 1], chain_type=ct[b : b + 1], cdr_mask=cdr[b : b + 1],
                    valid_mask=valid[b : b + 1], gt_mask=valid[b : b + 1], peptide_bond_mask=pb[b : b + 1],
                    prob=1.0, rigid_trans=0.12, rigid_rot_deg=0.6, flex_trans=0.05, flex_rot_deg=0.7,
                )
            was_aug[b] = True
            is_eq_branch[b] = True

    with torch.no_grad():
        meta0 = infer_subchains_and_roles(x0_in, ct, cdr, valid, pb, chain_ids=batch["chain_ids"])
        gt_iface = build_gt_interface_mask(x1, ct, gt_mask, cutoff=10.0) & gt_mask
        fine_mask = (build_gt_interface_mask(x0_in, ct, valid, cutoff=10.0) | (cdr & valid)) & valid
        x0_ag_ep, has_ag_ep, ep_mask = compute_epitope_rigid_target(x0_in, x1, ct, gt_mask, cutoff=20.0)

        # Build exact per-sample Stage-1 rigid target (Ag epitope + VL framework docked when rig_active, else x0_in)
        rig_active_t = torch.tensor(rig_active, dtype=torch.bool, device=dev)
        is_eq_t = torch.tensor(is_eq_branch, dtype=torch.bool, device=dev)
        is_exact_eq_t = torch.tensor(is_exact_eq, dtype=torch.bool, device=dev)
        is_loopfix_t = torch.tensor(is_loopfix, dtype=torch.bool, device=dev)

        x_rig_tgt = x0_in.clone()
        vl_fw_mask = (meta0["sub_role"] == 1) & (~cdr) & gt_mask
        for b in range(B):
            if rig_active[b] and bool(has_gt_frame[b].item()):
                if bool(has_ag_ep[b].item()):
                    ag_b = (ct[b] == 1) & valid[b]
                    x_rig_tgt[b] = torch.where(ag_b[:, None, None], x0_ag_ep[b], x_rig_tgt[b])
                if int(vl_fw_mask[b].sum().item()) >= 4:
                    Rv, tv = kabsch_transform(x0_in[b : b + 1, :, 1, :], x1[b : b + 1, :, 1, :], mask=vl_fw_mask[b : b + 1])
                    x_vl_t = apply_se3(x0_in[b : b + 1], Rv, tv)[0]
                    vl_b = (meta0["sub_role"][b] == 1) & valid[b]
                    x_rig_tgt[b] = torch.where(vl_b[:, None, None], x_vl_t, x_rig_tgt[b])

        ir_in = compute_irmsd(x0_in, x1, interface_mask=gt_iface)
        sw = (1.0 / (1.0 + (ir_in / 3.0).square())).detach()
        w_eq = torch.where(is_exact_eq_t, x0_in.new_tensor(1.0), torch.where(is_eq_t, x0_in.new_tensor(0.5), x0_in.new_tensor(0.0)))
        w_eq = torch.where(has_gt_frame, w_eq, x0_in.new_zeros(()))

        M_core = (gt_iface | fine_mask) & gt_mask & has_gt_frame[:, None]
        M_fape = (M_core | ((meta0["d_locus"] <= 12.0) & gt_mask & has_gt_frame[:, None]))
        M_focus = ((meta0["role7"] == 1) | (meta0["role7"] == 3)) & M_core
        a5_gt = torch.cat([x1, build_virtual_cb(x1).unsqueeze(-2)], dim=-2)
        for b in range(B):
            ab_b = (ct[b] == 0) & gt_mask[b] & has_gt_frame[b]
            ag_b = (ct[b] == 1) & gt_mask[b] & has_gt_frame[b]
            if ab_b.any() and ag_b.any():
                da = torch.cdist(a5_gt[b, ab_b].reshape(-1, 3), a5_gt[b, ag_b].reshape(-1, 3)).reshape(int(ab_b.sum()), 5, int(ag_b.sum()), 5).amin(dim=(1, 3))
                ia = torch.nonzero(ab_b, as_tuple=False).squeeze(-1)
                ig = torch.nonzero(ag_b, as_tuple=False).squeeze(-1)
                M_focus[b, ia[da.amin(dim=1) < 6.0]] = True
                M_focus[b, ig[da.amin(dim=0) < 6.0]] = True

        init_ff = batch["force_feat"].clone()
        aug_idx = [b for b, flg in enumerate(was_aug) if flg]
        if aug_idx:
            ff_aug = compute_batched_gt_free_forces(
                x0_in[aug_idx], ct[aug_idx], aa[aug_idx], [batch["chain_ids"][b] for b in aug_idx],
                valid[aug_idx], mpnn, pmu,
            )
            for k_i, b in enumerate(aug_idx):
                init_ff[b] = ff_aug[k_i]

    force_fn = lambda xc: compute_batched_gt_free_forces(xc, ct, aa, batch["chain_ids"], valid, mpnn, pmu)
    _, recs = model(
        x0=x0_in, aatype=aa, chain_type=ct, cdr_mask=cdr, fine_mask=fine_mask,
        valid_mask=valid, peptide_bond_mask=pb, force_fn=force_fn, init_force_feat=init_ff,
        chain_ids=batch["chain_ids"],
    )

    rec_weights = [0.35, 1.0] if len(recs) == 2 else [1.0]
    w_sum = sum(rec_weights)
    rec_weights = [w / w_sum for w in rec_weights]

    has_pb = (N > 1) and pb.any()
    if has_pb:
        d_cn_0 = torch.sqrt((x0_in[:, :-1, 2] - x0_in[:, 1:, 0]).square().sum(dim=-1) + 1e-12).detach()
        pb_clean = pb.bool() & valid[:, :-1] & valid[:, 1:]
        d_cn_ref = torch.where((d_cn_0 - 1.329).abs() <= 0.025, d_cn_0.clamp(1.315, 1.345), x0_in.new_tensor(1.329))
        cn_w = pb_clean.float() * sw[:, None]
        cn_den = cn_w.sum().clamp_min(1.0)
    else:
        pb_clean = None; d_cn_ref = None; cn_w = None; cn_den = None

    # Stage-1 & Stage-2 masks
    rig_sup_m = ((ep_mask | vl_fw_mask) & gt_mask & has_gt_frame[:, None])
    rig_w = (rig_sup_m.float() * sw[:, None])[:, :, None, None]
    rig_den = (rig_w.sum() * 12.0).clamp_min(1.0)
    sw_rig_act = sw * rig_active_t.float()

    # Canonical coordinate supervision mask (2.5x on CDR-H3 & <6A tight contacts)
    v_sup_m = (M_core | M_focus) & gt_mask & has_gt_frame[:, None]
    v_wt = torch.where(M_focus, x0_in.new_tensor(2.5), x0_in.new_tensor(1.0)) * v_sup_m.float() * sw[:, None]
    v_wt4 = v_wt[:, :, None, None]
    v_den = (v_wt4.sum() * 12.0).clamp_min(1.0)

    ag_dist = (ct == 1) & (meta0["d_locus"] > 14.0) & gt_mask & (has_ag_ep & has_gt_frame)[:, None]
    vh_dist = (meta0["sub_role"] == 0) & anchor & (meta0["d_locus"] > 14.0) & gt_mask & has_gt_frame[:, None]
    unpert_m = (~relax_masks) & gt_mask & has_gt_frame[:, None] & is_loopfix_t[:, None]

    l_s1 = x0_in.new_zeros(()); l_con = x0_in.new_zeros(()); l_fape = x0_in.new_zeros(())
    l_v = x0_in.new_zeros(()); l_loc = x0_in.new_zeros(()); l_el = x0_in.new_zeros(())
    l_dist = x0_in.new_zeros(()); l_cl = x0_in.new_zeros(()); l_cov = x0_in.new_zeros(())
    l_eq = x0_in.new_zeros(())

    for rw, rec in zip(rec_weights, recs):
        x_rig_k = rec["x_rigid"].float()
        pred_k = rec["coords"].float()
        g_rig = rec["g_eq_rig"].float().squeeze(-1)
        g_flex = rec["g_eq_flex"].float().squeeze(-1)

        # --- Dedicated Stage-1 Rigid Co-Docking Loss ---
        l_rig_coord = (F.smooth_l1_loss(x_rig_k, x_rig_tgt, beta=0.5, reduction="none") * rig_w).sum() / rig_den
        l_rig_con = compute_recall_balanced_fnat_loss(x_rig_k, x1, ct, gt_mask, sw_rig_act)
        l_rig_cl = compute_excess_inter_and_intra_clash_loss(
            x_rig_k, x1_full, ct, cdr, meta0["d_locus"], valid, gt_mask, aa, sw, inter_only=True
        )
        rig_pose_sq = (
            rec["delta_t"].square().mean(dim=-1) + 4.0 * rec["omega"].square().mean(dim=-1)
            + rec["delta_t_vl"].square().mean(dim=-1) + 4.0 * rec["omega_vl"].square().mean(dim=-1)
        )
        not_rig_f = (~rig_active_t).float()
        rig_need_f = (rig_active_t & (ir_in > 0.8)).float()
        l_rig_zero = (
            not_rig_f * (rig_pose_sq + 0.25 * (g_rig - 0.05).square())
            + rig_need_f * 0.15 * F.relu(0.75 - g_rig).square()
        ).mean()
        l_s1 = l_s1 + rw * (1.0 * l_rig_coord + 0.8 * l_rig_con + 1.5 * l_rig_cl + 2.5 * l_rig_zero)

        # --- Stage-2 Full-Structure Allosteric Loss ---
        l_fn_bal = compute_recall_balanced_fnat_loss(pred_k, x1, ct, gt_mask, sw)
        l_cb1 = compute_soft_cb_f1_loss(pred_k, x1, ct, aa, gt_mask, sw, tau=0.50, cutoff=8.0)
        l_con = l_con + rw * (l_fn_bal + 0.12 * l_cb1)

        l_fape = l_fape + rw * compute_weighted_interface_fape_all5(pred_k, x1, M_fape, M_focus, ct, sw, clamp_dist=10.0)
        l_v = l_v + rw * ((F.smooth_l1_loss(pred_k, x1, beta=0.5, reduction="none") * v_wt4).sum() / v_den)
        l_loc = l_loc + rw * compute_local_intra_fape_all5(pred_k, x1, x0_in, ct, gt_mask, sw, k_loc=16, clamp_dist=4.0)
        l_el = l_el + rw * compute_shell_elastic_strain_loss(pred_k, x0_in, ct, cdr, meta0["d_locus"], valid, sw, k_el=16)

        w_ag_d = (ag_dist.float() * sw[:, None])[:, :, None, None]
        w_vh_d = (vh_dist.float() * 0.25 * sw[:, None])[:, :, None, None]
        d_ag_loss = (F.smooth_l1_loss(pred_k, x_rig_tgt, beta=1.0, reduction="none") * w_ag_d).sum() / (w_ag_d.sum() * 12.0).clamp_min(1.0)
        d_vh_loss = (F.smooth_l1_loss(pred_k, x0_in, beta=1.0, reduction="none") * w_vh_d).sum() / (w_vh_d.sum() * 12.0).clamp_min(1.0)
        l_dist = l_dist + rw * (d_ag_loss + d_vh_loss)

        l_cl = l_cl + rw * compute_excess_inter_and_intra_clash_loss(
            pred_k, x1_full, ct, cdr, meta0["d_locus"], valid, gt_mask, aa, sw, inter_only=False
        )

        l_geom_k = backbone_geometry_loss(
            pred_k, ref_bb=x0_in, refine_mask=valid, valid_mask=valid,
            peptide_bond_mask=pb, sample_weights=sw, peptide_bond_weight=4.0,
            ref_mode="decoy", interior_only=False, huber_beta=0.10,
        )
        if pb_clean is not None:
            d_cn_p = torch.sqrt((pred_k[:, :-1, 2] - pred_k[:, 1:, 0]).square().sum(dim=-1) + 1e-12)
            l_cn_k = ((d_cn_p - d_cn_ref).square() * cn_w).sum() / cn_den
        else:
            l_cn_k = x0_in.new_zeros(())
        l_cov = l_cov + rw * (l_cn_k + 0.35 * l_geom_k)

        df_sq = (rec["df"].square().mean(dim=(-2, -1)) * valid.float()).sum(dim=1) / valid.float().sum(dim=1).clamp_min(1.0)
        id_gm = (F.huber_loss(pred_k, x1, delta=0.03, reduction="none").mean(dim=(-2, -1)) * gt_mask.float()).sum(dim=1) / gt_mask.float().sum(dim=1).clamp_min(1.0)
        eq_term = w_eq * (2.0 * df_sq + 8.0 * id_gm + 0.25 * (g_flex - 0.05).square())
        flex_need = ((~is_eq_t) & ((ir_in > 0.6) | is_loopfix_t)).float()
        eq_term = eq_term + flex_need * 0.15 * F.relu(0.75 - g_flex).square()
        if unpert_m.any():
            unp_l = (F.huber_loss(pred_k, x1, delta=0.04, reduction="none").mean(dim=(-2, -1)) * unpert_m.float()).sum(dim=1) / unpert_m.float().sum(dim=1).clamp_min(1.0)
            eq_term = eq_term + is_loopfix_t.float() * 4.0 * unp_l
        l_eq = l_eq + rw * eq_term.mean()

    total = (
        l_s1
        + 1.6 * l_con
        + 1.5 * l_fape
        + 0.45 * l_v
        + 0.8 * l_loc
        + float(w_elastic) * l_el
        + 0.35 * l_dist
        + float(w_clash) * l_cl
        + 6.0 * l_cov
        + 5.0 * l_eq
    )
    return total, {
        "loss_total": float(total.detach().item()),
        "loss_s1": float(l_s1.detach().item()),
        "loss_con": float(l_con.detach().item()),
        "loss_fape": float(l_fape.detach().item()),
        "loss_v": float(l_v.detach().item()),
        "loss_loc": float(l_loc.detach().item()),
        "loss_el": float(l_el.detach().item()),
        "loss_cl": float(l_cl.detach().item()),
        "loss_cov": float(l_cov.detach().item()),
        "loss_eq": float(l_eq.detach().item()),
    }


@torch.no_grad()
def evaluate_val_fast(
    model: AllostericEquiRefiner,
    val_items: List[Dict[str, Any]],
    mpnn: Any,
    pmu: Any,
    nov_keys: set,
    dev: torch.device,
    rank: int = 0,
    world_size: int = 1,
) -> Optional[Dict[str, Any]]:
    """Run fast validation on Val(68) and Novel-18 subsets during training."""
    model.eval()
    my_items = val_items[rank::world_size]
    rows = []
    bs = 4
    for start in range(0, len(my_items), bs):
        b = _collate_refiner_batch(my_items[start : start + bs])
        bdev = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
        x0 = bdev["decoys"][:, 0]
        fine = (build_gt_interface_mask(x0, bdev["chain_type"], bdev["valid_mask"], cutoff=10.0) | (bdev["cdr_mask"] & bdev["valid_mask"])) & bdev["valid_mask"]
        force_fn = lambda xc: compute_batched_gt_free_forces(xc, bdev["chain_type"], bdev["aatype"], bdev["chain_ids"], bdev["valid_mask"], mpnn, pmu)
        pred, _ = model(
            x0, bdev["aatype"], bdev["chain_type"], bdev["cdr_mask"], fine,
            bdev["valid_mask"], bdev["peptide_bond_mask"], force_fn, bdev["force_feat"],
            chain_ids=bdev["chain_ids"],
        )
        gt_all = bdev["gt"].float()
        valid_all = bdev["valid_mask"].bool() & bdev["gt_mask"].bool()
        gt_iface = build_gt_interface_mask(gt_all, bdev["chain_type"], bdev["gt_mask"], cutoff=K_IFACE).bool() & valid_all
        for i in range(x0.shape[0]):
            n_res = int(bdev["valid_mask"][i].sum().item())
            v0 = valid_all[i, :n_res]; g0 = gt_all[i, :n_res]
            xi = x0[i, :n_res]; yi = pred[i, :n_res]
            i0 = gt_iface[i, :n_res]; ct0 = bdev["chain_type"][i, :n_res]
            pb0 = bdev["peptide_bond_mask"][i, : max(n_res - 1, 0)]; aa0 = bdev["aatype"][i, :n_res]
            cids = bdev["chain_ids"][i]
            m_in = compute_single_metrics(xi, g0, v0, i0, pb0, ct0, cids, aatype=aa0)
            m_out = compute_single_metrics(yi, g0, v0, i0, pb0, ct0, cids, aatype=aa0)
            rows.append({
                "id": bdev["id"][i], "complex_key": bdev["complex_key"][i],
                "pdb_id": bdev["pdb_id"][i], "folder": bdev["folder"][i],
                "n_res": n_res, "input": m_in, "out": m_out, "out_fix": m_out,
            })

    if world_size > 1:
        gathered: List[List[Dict[str, Any]]] = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, rows)
        if rank != 0:
            return None
        all_rows = [r for gr in gathered for r in gr]
    else:
        all_rows = rows

    summ = summarize_eval_rows(all_rows, n_boot=300)
    nov_summ = summarize_eval_rows([r for r in all_rows if r["complex_key"] in nov_keys], n_boot=300)
    return {
        "all_68": {"complex_macro": summ["complex_macro"], "gates": eval_anti_goodhart_gates(summ)},
        "novel_ag_18": {"complex_macro": nov_summ["complex_macro"], "gates": eval_anti_goodhart_gates(nov_summ)},
    }


def main() -> None:
    """CLI entry point for training the base AllostericEquiRefiner (FR-E9)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--arch-mode", required=True, choices=["senm", "wavefront", "cpk_hinge", "wavefront_hinge", "senm_hinge"])
    ap.add_argument("--w-clash", type=float, default=1.5)
    ap.add_argument("--w-elastic", type=float, default=0.5)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--prep-dir", default=str(CODE_ROOT / "runs/arm_c_jit_fape_official_20261203/data_prep"))
    ap.add_argument("--total-updates", type=int, default=1200)
    ap.add_argument("--warmup-updates", type=int, default=100)
    ap.add_argument("--val-every", type=int, default=200)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--val-frames-per-complex", type=int, default=5, help="Frames per Val complex for periodic checkpointing (0=all 10)")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--warmstart-fr-d2", default=None, help="Optional Train(833)-only FR-D2 checkpoint to warm-start matching blocks & neural_ag")
    args = ap.parse_args()

    use_ddp = "LOCAL_RANK" in os.environ
    if use_ddp:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        torch.cuda.set_device(local_rank)
        dev = torch.device(f"cuda:{local_rank}")
    else:
        local_rank = 0; rank = 0; world_size = 1
        dev = torch.device("cuda:0")

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    rng = random.Random(args.seed + rank)

    prep_dir = Path(args.prep_dir)
    run_dir = Path(args.run_dir)
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "checkpoints").mkdir(exist_ok=True)
    if use_ddp:
        dist.barrier()

    tr_items = _flat_items_from_cache(prep_dir / "cache_train.pt", prep_dir / "mpnn_force_cache/force_train.pt")
    _build_complete_templates_per_complex(tr_items)
    val_items_all = _flat_items_from_cache(prep_dir / "cache_val.pt", prep_dir / "mpnn_force_cache/force_val.pt") if rank == 0 else []
    if rank == 0 and args.val_frames_per_complex > 0:
        by_ck: Dict[str, List[Dict[str, Any]]] = {}
        for it in val_items_all:
            by_ck.setdefault(it["complex_key"], []).append(it)
        val_items = []
        for ck, lst in by_ck.items():
            step = max(1, len(lst) // args.val_frames_per_complex)
            val_items.extend(lst[::step][: args.val_frames_per_complex])
    else:
        val_items = val_items_all
    if use_ddp:
        # Rank 0 already built val_items; distribute across all ranks for fast parallel validation
        val_all = [val_items if rank == 0 else None]
        dist.broadcast_object_list(val_all, src=0)
        val_items = val_all[0]

    leak = json.loads((prep_dir / "leakage_audit.json").read_text())
    nov_keys = {x["complex_key"] for x in (leak.get("validation_per_complex") or leak.get("val_per_complex") or []) if not x.get("is_ag_dup_90", False)}

    mpnn, pmu = _load_mpnn(prep_dir / "proteinmpnn_v48_020", dev)
    model_cfg = {
        "arch_mode": args.arch_mode,
        "hidden_size": 128,
        "depth": 3,
        "num_heads": 4,
        "edge_dim": 48,
        "mlp_ratio": 2.0,
        "num_recycles": 2,
        "k_intra": 20,
        "k_inter": 24,
        "pocket_cutoff": 12.0,
        "pocket_max_nodes": 224,
        "attn_drop": 0.10,
        "drop": 0.15,
        "drop_path": 0.05,
        "ag_max_trans": 1.0,
        "ag_max_rot_deg": 4.0,
        "vl_max_trans": 0.25,
        "vl_max_rot_deg": 2.0,
        "decouple_stage1": True,
        "use_eq_gate": True,
    }
    base_model = AllostericEquiRefiner(**model_cfg).to(dev)
    if args.resume and Path(args.resume).exists():
        ck_res = torch.load(args.resume, map_location="cpu", weights_only=False)
        base_model.load_state_dict(ck_res["ema_state"], strict=True)
    elif args.warmstart_fr_d2 and Path(args.warmstart_fr_d2).exists():
        ck_d2 = torch.load(args.warmstart_fr_d2, map_location="cpu", weights_only=False)
        sd_d2 = ck_d2["ema_state"]
        sd_cur = base_model.state_dict()
        loaded_keys = []
        for k, v in sd_d2.items():
            # Map FR-D2 `blocks.*` and `rigid_head.neural.*` -> `rigid_head.neural_ag.*` when exact shape matches
            k_tgt = k.replace("rigid_head.neural_head.", "rigid_head.neural_ag.").replace("rigid_head.neural.", "rigid_head.neural_ag.")
            if k_tgt in sd_cur and sd_cur[k_tgt].shape == v.shape and (k_tgt.startswith("blocks.") or k_tgt.startswith("rigid_head.neural_ag.")):
                sd_cur[k_tgt] = v.to(dtype=sd_cur[k_tgt].dtype, device=sd_cur[k_tgt].device)
                loaded_keys.append(k_tgt)
        base_model.load_state_dict(sd_cur, strict=True)
        if rank == 0:
            print(f"[{args.arm_name}] Warm-started {len(loaded_keys)} tensors from FR-D2 ({args.warmstart_fr_d2})", flush=True)
    ema_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
    model = DDP(base_model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False) if use_ddp else base_model

    if rank == 0:
        n_p = sum(p.numel() for p in base_model.parameters())
        print(f"[{args.arm_name}] mode={args.arch_mode} params={n_p/1e3:.1f}K world_size={world_size} total_updates={args.total_updates}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)

    def _lr_scale(u: int) -> float:
        if u <= args.warmup_updates:
            return max(0.05, float(u) / max(1, args.warmup_updates))
        prog = float(u - args.warmup_updates) / max(1, args.total_updates - args.warmup_updates)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    my_idxs = list(range(rank, len(tr_items), world_size))
    rng.shuffle(my_idxs)
    cursor = 0
    best_key = None
    best_summary: Optional[Dict[str, Any]] = None
    val_history: List[Dict[str, Any]] = []
    t0 = time.time()

    for upd in range(1, args.total_updates + 1):
        for pg in opt.param_groups:
            pg["lr"] = args.lr * _lr_scale(upd)
        model.train()
        opt.zero_grad()
        acc_m: Dict[str, float] = {}

        for _ in range(args.grad_accum):
            if cursor + args.micro_batch > len(my_idxs):
                rng.shuffle(my_idxs)
                cursor = 0
            pick = my_idxs[cursor : cursor + args.micro_batch]
            cursor += args.micro_batch
            b = _collate_with_x1_full([tr_items[i] for i in pick])
            bdev = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
            loss, m_step = compute_allosteric_loss(model, bdev, mpnn, pmu, rng, w_clash=args.w_clash, w_elastic=args.w_elastic)
            (loss / float(args.grad_accum)).backward()
            for km, vm in m_step.items():
                acc_m[km] = acc_m.get(km, 0.0) + vm / float(args.grad_accum)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if rank == 0:
            with torch.no_grad():
                for kp, vp in base_model.state_dict().items():
                    if vp.is_floating_point():
                        ema_state[kp].mul_(0.99).add_(vp.detach(), alpha=0.01)
                    else:
                        ema_state[kp].copy_(vp)

        if rank == 0 and (upd % 25 == 0 or upd == 1):
            print(
                f"[{args.arm_name} u={upd:04d}] tot={acc_m['loss_total']:.4f} "
                f"(s1={acc_m['loss_s1']:.3f} con={acc_m['loss_con']:.3f} fape={acc_m['loss_fape']:.3f} v={acc_m['loss_v']:.3f} "
                f"loc={acc_m['loss_loc']:.3f} cl={acc_m['loss_cl']:.3f} cov={acc_m['loss_cov']:.4f} eq={acc_m['loss_eq']:.4f}) "
                f"t={time.time()-t0:.1f}s",
                flush=True,
            )

        if upd % args.val_every == 0 or upd == args.total_updates:
            if use_ddp:
                ema_list = [{k: v.detach().cpu() for k, v in ema_state.items()} if rank == 0 else None]
                dist.broadcast_object_list(ema_list, src=0)
                ema_bcast = {k: v.to(dev) for k, v in ema_list[0].items()}
            else:
                ema_bcast = ema_state
            bak = copy.deepcopy(base_model.state_dict())
            base_model.load_state_dict(ema_bcast, strict=True)
            vres = evaluate_val_fast(base_model, val_items, mpnn, pmu, nov_keys, dev, rank=rank, world_size=world_size)
            base_model.load_state_dict(bak, strict=True)
            if rank == 0 and vres is not None:
                cm = vres["all_68"]["complex_macro"]; g68 = vres["all_68"]["gates"]
                oa = cm["out"]; ia = cm["input"]
                cmn = vres["novel_ag_18"]["complex_macro"]; gn18 = vres["novel_ag_18"]["gates"]
                on = cmn["out"]; inn = cmn["input"]
                d_cn = oa.get("cn_rmse_gt", 0.0) - ia.get("cn_rmse_gt", 0.0)
                print(
                    f"  [VAL u={upd:04d}] All68: Dq={oa['dockq']:.4f}({oa['dockq']-ia['dockq']:+.4f}) DqF1={oa['dockq_f1']:.4f}({oa['dockq_f1']-ia['dockq_f1']:+.4f}) "
                    f"iR={oa['irmsd']:.3f}({oa['irmsd']-ia['irmsd']:+.3f}) LR={oa['lrmsd']:.3f}({oa['lrmsd']-ia['lrmsd']:+.3f}) "
                    f"BB30={oa['bb_clash_30']:.3f} CB36={oa['cb_clash_36']:.3f} dCN={d_cn:+.4f} g={g68['n_gates']}/4 | "
                    f"Nov18: Dq={on['dockq']:.4f}({on['dockq']-inn['dockq']:+.4f}) iR={on['irmsd']:.3f}({on['irmsd']-inn['irmsd']:+.3f}) g={gn18['n_gates']}/4",
                    flush=True,
                )
                row = {"update": upd, "train": acc_m, "all_68": vres["all_68"], "novel_ag_18": vres["novel_ag_18"]}
                val_history.append(row)
                ckpt_payload = {
                    "arm_name": args.arm_name,
                    "arch_mode": args.arch_mode,
                    "update": upd,
                    "model_cfg": model_cfg,
                    "ema_state": ema_state,
                    "val_summary": row,
                }
                torch.save(ckpt_payload, run_dir / f"checkpoints/u{upd:04d}.pt")
                torch.save(ckpt_payload, run_dir / "checkpoints/last.pt")

                sel = (
                    int(g68["gate_pass"] and gn18["gate_pass"] and abs(d_cn) <= 0.003),
                    int(g68["gate_pass"] and abs(d_cn) <= 0.003),
                    int(g68["geom_ok"]),
                    int(g68["n_gates"]),
                    round(float(g68["score"]) + 0.5 * float(gn18["score"]) - 0.1 * max(0.0, d_cn), 6),
                    -round(float(oa["irmsd"]), 6),
                )
                if best_key is None or sel > best_key:
                    best_key = sel
                    best_summary = row
                    torch.save(ckpt_payload, run_dir / "checkpoints/best.pt")
            if use_ddp:
                dist.barrier()

    if rank == 0:
        atomic_json(run_dir / "val_history.json", {"arm_name": args.arm_name, "arch_mode": args.arch_mode, "best": best_summary, "history": val_history})
        print(f"[{args.arm_name}] Done in {time.time()-t0:.1f}s! Best u={best_summary['update']}", flush=True)
    if use_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
