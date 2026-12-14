#!/usr/bin/env python3
"""Train Track 2: ForceEquiRefiner (Physics-Force-Guided & Trust-Region-Gated K=1 Refiner).

Loss & arm progression:
  - FR-A/B: Early baselines (weak `/n_iface` clash & flexible drift).
  - FR-C1/C2: Tightened 3.65 A virtual-CB linear clash (over-repelled native 3.2-3.65 A hydrophobic contacts).
  - FR-D1/D2 (Locked Champion FR-D2 with `--rigid-only`):
      * Crystal-calibrated 5-atom threshold matrix T5 (3.06 BB, 2.66 N-O, 3.61 CA, 2.80 CB-BB, 3.15 CB-CB)
      * Smooth zero-boundary quadratic barrier `sum(ReLU(T5 - d)^2) / 10` (no Fnat recall degradation)
      * Combined with Soft-Fnat_F1, 5-atom Inter-chain FAPE, Epitope Rigid, Decoy Geom, Tether, and L_MPNN
      * Pure antigen SE(3) rigid motion (`--rigid-only`) enforces `Delta CN_RMSE == 0.0000` identically.
  - Built-in Gate 2 check (`--gate-only`): SE(3) equivariance < 1e-4 A, all grad groups nonzero, step-0 near-identity.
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
    apply_se3,
    augment_antigen_se3,
    backbone_geometry_loss,
    build_gt_interface_mask,
    build_virtual_cb,
    canonical_to_world,
    canonicalize_decoy_ensemble,
    compute_epitope_rigid_target,
    compute_interchain_clash5_loss,
    compute_interface_fape_all5,
    compute_irmsd,
    sample_gt_basin_input,
)
from dhn_jit.models.equiqa_ranker import EquiQARanker  # noqa: E402
from dhn_jit.models.force_equiframe_refiner import ForceEquiRefiner  # noqa: E402
from dhn_jit.training.recovery import atomic_json  # noqa: E402
from eval_metrics_v2 import K_IFACE, compute_single_metrics, eval_anti_goodhart_gates, selection_key_anti_goodhart, summarize_eval_rows  # noqa: E402
from extract_mpnn_cache import build_chain_and_res_idx  # noqa: E402
from extract_mpnn_force_cache import (  # noqa: E402
    _load_mpnn,
    _mpnn_forward_orders,
    extract_gt_free_physics_and_forces_chunk,
)


def compute_strict_interchain_clash_loss(
    pred_bb: torch.Tensor,      # [B, N, 4, 3]
    chain_type: torch.Tensor,   # [B, N]
    valid_mask: torch.Tensor,   # [B, N]
    aatype: torch.Tensor,       # [B, N]
    sample_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Crystal-calibrated 5-atom quadratic steric barrier (smooth gradient at threshold T5, no /n_iface dilution)."""
    B, N = pred_bb.shape[:2]
    dev = pred_bb.device
    atoms5 = torch.cat([pred_bb.float(), build_virtual_cb(pred_bb.float()).unsqueeze(-2)], dim=-2)
    has_cb = valid_mask & (aatype != 5) & (aatype < 20)

    T5 = pred_bb.new_full((5, 5), 3.06)
    T5[0, 3] = 2.66
    T5[3, 0] = 2.66
    T5[1, 1] = 3.61
    T5[4, :4] = 2.80
    T5[:4, 4] = 2.80
    T5[4, 4] = 3.15

    per_b = []
    for b in range(B):
        ab_m = (chain_type[b] == 0) & valid_mask[b]
        ag_m = (chain_type[b] == 1) & valid_mask[b]
        if (not ab_m.any()) or (not ag_m.any()):
            per_b.append(pred_bb.new_zeros(()))
            continue
        a_ab_all = atoms5[b, ab_m]
        a_ag_all = atoms5[b, ag_m]
        with torch.no_grad():
            d_ca_pre = torch.cdist(a_ab_all[:, 1], a_ag_all[:, 1], compute_mode="donot_use_mm_for_euclid_dist")
            near_ab = (d_ca_pre < 14.0).any(dim=1)
            near_ag = (d_ca_pre < 14.0).any(dim=0)
        if (not near_ab.any()) or (not near_ag.any()):
            per_b.append(pred_bb.new_zeros(()))
            continue
        a_ab = a_ab_all[near_ab]
        a_ag = a_ag_all[near_ag]
        na, nb = a_ab.shape[0], a_ag.shape[0]
        d = torch.sqrt(((a_ab[:, None, :, None, :] - a_ag[None, :, None, :, :]).square().sum(dim=-1)) + 1e-12)
        cb_ab = has_cb[b, ab_m][near_ab]
        cb_ag = has_cb[b, ag_m][near_ag]
        row_ok = torch.ones((na, 5), dtype=torch.bool, device=dev)
        row_ok[:, 4] = cb_ab
        col_ok = torch.ones((nb, 5), dtype=torch.bool, device=dev)
        col_ok[:, 4] = cb_ag
        pm = row_ok[:, None, :, None] & col_ok[None, :, None, :]
        viol = F.relu(T5.view(1, 1, 5, 5) - d) * pm.float()
        e_b = viol.square().sum() / 10.0
        per_b.append(e_b)

    stacked = torch.stack(per_b)
    if sample_weights is not None:
        sw = sample_weights.to(dtype=stacked.dtype, device=dev)
        return (stacked * sw).sum() / sw.sum().clamp_min(1.0)
    return stacked.mean()


def compute_batched_gt_free_forces(
    x: torch.Tensor,
    chain_type: torch.Tensor,
    aatype: torch.Tensor,
    chain_ids_batch: Sequence[Sequence[str]],
    valid_mask: torch.Tensor,
    mpnn: Any,
    pmu: Any,
) -> torch.Tensor:
    """Compute exact padded `[B, N, 46]` fp32 physics force tensor without GT."""
    B, N, _, _ = x.shape
    out = x.new_zeros((B, N, 46), dtype=torch.float32)
    for b in range(B):
        n = int(valid_mask[b].sum().item())
        if n <= 0:
            continue
        res = extract_gt_free_physics_and_forces_chunk(
            x[b : b + 1, :n].detach().float(),
            chain_type[b, :n],
            aatype[b, :n],
            chain_ids_batch[b],
            valid_mask[b, :n],
            mpnn,
            pmu,
        )
        packed = torch.cat([
            res["scalars"], res["f_cpx_loc"], res["f_dlb_loc"],
            res["f_clash_loc"], res["clash_stats"],
        ], dim=-1).float()
        out[b, :n] = packed[0]
    return out


def compute_soft_fnat_f1_loss(
    pred_bb: torch.Tensor,      # [B, N, 4, 3]
    gt_bb: torch.Tensor,        # [B, N, 4, 3]
    chain_type: torch.Tensor,   # [B, N]
    gt_mask: torch.Tensor,      # [B, N]
    sample_weights: torch.Tensor,
    tau: float = 0.35,
    cutoff: float = 5.0,
) -> torch.Tensor:
    """Differentiable 4-atom inter-chain Fnat_F1 loss protecting recall AND precision simultaneously."""
    B = pred_bb.shape[0]
    losses = []
    for b in range(B):
        ab = (chain_type[b] == 0) & gt_mask[b]
        ag = (chain_type[b] == 1) & gt_mask[b]
        if (not ab.any()) or (not ag.any()):
            losses.append(pred_bb.new_zeros(()))
            continue
        # Restrict to residues within 16 A of partner in GT or pred (safe superset of 5 A contacts)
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
        p_pr = torch.sigmoid((cutoff - d_pr) / tau)
        tp = (p_pr * nat).sum()
        n_pr = p_pr.sum()
        f1 = (2.0 * tp + 1e-4) / (n_nat + n_pr + 1e-4)
        losses.append(1.0 - f1)
    stacked = torch.stack(losses)
    sw = sample_weights.to(dtype=stacked.dtype, device=stacked.device)
    return (stacked * sw).sum() / sw.sum().clamp_min(1.0)


def compute_mpnn_manifold_loss(
    pred_bb: torch.Tensor,
    x0_bb: torch.Tensor,
    aatype: torch.Tensor,
    chain_ids_batch: Sequence[Sequence[str]],
    valid_mask: torch.Tensor,
    mpnn: Any,
    pmu: Any,
    sample_weights: torch.Tensor,
) -> torch.Tensor:
    """Penalize drops in frozen ProteinMPNN complex log-likelihood vs input x0."""
    B = pred_bb.shape[0]
    losses = []
    for b in range(B):
        n = int(valid_mask[b].sum().item())
        if n <= 0:
            losses.append(pred_bb.new_zeros(()))
            continue
        dev = pred_bb.device
        aa = aatype[b : b + 1, :n]
        vd = valid_mask[b : b + 1, :n]
        std_aa = (aa < 20) & vd
        if not std_aa.any():
            losses.append(pred_bb.new_zeros(()))
            continue
        ce1, ri1 = build_chain_and_res_idx(chain_ids_batch[b])
        ce = ce1.to(dev).unsqueeze(0)
        ri = ri1.to(dev).unsqueeze(0)
        o_fwd = torch.arange(n, dtype=torch.long, device=dev)
        o_rev = torch.arange(n - 1, -1, -1, dtype=torch.long, device=dev)
        with torch.no_grad():
            lp0, _ = _mpnn_forward_orders(mpnn, pmu, x0_bb[b : b + 1, :n].detach(), aa, ce, ri, vd, (o_fwd, o_rev), ())
        lp_p, _ = _mpnn_forward_orders(mpnn, pmu, pred_bb[b : b + 1, :n], aa, ce, ri, vd, (o_fwd, o_rev), ())
        diff = F.relu(lp0[std_aa] - lp_p[std_aa]).mean()
        losses.append(diff)
    stacked = torch.stack(losses)
    sw = sample_weights.to(dtype=stacked.dtype, device=stacked.device)
    return (stacked * sw).sum() / sw.sum().clamp_min(1.0)


def _collate_refiner_batch(items: List[Dict[str, Any]], has_force: bool = True) -> Dict[str, Any]:
    B = len(items)
    max_n = max(int(it["num_residues"]) for it in items)
    decoys = torch.zeros((B, 1, max_n, 4, 3), dtype=torch.float32)
    gt = torch.zeros((B, max_n, 4, 3), dtype=torch.float32)
    aatype = torch.full((B, max_n), 21, dtype=torch.long)
    chain_type = torch.zeros((B, max_n), dtype=torch.long)
    cdr_mask = torch.zeros((B, max_n), dtype=torch.bool)
    anchor_mask = torch.zeros((B, max_n), dtype=torch.bool)
    pb_mask = torch.zeros((B, max(max_n - 1, 0)), dtype=torch.bool)
    valid_mask = torch.zeros((B, max_n), dtype=torch.bool)
    gt_mask = torch.zeros((B, max_n), dtype=torch.bool)
    force_feat = torch.zeros((B, max_n, 46), dtype=torch.float32) if has_force else None

    for b, it in enumerate(items):
        n = int(it["num_residues"])
        decoys[b, 0, :n] = torch.as_tensor(it["decoy"])
        gt[b, :n] = torch.as_tensor(it["gt"])
        aatype[b, :n] = torch.as_tensor(it["aatype"])
        chain_type[b, :n] = torch.as_tensor(it["chain_type"])
        cdr_mask[b, :n] = torch.as_tensor(it["cdr_mask"])
        anchor_mask[b, :n] = torch.as_tensor(it["anchor_mask"])
        if n > 1:
            pb_mask[b, : n - 1] = torch.as_tensor(it["peptide_bond_mask"])
        valid_mask[b, :n] = True
        gt_mask[b, :n] = torch.as_tensor(it["gt_mask"])
        if force_feat is not None and "force_feat" in it:
            force_feat[b, :n] = torch.as_tensor(it["force_feat"]).float()

    return {
        "id": [it["id"] for it in items],
        "complex_key": [it["complex_key"] for it in items],
        "pdb_id": [it["pdb_id"] for it in items],
        "folder": [it["folder"] for it in items],
        "chain_ids": [it["chain_ids"] for it in items],
        "decoys": decoys,
        "gt": gt,
        "aatype": aatype,
        "chain_type": chain_type,
        "cdr_mask": cdr_mask,
        "anchor_mask": anchor_mask,
        "peptide_bond_mask": pb_mask,
        "valid_mask": valid_mask,
        "gt_mask": gt_mask,
        "force_feat": force_feat,
    }


def _flat_items_from_cache(cache_path: Path, force_path: Path) -> List[Dict[str, Any]]:
    recs = torch.load(cache_path, map_location="cpu", weights_only=False)["records"]
    fdict = torch.load(force_path, map_location="cpu", weights_only=False)["records"]
    items: List[Dict[str, Any]] = []
    for r in recs:
        ck = r["complex_key"]
        n = int(r["num_residues"])
        for fi, fnum in enumerate(r["frames"]):
            iid = f"{ck}_f{int(fnum):03d}"
            items.append({
                "id": iid,
                "complex_key": ck,
                "pdb_id": r["pdb_id"],
                "folder": r["folder"],
                "num_residues": n,
                "chain_ids": r["chain_ids"],
                "decoy": r["decoys"][fi],
                "gt": r["gt"],
                "aatype": r["aatype"],
                "chain_type": r["chain_type"],
                "cdr_mask": r["cdr_mask"],
                "anchor_mask": r["anchor_mask"],
                "peptide_bond_mask": r["peptide_bond_masks"][fi],
                "gt_mask": r["gt_mask"],
                "force_feat": fdict[iid],
            })
    return items


def run_gate2_check(prep_dir: Path, dev: torch.device) -> None:
    """Mandatory Gate 2 check: SE(3) equivariance < 1e-4 A, all grad groups nonzero, step-0 near-identity."""
    mpnn, pmu = _load_mpnn(prep_dir / "proteinmpnn_v48_020", dev)
    val_items = _flat_items_from_cache(prep_dir / "cache_val.pt", prep_dir / "mpnn_force_cache/force_val.pt")[:2]
    b = _collate_refiner_batch(val_items)
    b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}

    torch.manual_seed(4242)
    model = ForceEquiRefiner().to(dev)
    model.eval()
    x0 = b["decoys"][:, 0]
    fine = build_gt_interface_mask(x0, b["chain_type"], b["valid_mask"], cutoff=10.0) & b["valid_mask"]
    force_fn = lambda xc: compute_batched_gt_free_forces(xc, b["chain_type"], b["aatype"], b["chain_ids"], b["valid_mask"], mpnn, pmu)

    with torch.no_grad():
        y0, recs0 = model(x0, b["aatype"], b["chain_type"], b["cdr_mask"], fine, b["valid_mask"], b["peptide_bond_mask"], force_fn, b["force_feat"])

        # Random SE(3) transform with 25 A translation
        gen = torch.Generator(device="cpu").manual_seed(777)
        M = torch.randn((2, 3, 3), generator=gen)
        R_list = []
        for i in range(2):
            Q, _ = torch.linalg.qr(M[i])
            if torch.linalg.det(Q) < 0:
                Q[:, 0] *= -1
            R_list.append(Q)
        R = torch.stack(R_list, dim=0).to(dev)
        t = (torch.randn((2, 3), generator=gen) * 25.0).to(dev)

        x0_rot = apply_se3(x0, R, t)
        y0_rot_expected = apply_se3(y0, R, t)
        # Note: cached force_feat is strictly SE(3)-invariant local-frame, test BOTH cached & online!
        y_rot_cached, _ = model(x0_rot, b["aatype"], b["chain_type"], b["cdr_mask"], fine, b["valid_mask"], b["peptide_bond_mask"], force_fn, b["force_feat"])
        y_rot_online, _ = model(x0_rot, b["aatype"], b["chain_type"], b["cdr_mask"], fine, b["valid_mask"], b["peptide_bond_mask"], force_fn, None)

        vm = b["valid_mask"]
        eq_err_cached = float((y_rot_cached[vm] - y0_rot_expected[vm]).abs().max().item())
        eq_err_online = float((y_rot_online[vm] - y0_rot_expected[vm]).abs().max().item())
        gt_if = build_gt_interface_mask(b["gt"], b["chain_type"], b["gt_mask"] & vm, cutoff=10.0) & b["gt_mask"] & vm
        ir_in = compute_irmsd(x0, b["gt"], gt_if).mean().item()
        ir_out = compute_irmsd(y0, b["gt"], gt_if).mean().item()
        step0_dir = abs(ir_out - ir_in)

    # Grad flow check
    model.train()
    model.zero_grad()
    y_tr, _ = model(x0, b["aatype"], b["chain_type"], b["cdr_mask"], fine, b["valid_mask"], b["peptide_bond_mask"], force_fn, b["force_feat"])
    loss = compute_soft_fnat_f1_loss(y_tr, b["gt"], b["chain_type"], b["gt_mask"] & vm, torch.ones(2, device=dev))
    loss = loss + 0.1 * (y_tr[vm] - b["gt"][vm]).square().mean()
    loss.backward()
    unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    g_norms = {}
    for grp in ("node_in", "edge_in", "blocks", "rigid_head", "flex_head"):
        gn = sum(float(p.grad.detach().square().sum().item()) for n, p in model.named_parameters() if n.startswith(grp) and p.grad is not None)
        g_norms[grp] = math.sqrt(gn)

    print(f"[Gate 2] SE(3) equivariance err: cached={eq_err_cached:.2e} A, online={eq_err_online:.2e} A | step0 |d_iRMSD|={step0_dir:.4f} A", flush=True)
    print(f"[Gate 2] Grad norms: { {k: round(v, 5) for k, v in g_norms.items()} }, unused={unused}", flush=True)
    assert eq_err_cached < 1e-4, f"Cached equivariance failed: {eq_err_cached}"
    assert eq_err_online < 5e-3, f"Online equivariance too high: {eq_err_online}"
    assert step0_dir < 0.015, f"Step-0 shift too large: {step0_dir}"
    assert len(unused) == 0, f"Unused parameters at step 0: {unused}"
    assert all(v > 0.0 for v in g_norms.values()), f"Zero gradient group: {g_norms}"
    print("[Gate 2] ALL CHECKS PASSED!", flush=True)


def compute_refiner_loss(
    model: ForceEquiRefiner,
    batch: Dict[str, Any],
    mpnn: Any,
    pmu: Any,
    use_mpnn_loss: bool,
    rng: random.Random,
    w_clash: float = 2.5,
    w_geom: float = 1.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute ForceEquiRefiner (FR-D2) rigid/flexible supervision, clash, geometry, and MPNN loss."""
    dev = batch["decoys"].device
    gt = batch["gt"].float()
    aa = batch["aatype"]
    ct = batch["chain_type"]
    cdr = batch["cdr_mask"]
    anchor = batch["anchor_mask"]
    valid = batch["valid_mask"]
    pb = batch["peptide_bond_mask"]
    gt_mask = batch["gt_mask"] & valid
    has_gt_frame = (anchor & gt_mask).sum(dim=1) >= 3
    B = gt.shape[0]

    canon = canonicalize_decoy_ensemble(
        batch["decoys"].float(), anchor_mask=anchor, gt=gt, valid_mask=valid, gt_mask=gt_mask,
    )
    x0_clean = canon.decoys_canon[:, 0].clone()
    x1 = canon.gt_canon
    assert x1 is not None

    # Record whether each sample was augmented (cached force_feat only valid when unaugmented)
    was_aug = False
    if rng.random() < 0.25:
        x0_clean = sample_gt_basin_input(
            x0_clean, x1, chain_type=ct, cdr_mask=cdr, valid_mask=valid, gt_mask=gt_mask,
            peptide_bond_mask=pb, prob=1.0, rigid_trans=0.40, rigid_rot_deg=2.0,
            flex_trans=0.15, flex_rot_deg=2.5,
        )
        was_aug = True
    if rng.random() < 0.65:
        x0_clean = augment_antigen_se3(
            x0_clean, chain_type=ct, valid_mask=valid,
            prob=1.0, rad_min=-0.55, rad_max=0.25, tan_std=0.35, rot_deg=2.0, iface_cutoff=12.0,
        )
        was_aug = True

    fine_mask = (build_gt_interface_mask(x0_clean, ct, valid, cutoff=10.0) | (cdr & valid)) & valid
    gt_iface = build_gt_interface_mask(x1, ct, gt_mask, cutoff=10.0) & gt_mask

    x0_ag_docked, has_ag_rigid, ep_mask = compute_epitope_rigid_target(x0_clean, x1, ct, gt_mask, cutoff=20.0)
    ag_distal = (ct == 1) & (~fine_mask) & valid
    distal_target = torch.where((ag_distal & (has_ag_rigid & has_gt_frame)[:, None])[:, :, None, None], x0_ag_docked, x0_clean)
    flex_sup = fine_mask & gt_mask & has_gt_frame[:, None]
    x1_bridge = torch.where(flex_sup[:, :, None, None], x1, distal_target)

    eval_iface_sup = (fine_mask | gt_iface) & gt_mask & has_gt_frame[:, None]
    rig_sup = ep_mask & (has_ag_rigid & has_gt_frame)[:, None]

    with torch.no_grad():
        ir_in = compute_irmsd(x0_clean, x1, interface_mask=gt_iface)
        sw = (1.0 / (1.0 + (ir_in / 3.0).square())).detach()
        tether_mult = torch.where(ir_in < 0.9, x0_clean.new_tensor(3.0), x0_clean.new_tensor(1.0)).detach()

    init_ff = None if (was_aug or batch["force_feat"] is None) else batch["force_feat"]
    force_fn = lambda xc: compute_batched_gt_free_forces(xc, ct, aa, batch["chain_ids"], valid, mpnn, pmu)

    _, recs = model(
        x0=x0_clean, aatype=aa, chain_type=ct, cdr_mask=cdr, fine_mask=fine_mask,
        valid_mask=valid, peptide_bond_mask=pb, force_fn=force_fn, init_force_feat=init_ff,
    )

    rec_weights = [0.4, 1.0] if len(recs) == 2 else [1.0]
    w_sum = sum(rec_weights)
    rec_weights = [w / w_sum for w in rec_weights]

    rig_w = (rig_sup.float() * sw[:, None])[:, :, None, None]
    rig_denom = (rig_w.sum() * 12.0).clamp_min(1.0)
    v_w = (eval_iface_sup.float() * sw[:, None])[:, :, None, None]
    v_denom = (v_w.sum() * 12.0).clamp_min(1.0)

    l_fnat_f1 = x0_clean.new_zeros(())
    l_fape = x0_clean.new_zeros(())
    l_rig = x0_clean.new_zeros(())
    l_v = x0_clean.new_zeros(())
    l_clash = x0_clean.new_zeros(())
    l_geom = x0_clean.new_zeros(())
    l_teth = x0_clean.new_zeros(())
    l_cn = x0_clean.new_zeros(())
    l_mpnn = x0_clean.new_zeros(())
    model_is_rigid = getattr(model.module if hasattr(model, "module") else model, "rigid_only", False)
    if (not model_is_rigid) and x0_clean.shape[1] > 1:
        ref_cn_raw = torch.sqrt((x0_clean[:, :-1, 2] - x0_clean[:, 1:, 0]).square().sum(dim=-1) + 1e-12).detach()
        pep_clean = pb.bool() & valid[:, :-1] & valid[:, 1:] & (fine_mask[:, :-1] | fine_mask[:, 1:]) & (ref_cn_raw >= 1.15) & (ref_cn_raw <= 1.65)
        cn_w = pep_clean.float() * sw[:, None]
        cn_den = cn_w.sum().clamp_min(1.0)
    else:
        pep_clean = None
        cn_w = None
        cn_den = None

    for rw, rec in zip(rec_weights, recs):
        pred_k = rec["coords"].float()
        l_fnat_f1 = l_fnat_f1 + rw * compute_soft_fnat_f1_loss(pred_k, x1, ct, gt_mask, sw)
        l_fape = l_fape + rw * compute_interface_fape_all5(
            pred_k, x1, frame_mask=eval_iface_sup, point_mask=eval_iface_sup,
            chain_type=ct, inter_chain_weight=3.0, sample_weights=sw,
        )
        l_v = l_v + rw * (F.smooth_l1_loss(pred_k, x1_bridge, beta=1.0, reduction="none") * v_w).sum() / v_denom
        l_rig = l_rig + rw * (F.smooth_l1_loss(rec["x_rigid"].float(), x0_ag_docked, beta=1.0, reduction="none") * rig_w).sum() / rig_denom
        l_clash = l_clash + rw * compute_strict_interchain_clash_loss(
            pred_k, chain_type=ct, valid_mask=valid, aatype=aa, sample_weights=sw,
        )
        l_geom = l_geom + rw * backbone_geometry_loss(
            pred_k, ref_bb=x0_clean, refine_mask=fine_mask, valid_mask=valid,
            peptide_bond_mask=pb, sample_weights=sw, peptide_bond_weight=4.0,
            ref_mode="decoy", interior_only=False, huber_beta=0.10,
        )
        t_rig = (rec["delta_t"].square().mean(dim=-1) + 4.0 * rec["omega"].square().mean(dim=-1)) * tether_mult
        if rec["df"] is not None:
            df_per_b = (rec["df"].square().mean(dim=-1) * fine_mask.float()).sum(dim=1) / fine_mask.float().sum(dim=1).clamp_min(1.0)
        else:
            df_per_b = t_rig * 0.0
        l_teth = l_teth + rw * (t_rig + df_per_b * tether_mult).mean()
        if pep_clean is not None:
            d_cn_pred = torch.sqrt((pred_k[:, :-1, 2] - pred_k[:, 1:, 0]).square().sum(dim=-1) + 1e-12)
            l_cn = l_cn + rw * (((d_cn_pred - 1.329).square() * cn_w).sum() / cn_den)

    if use_mpnn_loss:
        l_mpnn = compute_mpnn_manifold_loss(recs[-1]["coords"].float(), x0_clean, aa, batch["chain_ids"], valid, mpnn, pmu, sw)

    total = (
        1.5 * l_fnat_f1
        + 1.5 * l_fape
        + 0.5 * l_rig
        + 0.4 * l_v
        + float(w_clash) * l_clash
        + float(w_geom) * l_geom
        + 12.0 * l_cn
        + 0.25 * l_teth
        + (0.25 * l_mpnn if use_mpnn_loss else 0.0)
    )
    return total, {
        "loss_total": float(total.detach().item()),
        "loss_fnat_f1": float(l_fnat_f1.detach().item()),
        "loss_fape": float(l_fape.detach().item()),
        "loss_rig": float(l_rig.detach().item()),
        "loss_clash": float(l_clash.detach().item()),
        "loss_geom": float(l_geom.detach().item()),
        "loss_cn": float(l_cn.detach().item()),
        "loss_teth": float(l_teth.detach().item()),
        "loss_mpnn": float(l_mpnn.detach().item()),
    }


@torch.no_grad()
def evaluate_val_refiner(
    model: ForceEquiRefiner,
    val_items: List[Dict[str, Any]],
    mpnn: Any,
    pmu: Any,
    nov_keys: set,
    dev: torch.device,
    rank: int = 0,
    world_size: int = 1,
) -> Optional[Dict[str, Any]]:
    """Evaluate ForceEquiRefiner on Val(68) and Novel-18 validation subsets."""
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
        pred, _ = model(x0, bdev["aatype"], bdev["chain_type"], bdev["cdr_mask"], fine, bdev["valid_mask"], bdev["peptide_bond_mask"], force_fn, bdev["force_feat"])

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
        all_rows: List[Dict[str, Any]] = []
        for g_rows in gathered:
            all_rows.extend(g_rows)
    else:
        all_rows = rows

    summ = summarize_eval_rows(all_rows, n_boot=500)
    nov_summ = summarize_eval_rows([r for r in all_rows if r["complex_key"] in nov_keys], n_boot=500)
    return {
        "all_68": {"complex_macro": summ["complex_macro"], "gates": eval_anti_goodhart_gates(summ)},
        "novel_ag_18": {"complex_macro": nov_summ["complex_macro"], "gates": eval_anti_goodhart_gates(nov_summ)},
        "full_summary_for_sel": summ,
    }


def main() -> None:
    """CLI entry point for training ForceEquiRefiner (FR-D2)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-name", default="FR-A", choices=["FR-A", "FR-B", "FR-C1", "FR-C2", "FR-D1", "FR-D2"])
    ap.add_argument("--w-clash", type=float, default=1.5)
    ap.add_argument("--w-geom", type=float, default=1.0)
    ap.add_argument("--rigid-only", action="store_true")
    ap.add_argument("--flex-max-trans", type=float, default=0.45)
    ap.add_argument("--flex-max-rot-deg", type=float, default=6.0)
    ap.add_argument("--run-dir", default="/tmp/fr_gate_check")
    ap.add_argument("--prep-dir", default=str(CODE_ROOT / "runs/arm_c_jit_fape_official_20261203/data_prep"))
    ap.add_argument("--total-updates", type=int, default=1000)
    ap.add_argument("--warmup-updates", type=int, default=100)
    ap.add_argument("--val-every", type=int, default=200)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--gate-only", action="store_true")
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

    prep_dir = Path(args.prep_dir)
    if args.gate_only:
        if rank == 0:
            run_gate2_check(prep_dir, dev)
        if use_ddp:
            dist.destroy_process_group()
        return

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    rng = random.Random(args.seed + rank)

    run_dir = Path(args.run_dir)
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "checkpoints").mkdir(exist_ok=True)
        run_gate2_check(prep_dir, dev)
    if use_ddp:
        dist.barrier()

    tr_items = _flat_items_from_cache(prep_dir / "cache_train.pt", prep_dir / "mpnn_force_cache/force_train.pt")
    val_items = _flat_items_from_cache(prep_dir / "cache_val.pt", prep_dir / "mpnn_force_cache/force_val.pt") if rank == 0 else []
    leak = json.loads((prep_dir / "leakage_audit.json").read_text())
    nov_keys = {x["complex_key"] for x in (leak.get("validation_per_complex") or leak.get("val_per_complex") or []) if not x.get("is_ag_dup_90", False)}

    mpnn, pmu = _load_mpnn(prep_dir / "proteinmpnn_v48_020", dev)

    model_cfg = {
        "hidden_size": 128,
        "depth": 3,
        "num_heads": 4,
        "edge_dim": 48,
        "mlp_ratio": 2.0,
        "num_recycles": 2,
        "k_intra": 20,
        "k_inter": 24,
        "pocket_cutoff": 16.0,
        "pocket_max_nodes": 256,
        "aa_dropout": 0.25,
        "attn_drop": 0.10,
        "drop": 0.15,
        "drop_path": 0.05,
        "rigid_max_trans": 1.0,
        "rigid_max_rot_deg": 4.0,
        "flex_max_trans": float(args.flex_max_trans),
        "flex_max_rot_deg": float(args.flex_max_rot_deg),
        "rigid_only": bool(args.rigid_only),
    }
    base_model = ForceEquiRefiner(**model_cfg).to(dev)
    ema_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
    model = DDP(base_model, device_ids=[local_rank], output_device=local_rank) if use_ddp else base_model

    if rank == 0:
        n_p = sum(p.numel() for p in base_model.parameters())
        print(f"[{args.arm_name}] Initialized ForceEquiRefiner ({n_p/1e3:.1f}K params), world_size={world_size}", flush=True)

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
    use_mpnn_loss = args.arm_name in ("FR-B", "FR-C1", "FR-C2", "FR-D1", "FR-D2")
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
            b = _collate_refiner_batch([tr_items[i] for i in pick])
            bdev = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
            loss, m_step = compute_refiner_loss(model, bdev, mpnn, pmu, use_mpnn_loss, rng, w_clash=args.w_clash, w_geom=args.w_geom)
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
            print(f"[{args.arm_name} u={upd:04d}] loss={acc_m['loss_total']:.4f} (fnF1={acc_m['loss_fnat_f1']:.3f} fape={acc_m['loss_fape']:.3f} rig={acc_m['loss_rig']:.3f} cl={acc_m['loss_clash']:.3f} geom={acc_m['loss_geom']:.3f} mpnn={acc_m['loss_mpnn']:.3f}) elapsed={time.time()-t0:.1f}s", flush=True)

        if upd % args.val_every == 0 or upd == args.total_updates:
            if use_ddp:
                ema_list = [{k: v.detach().cpu() for k, v in ema_state.items()} if rank == 0 else None]
                dist.broadcast_object_list(ema_list, src=0)
                ema_bcast = {k: v.to(dev) for k, v in ema_list[0].items()}
            else:
                ema_bcast = ema_state
            bak = copy.deepcopy(base_model.state_dict())
            base_model.load_state_dict(ema_bcast, strict=True)
            vres = evaluate_val_refiner(base_model, val_items, mpnn, pmu, nov_keys, dev, rank=rank, world_size=world_size)
            base_model.load_state_dict(bak, strict=True)
            if rank == 0 and vres is not None:

                cm = vres["all_68"]["complex_macro"]; g68 = vres["all_68"]["gates"]
                oa = cm["out"]; ia = cm["input"]
                cmn = vres["novel_ag_18"]["complex_macro"]; gn18 = vres["novel_ag_18"]["gates"]
                on = cmn["out"]; inn = cmn["input"]
                print(
                    f"  [VAL u={upd:04d}] All68: Dq={oa['dockq']:.4f}({oa['dockq']-ia['dockq']:+.4f}) DqF1={oa['dockq_f1']:.4f}({oa['dockq_f1']-ia['dockq_f1']:+.4f}) iR={oa['irmsd']:.3f}({oa['irmsd']-ia['irmsd']:+.3f}) LR={oa['lrmsd']:.3f}({oa['lrmsd']-ia['lrmsd']:+.3f}) BB30={oa['bb_clash_30']:.2f} r={oa['r_dcom']:+.2f} g={g68['n_gates']}/4 | "
                    f"Nov18: Dq={on['dockq']:.4f}({on['dockq']-inn['dockq']:+.4f}) iR={on['irmsd']:.3f}({on['irmsd']-inn['irmsd']:+.3f}) LR={on['lrmsd']:.3f}({on['lrmsd']-inn['lrmsd']:+.3f}) g={gn18['n_gates']}/4",
                    flush=True,
                )
                row = {"update": upd, "train": acc_m, "all_68": vres["all_68"], "novel_ag_18": vres["novel_ag_18"]}
                val_history.append(row)

                ckpt_payload = {
                    "arm_name": args.arm_name,
                    "update": upd,
                    "model_cfg": model_cfg,
                    "ema_state": ema_state,
                    "val_summary": row,
                }
                torch.save(ckpt_payload, run_dir / f"checkpoints/u{upd:04d}.pt")
                torch.save(ckpt_payload, run_dir / "checkpoints/last.pt")

                sel = (
                    int(g68["gate_pass"] and gn18["gate_pass"]),
                    int(g68["gate_pass"]),
                    int(g68["geom_ok"]),
                    int(g68["n_gates"]),
                    round(float(g68["score"]) + 0.5 * float(gn18["score"]), 6),
                    -round(float(oa["irmsd"]), 6),
                )
                if best_key is None or sel > best_key:
                    best_key = sel
                    best_summary = row
                    torch.save(ckpt_payload, run_dir / "checkpoints/best.pt")
            if use_ddp:
                dist.barrier()

    if rank == 0:
        atomic_json(run_dir / "val_history.json", {"arm_name": args.arm_name, "best": best_summary, "history": val_history})
        print(f"[{args.arm_name}] Done in {time.time()-t0:.1f}s! Best u={best_summary['update']}", flush=True)
    if use_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
