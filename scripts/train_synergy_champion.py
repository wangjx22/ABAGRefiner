#!/usr/bin/env python3
"""Stage-1 Supervised Training & Gate-F0 Verification for `SynergyEquiRefiner` (`M6_synergy_s1` / `FR-F`).

Combines ONLY the Val(68)-verified Phase-1 winners:
  - Architecture: `SynergyEquiRefiner` = `K1` (AdaLN-Zero + SparseInterfacePairTriangle)
                  + `B1` (OpenDDE-v2 SC) + `M2` (Meta-LineSearch) + `M3` (36D Meta-SGD TTA, tta_steps=2).
  - Objective:    Precision-Balanced `K2` (`Lorentzian-DockQ_F1` using harmonic F1 + explicit non-native
                  contact precision guard + precision-balanced 4.5/6.0/8.0 A funnel + moderated unthrottled
                  Stage-1 docking + `w_sc=0.35` + strengthened `w_clash=3.0` + equilibrium preservation).

Strictly zero blind-test contact: trains ONLY on `mini_train_160` (or `train_833` in Phase 3) and selects
checkpoints strictly on `Val(68)` requiring 4/4 Anti-Goodhart gates.
"""
from __future__ import annotations

import argparse
import copy
import inspect
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dhn_jit.geometry.se3 import (  # noqa: E402
    _so3_exp_batch,
    apply_se3,
    augment_antigen_se3,
    backbone_geometry_loss,
    build_gt_interface_mask,
    build_virtual_cb,
    canonicalize_decoy_ensemble,
    compute_epitope_rigid_target,
    compute_irmsd,
    kabsch_transform,
    sample_gt_basin_input,
)
from dhn_jit.models.allosteric_equi_refiner import infer_subchains_and_roles  # noqa: E402
from dhn_jit.models.meta_optimizer_se3 import compute_label_free_phys_funnel_per_sample  # noqa: E402
from dhn_jit.models.nextgen_equi_modules import compute_opendde_sc_loss  # noqa: E402
from dhn_jit.models.synergy_equi_refiner import SynergyEquiRefiner  # noqa: E402
from dhn_jit.training.recovery import atomic_json  # noqa: E402
from extract_mpnn_force_cache import _load_mpnn  # noqa: E402
from train_allosteric_refiner import (  # noqa: E402
    _build_complete_templates_per_complex,
    _collate_with_x1_full,
    compute_excess_inter_and_intra_clash_loss,
    compute_local_intra_fape_all5,
    compute_recall_balanced_fnat_loss,
    compute_shell_elastic_strain_loss,
    compute_weighted_interface_fape_all5,
    evaluate_val_fast,
    perturb_single_loop_clash,
)
from train_force_refiner import (  # noqa: E402
    _collate_refiner_batch,
    _flat_items_from_cache,
    compute_batched_gt_free_forces,
)
from verify_allosteric_models import _cn_rmse_133, _rand_se3  # noqa: E402


# ---------------------------------------------------------------------------
# Precision-Balanced K2 Objectives (Harmonic F1 + Non-Native Contact Guard)
# ---------------------------------------------------------------------------

def compute_precision_balanced_lorentzian_dockq_loss(
    pred_bb: torch.Tensor,         # [B, N, 4, 3]
    x0_bb: torch.Tensor,           # [B, N, 4, 3]
    gt_bb: torch.Tensor,           # [B, N, 4, 3]
    chain_type: torch.Tensor,      # [B, N]
    gt_mask: torch.Tensor,         # [B, N]
    gt_iface: torch.Tensor,        # [B, N]
    sample_weights: torch.Tensor,  # [B]
    fnat_tau: float = 0.35,
    fnat_f1_blend: float = 0.85,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Precision-Balanced Lorentzian-DockQ_F1 surrogate (NO explicit 1-Prec repulsion!).

        fnat_bal = (1 - fnat_f1_blend) * Fnat_recall + fnat_f1_blend * Fnat_F1
        DockQ_bal = (fnat_bal + 1/(1+(iRMSD_soft/1.5)^2) + 1/(1+(LRMSD_soft/8.5)^2)) / 3
        Loss = 1 - DockQ_bal

    Uses 85% harmonic F1 + 15% recall (sits cleanly between K2's 50/50 recall-heavy optimum
    which gave dPrec=-0.031 and raw 1-Prec repulsion which gave dPrec=+0.049!).
    """
    B = pred_bb.shape[0]
    dev = pred_bb.device
    pred32 = pred_bb.float()
    gt32 = gt_bb.detach().float()

    losses = []
    f1_vals, prec_vals, ir_vals, lr_vals, dq_vals = [], [], [], [], []

    for b in range(B):
        ab = (chain_type[b] == 0) & gt_mask[b]
        ag = (chain_type[b] == 1) & gt_mask[b]
        if int(ab.sum().item()) < 3 or int(ag.sum().item()) < 3:
            losses.append(pred32.new_zeros(()))
            continue

        with torch.no_grad():
            d_ca_gt = torch.cdist(gt32[b, ab, 1], gt32[b, ag, 1], compute_mode="donot_use_mm_for_euclid_dist")
            d_ca_pr = torch.cdist(pred32[b, ab, 1].detach(), pred32[b, ag, 1].detach(), compute_mode="donot_use_mm_for_euclid_dist")
            ab_keep = (d_ca_gt.amin(dim=1) < 16.0) | (d_ca_pr.amin(dim=1) < 16.0)
            ag_keep = (d_ca_gt.amin(dim=0) < 16.0) | (d_ca_pr.amin(dim=0) < 16.0)

        if ab_keep.any() and ag_keep.any():
            gt_ab_c = gt32[b, ab][ab_keep].reshape(-1, 3)
            gt_ag_c = gt32[b, ag][ag_keep].reshape(-1, 3)
            pr_ab_c = pred32[b, ab][ab_keep].reshape(-1, 3)
            pr_ag_c = pred32[b, ag][ag_keep].reshape(-1, 3)
            with torch.no_grad():
                d_nat = torch.cdist(gt_ab_c, gt_ag_c, compute_mode="donot_use_mm_for_euclid_dist")
                nat = (d_nat < 5.0).float()
                n_nat = nat.sum()
            if n_nat >= 1.0:
                d_pr = torch.sqrt(((pr_ab_c.unsqueeze(1) - pr_ag_c.unsqueeze(0)).square().sum(dim=-1)) + 1e-12)
                p_pr = torch.sigmoid((5.0 - d_pr) / fnat_tau)
                tp = (p_pr * nat).sum()
                p_tot = p_pr.sum()
                fnat_rec = tp / n_nat
                fnat_f1 = (2.0 * tp + 1e-4) / (n_nat + p_tot + 1e-4)
                fnat_bal = (1.0 - fnat_f1_blend) * fnat_rec + fnat_f1_blend * fnat_f1
                prec_pr = (tp + 1e-4) / (p_tot + 1e-4)
                prec_vals.append(float(prec_pr.detach().item()))
            else:
                fnat_bal = pred32.new_tensor(1.0)
                fnat_f1 = fnat_bal
        else:
            fnat_bal = pred32.new_zeros(())
            fnat_f1 = fnat_bal

        # Soft iRMSD via Envelope Theorem (detached Kabsch)
        if_b = gt_iface[b] & gt_mask[b]
        if int(if_b.sum().item()) >= 3:
            mob_if = pred32[b, if_b].reshape(1, -1, 3)
            tgt_if = gt32[b, if_b].reshape(1, -1, 3)
            with torch.no_grad():
                R_if, t_if = kabsch_transform(mob_if.detach(), tgt_if)
            al_if = apply_se3(mob_if, R_if, t_if)
            irmsd_soft = torch.sqrt(((al_if - tgt_if).square().sum(dim=-1)).mean() + 1e-4)
        else:
            irmsd_soft = pred32.new_zeros(())

        # Soft LRMSD (align Ab onto GT Ab, measure Ag ligand RMSD)
        mob_ab = pred32[b, ab].reshape(1, -1, 3)
        tgt_ab = gt32[b, ab].reshape(1, -1, 3)
        mob_ag = pred32[b, ag].reshape(1, -1, 3)
        tgt_ag = gt32[b, ag].reshape(1, -1, 3)
        with torch.no_grad():
            R_rec, t_rec = kabsch_transform(mob_ab.detach(), tgt_ab)
        al_ag = apply_se3(mob_ag, R_rec, t_rec)
        lrmsd_soft = torch.sqrt(((al_ag - tgt_ag).square().sum(dim=-1)).mean() + 1e-4)

        l_ir = 1.0 / (1.0 + (irmsd_soft / 1.5).square())
        l_lr = 1.0 / (1.0 + (lrmsd_soft / 8.5).square())
        dq_bal = (fnat_bal + l_ir + l_lr) / 3.0
        losses.append(1.0 - dq_bal)

        f1_vals.append(float(fnat_f1.detach().item()))
        ir_vals.append(float(irmsd_soft.detach().item()))
        lr_vals.append(float(lrmsd_soft.detach().item()))
        dq_vals.append(float(dq_bal.detach().item()))

    st = torch.stack(losses)
    sw = sample_weights.to(dtype=st.dtype, device=dev)
    loss_val = (st * sw).sum() / sw.sum().clamp_min(1.0)
    stats = {
        "dq_f1_soft": float(np.mean(dq_vals)) if dq_vals else 0.0,
        "fnat_f1_soft": float(np.mean(f1_vals)) if f1_vals else 0.0,
        "prec_soft": float(np.mean(prec_vals)) if prec_vals else 0.0,
        "irmsd_soft": float(np.mean(ir_vals)) if ir_vals else 0.0,
        "lrmsd_soft": float(np.mean(lr_vals)) if lr_vals else 0.0,
    }
    return loss_val, stats


def compute_precision_contact_funnel_loss(
    pred_bb: torch.Tensor,         # [B, N, 4, 3]
    gt_bb: torch.Tensor,           # [B, N, 4, 3]
    chain_type: torch.Tensor,      # [B, N]
    aatype: torch.Tensor,          # [B, N]
    gt_mask: torch.Tensor,         # [B, N]
    sample_weights: torch.Tensor,  # [B]
    fnat_f1_blend: float = 0.85,
) -> torch.Tensor:
    """Precision-guarded multi-cutoff contact funnel across (4.5 A, 6.0 A, 8.0 A) using F1 + Precision only."""
    B = pred_bb.shape[0]
    dev = pred_bb.device
    pred32 = pred_bb.float()
    gt32 = gt_bb.detach().float()
    cb_pr = build_virtual_cb(pred32)
    cb_gt = build_virtual_cb(gt32).detach()
    a5_pr = torch.cat([pred32, cb_pr.unsqueeze(-2)], dim=-2)
    a5_gt = torch.cat([gt32, cb_gt.unsqueeze(-2)], dim=-2)
    has_cb = gt_mask & (aatype != 5) & (aatype < 20)

    losses = []
    for b in range(B):
        ab = (chain_type[b] == 0) & gt_mask[b]
        ag = (chain_type[b] == 1) & gt_mask[b]
        if (not ab.any()) or (not ag.any()):
            losses.append(pred32.new_zeros(()))
            continue

        with torch.no_grad():
            d_ca_gt = torch.cdist(gt32[b, ab, 1], gt32[b, ag, 1], compute_mode="donot_use_mm_for_euclid_dist")
            d_ca_pr = torch.cdist(pred32[b, ab, 1].detach(), pred32[b, ag, 1].detach(), compute_mode="donot_use_mm_for_euclid_dist")
            ab_keep = (d_ca_gt.amin(dim=1) < 18.0) | (d_ca_pr.amin(dim=1) < 18.0)
            ag_keep = (d_ca_gt.amin(dim=0) < 18.0) | (d_ca_pr.amin(dim=0) < 18.0)

        if (not ab_keep.any()) or (not ag_keep.any()):
            losses.append(pred32.new_zeros(()))
            continue

        loss_b = pred32.new_zeros(())

        # Shell 1: 4.5 A backbone 4-atom contacts (85% F1 + 15% Recall, zero 1-Prec separation bias!)
        gt_ab4 = gt32[b, ab][ab_keep].reshape(-1, 3)
        gt_ag4 = gt32[b, ag][ag_keep].reshape(-1, 3)
        pr_ab4 = pred32[b, ab][ab_keep].reshape(-1, 3)
        pr_ag4 = pred32[b, ag][ag_keep].reshape(-1, 3)
        with torch.no_grad():
            nat45 = (torch.cdist(gt_ab4, gt_ag4, compute_mode="donot_use_mm_for_euclid_dist") < 4.5).float()
            n45 = nat45.sum()
        if n45 >= 1.0:
            d45 = torch.sqrt(((pr_ab4.unsqueeze(1) - pr_ag4.unsqueeze(0)).square().sum(dim=-1)) + 1e-12)
            p45 = torch.sigmoid((4.5 - d45) / 0.35)
            tp45 = (p45 * nat45).sum()
            rec45 = tp45 / n45
            f1_45 = (2.0 * tp45 + 1e-4) / (n45 + p45.sum() + 1e-4)
            loss_b = loss_b + 0.40 * (fnat_f1_blend * (1.0 - f1_45) + (1.0 - fnat_f1_blend) * (1.0 - rec45))

        # Shell 2: 6.0 A 5-atom residue-pair min-dist contacts (85% F1 + 15% Recall)
        g5_ab = a5_gt[b, ab][ab_keep]
        g5_ag = a5_gt[b, ag][ag_keep]
        p5_ab = a5_pr[b, ab][ab_keep]
        p5_ag = a5_pr[b, ag][ag_keep]
        na, nb = p5_ab.shape[0], p5_ag.shape[0]
        with torch.no_grad():
            dg6 = torch.cdist(g5_ab.reshape(-1, 3), g5_ag.reshape(-1, 3), compute_mode="donot_use_mm_for_euclid_dist").reshape(na, 5, nb, 5).amin(dim=(1, 3))
            nat60 = (dg6 < 6.0).float()
            n60 = nat60.sum()
        if n60 >= 1.0:
            d5_all = torch.sqrt(((p5_ab[:, None, :, None, :] - p5_ag[None, :, None, :, :]).square().sum(dim=-1)) + 1e-12)
            d60 = d5_all.amin(dim=(2, 3))
            p60 = torch.sigmoid((6.0 - d60) / 0.45)
            tp60 = (p60 * nat60).sum()
            rec60 = tp60 / n60
            f1_60 = (2.0 * tp60 + 1e-4) / (n60 + p60.sum() + 1e-4)
            loss_b = loss_b + 0.35 * (fnat_f1_blend * (1.0 - f1_60) + (1.0 - fnat_f1_blend) * (1.0 - rec60))

        # Shell 3: 8.0 A virtual-CB long-range funnel (85% F1 + 15% Recall)
        ab_cb = (chain_type[b] == 0) & has_cb[b]
        ag_cb = (chain_type[b] == 1) & has_cb[b]
        if ab_cb.any() and ag_cb.any():
            with torch.no_grad():
                nat80 = (torch.cdist(cb_gt[b, ab_cb], cb_gt[b, ag_cb], compute_mode="donot_use_mm_for_euclid_dist") < 8.0).float()
                n80 = nat80.sum()
            if n80 >= 1.0:
                d80 = torch.sqrt(((cb_pr[b, ab_cb].unsqueeze(1) - cb_pr[b, ag_cb].unsqueeze(0)).square().sum(dim=-1)) + 1e-12)
                p80 = torch.sigmoid((8.0 - d80) / 0.60)
                tp80 = (p80 * nat80).sum()
                rec80 = tp80 / n80
                f1_80 = (2.0 * tp80 + 1e-4) / (n80 + p80.sum() + 1e-4)
                loss_b = loss_b + 0.25 * (fnat_f1_blend * (1.0 - f1_80) + (1.0 - fnat_f1_blend) * (1.0 - rec80))

        losses.append(loss_b)

    st = torch.stack(losses)
    sw = sample_weights.to(dtype=st.dtype, device=dev)
    return (st * sw).sum() / sw.sum().clamp_min(1.0)


# ---------------------------------------------------------------------------
# Gate-F0 Self-Verification (Before Training!)
# ---------------------------------------------------------------------------

def run_gate_f0_verify(
    model_cfg: Dict[str, Any],
    warm_start_ckpt: str,
    prep_dir: Path,
    dev: torch.device,
) -> Dict[str, Any]:
    """Strict pre-training Gate-F0 verification on BOTH VH+VL & VHH complexes."""
    # 1. Zero-gt signature check
    forbidden = {"gt", "gt_mask", "target", "label", "x_gt", "y_gt", "native"}
    for fn_name, fn in [
        ("SynergyEquiRefiner.forward", SynergyEquiRefiner.forward),
        ("SynergyEquiRefiner._run_label_free_meta_tta", SynergyEquiRefiner._run_label_free_meta_tta),
        ("SynergyEquiRefiner.forward_rl_group", SynergyEquiRefiner.forward_rl_group),
        ("compute_label_free_phys_funnel_per_sample", compute_label_free_phys_funnel_per_sample),
    ]:
        pnames = set(inspect.signature(fn).parameters.keys())
        bad = pnames & forbidden
        assert not bad, f"{fn_name} has forbidden args: {bad}"

    mpnn, pmu = _load_mpnn(prep_dir / "proteinmpnn_v48_020", dev)
    val_items = _flat_items_from_cache(prep_dir / "cache_val.pt", prep_dir / "mpnn_force_cache/force_val.pt")
    fab_list, vhh_list = [], []
    seen_fab, seen_vhh = set(), set()
    for it in val_items:
        ab_c = {it["chain_ids"][i] for i in range(len(it["chain_ids"])) if int(it["chain_type"][i]) == 0}
        if len(ab_c) == 1 and it["complex_key"] not in seen_vhh and len(vhh_list) < 2:
            vhh_list.append(it); seen_vhh.add(it["complex_key"])
        elif len(ab_c) >= 2 and it["complex_key"] not in seen_fab and len(fab_list) < 2:
            fab_list.append(it); seen_fab.add(it["complex_key"])
        if len(fab_list) == 2 and len(vhh_list) == 2:
            break
    b_fab = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in _collate_refiner_batch(fab_list).items()}
    b_vhh = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in _collate_refiner_batch(vhh_list).items()}

    torch.manual_seed(20261206)
    model = SynergyEquiRefiner(**model_cfg).to(dev)
    ck = torch.load(warm_start_ckpt, map_location="cpu", weights_only=False)
    src = dict(ck.get("ema_state") or ck["model_state"])
    if "recyc_embed.weight" in src and src["recyc_embed.weight"].shape[0] > model.recyc_embed.weight.shape[0]:
        src["recyc_embed.weight"] = src["recyc_embed.weight"][: model.recyc_embed.weight.shape[0]]
    missing, unexpected = model.load_state_dict(src, strict=False)
    assert not unexpected, f"Unexpected keys from FR-E9 warm-start: {unexpected}"
    n_loaded = len(src)
    n_total = len(model.state_dict())
    n_params = sum(p.numel() for p in model.parameters())

    res: Dict[str, Any] = {
        "n_params": int(n_params),
        "warm_start_loaded": f"{n_loaded}/{n_total}",
        "missing_new_keys": len(missing),
        "batches": {},
    }

    state_before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.eval()
    for tag, b in [("VH+VL", b_fab), ("VHH", b_vhh)]:
        x_in = b["decoys"][:, 0]
        v_in = b["valid_mask"]
        pb_in = b["peptide_bond_mask"]
        fine_in = (build_gt_interface_mask(x_in, b["chain_type"], v_in, cutoff=10.0) | (b["cdr_mask"] & v_in)) & v_in
        force_fn = lambda xc, _b=b, _v=v_in: compute_batched_gt_free_forces(xc, _b["chain_type"], _b["aatype"], _b["chain_ids"], _v, mpnn, pmu)

        with torch.no_grad():
            y0, recs0 = model(x_in, b["aatype"], b["chain_type"], b["cdr_mask"], fine_in, v_in, pb_in, force_fn, b["force_feat"], chain_ids=b["chain_ids"])
            R, t = _rand_se3(x_in.shape[0], dev, seed=777 if tag == "VH+VL" else 888)
            x_rot = apply_se3(x_in, R, t)
            y_exp = apply_se3(y0, R, t)
            y_rc, _ = model(x_rot, b["aatype"], b["chain_type"], b["cdr_mask"], fine_in, v_in, pb_in, force_fn, b["force_feat"], chain_ids=b["chain_ids"])
            y_ro, _ = model(x_rot, b["aatype"], b["chain_type"], b["cdr_mask"], fine_in, v_in, pb_in, force_fn, None, chain_ids=b["chain_ids"])
            eq_c = float((y_rc[v_in] - y_exp[v_in]).abs().max().item())
            eq_o = float((y_ro[v_in] - y_exp[v_in]).abs().max().item())

            ff1 = lambda xc, _b=b, _v=v_in: compute_batched_gt_free_forces(xc, _b["chain_type"][:1], _b["aatype"][:1], _b["chain_ids"][:1], _v[:1], mpnn, pmu)
            y1a, _ = model(x_in[:1], b["aatype"][:1], b["chain_type"][:1], b["cdr_mask"][:1], fine_in[:1], v_in[:1], pb_in[:1], ff1, b["force_feat"][:1], chain_ids=b["chain_ids"][:1])
            y1b, _ = model(x_in[:1], b["aatype"][:1], b["chain_type"][:1], b["cdr_mask"][:1], fine_in[:1], v_in[:1], pb_in[:1], ff1, b["force_feat"][:1], chain_ids=b["chain_ids"][:1])
            par = float((y0[0, v_in[0]] - y1a[0, v_in[0]]).abs().max().item())
            det = float((y1a[0, v_in[0]] - y1b[0, v_in[0]]).abs().max().item())
            d_cn = abs(_cn_rmse_133(y0, pb_in, v_in) - _cn_rmse_133(x_in, pb_in, v_in))

            assert eq_c < 5e-3 and eq_o < 5e-3, f"SE(3) failed on {tag}: eq_c={eq_c}, eq_o={eq_o}"
            assert par < 1e-3 and det < 1e-4, f"Parity/det failed on {tag}: par={par}, det={det}"
            assert d_cn <= 0.002, f"|dCN| failed on {tag}: {d_cn}"

            res["batches"][tag] = {
                "eq_cached": eq_c, "eq_online": eq_o, "parity": par, "det": det, "abs_dcn": d_cn,
                "l_self_steps": recs0[-1].get("l_self_steps"),
                "phi_delta_norm": recs0[-1].get("phi_delta_norm"),
                "beta_bt": float(recs0[-1]["beta_bt"].mean().item()) if "beta_bt" in recs0[-1] else None,
            }

    # Verify zero persistent state mutation across eval() TTA
    for k, v0 in state_before.items():
        assert torch.equal(v0, model.state_dict()[k]), f"eval() TTA mutated state key {k}!"

    # Verify Stage-2 RL forward_rl_group compatibility (KL == 0.0, g=0 matches eval()!)
    rl_cfg = {**model_cfg, "use_policy_head": True}
    m_rl = SynergyEquiRefiner(**rl_cfg).to(dev).eval()
    m_rl.load_state_dict(model.state_dict(), strict=False)
    m_ref = SynergyEquiRefiner(**rl_cfg).to(dev).eval()
    m_ref.load_state_dict(m_rl.state_dict(), strict=True)
    x_in = b_fab["decoys"][:, 0]; v_in = b_fab["valid_mask"]; pb_in = b_fab["peptide_bond_mask"]
    fine_in = (build_gt_interface_mask(x_in, b_fab["chain_type"], v_in, cutoff=10.0) | (b_fab["cdr_mask"] & v_in)) & v_in
    ff_fab = lambda xc: compute_batched_gt_free_forces(xc, b_fab["chain_type"], b_fab["aatype"], b_fab["chain_ids"], v_in, mpnn, pmu)
    with torch.no_grad():
        y_ev, _ = m_rl(x_in, b_fab["aatype"], b_fab["chain_type"], b_fab["cdr_mask"], fine_in, v_in, pb_in, ff_fab, b_fab["force_feat"], chain_ids=b_fab["chain_ids"])
        rl_out = m_rl.forward_rl_group(x_in, b_fab["aatype"], b_fab["chain_type"], b_fab["cdr_mask"], fine_in, v_in, pb_in, ff_fab, b_fab["force_feat"], chain_ids=b_fab["chain_ids"], group_size=4, ref_model=m_ref)
        rl_g0_diff = float((rl_out["coords_bg"][:, 0][v_in] - y_ev[v_in]).abs().max().item())
        rl_kl0 = float(rl_out["kl_b"].mean().item())
        assert rl_g0_diff < 5e-4, f"RL g=0 vs eval() mismatch: {rl_g0_diff}"
        assert rl_kl0 < 1e-6, f"RL step-0 KL non-zero: {rl_kl0}"
    res["rl_compat"] = {"g0_vs_eval_diff": rl_g0_diff, "step0_kl": rl_kl0}
    del m_rl, m_ref

    # Verify 2-step gradient flow (so zero-init AdaLN/pair_tri heads receive non-zero grads on step 2!)
    if int(model_cfg.get("tta_steps", 2)) <= 0:
        for p_m in model.meta_fast_mod.parameters():
            p_m.requires_grad_(False)
    skip_unused_prefixes = ()
    if int(model_cfg.get("num_recycles", 2)) <= 1:
        skip_unused_prefixes = ("recyc_h_proj.", "meta_ls.")
    model.train()
    opt_t = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    for step_i in range(2):
        opt_t.zero_grad()
        y_tr, recs_tr = model(x_in, b_fab["aatype"], b_fab["chain_type"], b_fab["cdr_mask"], fine_in, v_in, pb_in, ff_fab, b_fab["force_feat"], chain_ids=b_fab["chain_ids"])
        loss_t = (y_tr[v_in] - b_fab["gt"][v_in]).square().mean() + 0.35 * compute_opendde_sc_loss(y_tr, b_fab["gt"], b_fab["chain_type"], b_fab["gt_mask"] & v_in, torch.ones(x_in.shape[0], device=dev))
        for rr in recs_tr:
            loss_t = loss_t + 0.1 * (rr["x_rigid"][v_in] - b_fab["gt"][v_in]).square().mean()
        loss_t.backward()
        if step_i == 0:
            unused = [pn for pn, p in model.named_parameters() if p.requires_grad and (not any(pn.startswith(sp) for sp in skip_unused_prefixes)) and p.grad is None]
            nonfinite = [pn for pn, p in model.named_parameters() if p.requires_grad and p.grad is not None and not torch.isfinite(p.grad).all()]
            assert not unused, f"Unused params (grad is None): {unused}"
            assert not nonfinite, f"Nonfinite grads: {nonfinite}"
            opt_t.step()
        else:
            zero_new = [
                pn for pn, p in model.named_parameters()
                if p.requires_grad
                and (not any(pn.startswith(sp) for sp in skip_unused_prefixes))
                and any(pn.startswith(pref) for pref in ("adaln_", "pair_tri.", "opendde_sc.", "meta_ls.", "meta_fast_mod."))
                and (p.grad is None or float(p.grad.abs().max().item()) == 0.0)
            ]
            assert not zero_new, f"Zero-grad new synergy params on step 2: {zero_new}"
            res["grad_check"] = {
                "unused": 0, "nonfinite": 0, "zero_new_step2": 0,
                "phi0_grad": float(model.meta_fast_mod.phi0.grad.abs().max().item()) if model.meta_fast_mod.phi0.grad is not None else 0.0,
                "alpha_grad": float(model.meta_fast_mod.log_inner_lr.grad.abs().max().item()) if model.meta_fast_mod.log_inner_lr.grad is not None else 0.0,
            }

    print(
        f"[GATE-F0 PASS] SynergyEquiRefiner ({n_params/1e3:.1f}K, ws={n_loaded}/{n_total}) | "
        f"VH+VL eq={max(res['batches']['VH+VL']['eq_cached'], res['batches']['VH+VL']['eq_online']):.2e} par={res['batches']['VH+VL']['parity']:.2e} |dCN|={res['batches']['VH+VL']['abs_dcn']:.5f} | "
        f"VHH eq={max(res['batches']['VHH']['eq_cached'], res['batches']['VHH']['eq_online']):.2e} par={res['batches']['VHH']['parity']:.2e} |dCN|={res['batches']['VHH']['abs_dcn']:.5f} | "
        f"RL g0_diff={rl_g0_diff:.2e} kl0={rl_kl0:.2e} | grads OK",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Stage-1 Synergy Supervised Loss (Precision-Balanced K2 + OpenDDE SC + Eq)
# ---------------------------------------------------------------------------

def compute_synergy_loss(
    model: nn.Module,
    batch: Dict[str, Any],
    mpnn: Any,
    pmu: Any,
    rng: random.Random,
    w_clash: float = 3.0,
    w_elastic: float = 0.5,
    w_sc: float = 0.35,
    w_dq: float = 0.55,
    w_funnel: float = 0.25,
    fnat_f1_blend: float = 0.85,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute precision-balanced DockQ_F1, 3-shell F1 funnel, FAPE, clash, elastic, and equilibrium loss."""
    dev = batch["gt"].device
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

    x1_full = torch.zeros_like(x1)
    for b in range(B):
        gm_b = gt_mask[b : b + 1]
        if int(gm_b.sum().item()) >= 3:
            Rb, tb = kabsch_transform(x1_tmpl[b : b + 1, :, 1, :], x1[b : b + 1, :, 1, :], mask=gm_b)
            xf = apply_se3(x1_tmpl[b : b + 1], Rb, tb)[0]
            x1_full[b] = torch.where(gm_b[0, :, None, None], x1[b], xf)
        else:
            x1_full[b] = x1[b]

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
            continue
        elif u < 0.58:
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
        elif u < 0.68 and bool(has_ag_dock0[b].item()) and bool(has_gt_frame[b].item()):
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
        elif u < 0.80:
            x_lc, rm_b = perturb_single_loop_clash(
                x1_full[b], ct[b], cdr[b], valid[b], pb[b], batch["chain_ids"][b], rng, return_mask=True
            )
            x0_in[b] = x_lc
            relax_masks[b] = rm_b
            was_aug[b] = True
            rig_active[b] = False
            is_loopfix[b] = True
        else:
            # Slightly richer Equilibrium branch (20%) to keep S2 Eq & S4 AF3 strictly non-degrading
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
        w_eq = torch.where(is_exact_eq_t, x0_in.new_tensor(1.2), torch.where(is_eq_t, x0_in.new_tensor(0.6), x0_in.new_tensor(0.0)))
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
        c5_in = (init_ff[..., 42].float() * valid.float()).sum(dim=1) * 0.5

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

    rig_sup_m = ((ep_mask | vl_fw_mask) & gt_mask & has_gt_frame[:, None])
    rig_w = (rig_sup_m.float() * sw[:, None])[:, :, None, None]
    rig_den = (rig_w.sum() * 12.0).clamp_min(1.0)
    sw_rig_act = sw * rig_active_t.float()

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
    l_eq = x0_in.new_zeros(()); l_dq = x0_in.new_zeros(()); l_funnel = x0_in.new_zeros(())
    l_sc = x0_in.new_zeros(())
    dq_stats_last: Dict[str, float] = {}

    for rw, rec in zip(rec_weights, recs):
        x_rig_k = rec["x_rigid"].float()
        pred_k = rec["coords"].float()
        g_rig = rec["g_eq_rig"].float().squeeze(-1)
        g_flex = rec["g_eq_flex"].float().squeeze(-1)

        # Stage-1: Moderated unthrottled docking + Precision-Balanced Lorentzian-DockQ_F1 + strong steric wall
        l_rig_coord = (F.smooth_l1_loss(x_rig_k, x_rig_tgt, beta=0.5, reduction="none") * rig_w).sum() / rig_den
        l_rig_con = compute_recall_balanced_fnat_loss(x_rig_k, x1, ct, gt_mask, sw_rig_act)
        l_rig_cl = compute_excess_inter_and_intra_clash_loss(
            x_rig_k, x1_full, ct, cdr, meta0["d_locus"], valid, gt_mask, aa, sw, inter_only=True
        )
        rig_pose_sq = (
            rec["delta_t"].square().mean(dim=-1) + 4.0 * rec["omega"].square().mean(dim=-1)
            + rec["delta_t_vl"].square().mean(dim=-1) + 4.0 * rec["omega_vl"].square().mean(dim=-1)
        )
        clean_eq_rig = (is_eq_t & (ir_in < 0.30) & (c5_in < 0.10)).float()
        rig_need = (rig_active_t & (ir_in > 0.65)).float()
        l_rig_zero = (
            clean_eq_rig * (1.2 * rig_pose_sq + 0.30 * (g_rig - 0.05).square())
            + is_loopfix_t.float() * 0.50 * rig_pose_sq
            + rig_need * 0.20 * F.relu(0.80 - g_rig).square()
        ).mean()
        l_rig_dq, _ = compute_precision_balanced_lorentzian_dockq_loss(x_rig_k, x0_in, x1, ct, gt_mask, gt_iface, sw_rig_act, fnat_f1_blend=fnat_f1_blend)
        l_s1 = l_s1 + rw * (0.9 * l_rig_coord + 0.6 * l_rig_con + (1.0 if w_dq > 0.0 else 0.0) * l_rig_dq + 1.5 * l_rig_cl + 1.2 * l_rig_zero)

        # Stage-2: Precision-Balanced Lorentzian-DockQ_F1 + Precision Contact Funnel + OpenDDE SC
        l_dq_k, dq_stats_last = compute_precision_balanced_lorentzian_dockq_loss(pred_k, x0_in, x1, ct, gt_mask, gt_iface, sw, fnat_f1_blend=fnat_f1_blend)
        l_fun_k = compute_precision_contact_funnel_loss(pred_k, x1, ct, aa, gt_mask, sw, fnat_f1_blend=fnat_f1_blend)
        l_fn_bal = compute_recall_balanced_fnat_loss(pred_k, x1, ct, gt_mask, sw)
        l_dq = l_dq + rw * l_dq_k
        l_funnel = l_funnel + rw * l_fun_k
        l_con = l_con + rw * l_fn_bal
        if w_sc > 0.0:
            l_sc = l_sc + rw * compute_opendde_sc_loss(pred_k, x1, ct, gt_mask, sw)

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
        eq_term = w_eq * (2.5 * df_sq + 9.0 * id_gm + 0.30 * (g_flex - 0.05).square())
        flex_need = ((~is_eq_t) & ((ir_in > 0.6) | is_loopfix_t)).float()
        eq_term = eq_term + flex_need * 0.15 * F.relu(0.75 - g_flex).square()
        if unpert_m.any():
            unp_l = (F.huber_loss(pred_k, x1, delta=0.04, reduction="none").mean(dim=(-2, -1)) * unpert_m.float()).sum(dim=1) / unpert_m.float().sum(dim=1).clamp_min(1.0)
            eq_term = eq_term + is_loopfix_t.float() * 4.0 * unp_l
        l_eq = l_eq + rw * eq_term.mean()

    total = (
        0.45 * l_s1
        + float(w_dq) * l_dq
        + float(w_funnel) * l_funnel
        + 0.45 * l_con
        + 0.45 * l_fape
        + 0.55 * l_v
        + 0.20 * l_loc
        + float(w_elastic) * l_el
        + 0.15 * l_dist
        + float(w_clash) * l_cl
        + 20.0 * l_cov
        + 1.40 * l_eq
        + float(w_sc) * l_sc
    )

    last_r = recs[-1]
    metrics: Dict[str, float] = {
        "loss_total": float(total.detach().item()),
        "loss_s1": float(l_s1.detach().item()),
        "loss_dq": float(l_dq.detach().item()),
        "loss_funnel": float(l_funnel.detach().item()),
        "loss_con": float(l_con.detach().item()),
        "loss_fape": float(l_fape.detach().item()),
        "loss_cl": float(l_cl.detach().item()),
        "loss_cov": float(l_cov.detach().item()),
        "loss_eq": float(l_eq.detach().item()),
        "loss_sc": float(l_sc.detach().item()),
        "g_rig": float(last_r["g_eq_rig"].detach().mean().item()),
        "g_flex": float(last_r["g_eq_flex"].detach().mean().item()),
        **dq_stats_last,
    }
    if "beta_bt" in last_r:
        metrics["beta_bt"] = float(last_r["beta_bt"].detach().mean().item())
    if "l_self_before" in last_r:
        metrics["l_self_before"] = float(last_r["l_self_before"])
        metrics["l_self_after"] = float(last_r["l_self_after"])
    return total, metrics


def main() -> None:
    """CLI entry point for training SynergyEquiRefiner (FR-F_B) and its leave-one-out ablations."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", default="M6_synergy_s1")
    ap.add_argument("--run-dir", default=str(CODE_ROOT / "runs/nextgen_mini_20261206/exp_m6_synergy_s1"))
    ap.add_argument("--warm-start", default=str(CODE_ROOT / "runs/allosteric_equi_20261206/fr_e9_senm_v2_clean/checkpoints/champion_locked_val68.pt"))
    ap.add_argument("--prep-dir", default=str(CODE_ROOT / "runs/arm_c_jit_fape_official_20261203/data_prep"))
    ap.add_argument("--mini-manifest", default=str(CODE_ROOT / "runs/nextgen_mini_20261206/mini_split_manifest.json"))
    ap.add_argument("--full-train", action="store_true", help="Train on full Train(833) instead of mini_train_160")
    ap.add_argument("--total-updates", type=int, default=300)
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr-base", type=float, default=8e-5)
    ap.add_argument("--lr-new", type=float, default=2.4e-4)
    ap.add_argument("--lr-meta", type=float, default=4.0e-4)
    ap.add_argument("--w-clash", type=float, default=2.5)
    ap.add_argument("--w-sc", type=float, default=0.35)
    ap.add_argument("--w-dq", type=float, default=0.50)
    ap.add_argument("--w-funnel", type=float, default=0.25)
    ap.add_argument("--ag-max-trans", type=float, default=1.15)
    ap.add_argument("--ag-max-rot-deg", type=float, default=4.5)
    ap.add_argument("--tta-steps", type=int, default=2)
    ap.add_argument("--num-recycles", type=int, default=2)
    ap.add_argument("--fnat-f1-blend", type=float, default=0.85)
    ap.add_argument("--no-k1", action="store_true", help="Ablate K1 (AdaLN-Zero + SparseInterfacePairTriangle)")
    ap.add_argument("--no-b1", action="store_true", help="Ablate B1 (OpenDDE-v2 SC module + SC loss + TTA SC)")
    ap.add_argument("--no-m2", action="store_true", help="Ablate M2 (Meta-LineSearch)")
    ap.add_argument("--no-decouple-stage1", action="store_true", help="Ablate Stage-1 stop-gradient decoupling")
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--clean-b-fixes", action="store_true", help="Enable all Class-B clean engineering fixes (ipa_rel_agg, recompute_ff_after_bt, sym_tri_force, smooth_z0_cap, strict_zero_init_b1_m2)")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    if args.no_b1:
        args.w_sc = 0.0

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    prep_dir = Path(args.prep_dir)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    model_cfg: Dict[str, Any] = {
        "arch_mode": "senm_hinge",
        "hidden_size": 128,
        "depth": 3,
        "num_heads": 4,
        "edge_dim": 48,
        "mlp_ratio": 2.0,
        "num_recycles": int(args.num_recycles),
        "ag_max_trans": float(args.ag_max_trans),
        "ag_max_rot_deg": float(args.ag_max_rot_deg),
        "decouple_stage1": not bool(args.no_decouple_stage1),
        "use_eq_gate": True,
        "use_opendde_sc": not bool(args.no_b1),
        "use_meta_linesearch": (not bool(args.no_m2)) and (int(args.num_recycles) > 1),
        "use_policy_head": False,
        "use_adaln_zero": not bool(args.no_k1),
        "adaln_cond_dim": 64,
        "use_pair_tri": not bool(args.no_k1),
        "tri_top_k": 32,
        "tri_pair_dim": 32,
        "tri_num_heads": 4,
        "tta_steps": int(args.tta_steps),
        "tta_all_recycles": True,
        "tta_use_opendde_sc": not bool(args.no_b1),
        "clean_b_fixes": bool(args.clean_b_fixes),
    }

    # Always run Gate-F0 verification before training!
    v_res = run_gate_f0_verify(model_cfg, args.warm_start, prep_dir, dev)
    atomic_json(run_dir / "self_verify_pre.json", v_res)
    if args.verify_only:
        print(f"Verify-only finished cleanly -> {run_dir / 'self_verify_pre.json'}", flush=True)
        return

    # Deterministic seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    rng = random.Random(args.seed)

    # Load Train & Val splits strictly without Test contact
    mpnn, pmu = _load_mpnn(prep_dir / "proteinmpnn_v48_020", dev)
    all_tr_items = _flat_items_from_cache(prep_dir / "cache_train.pt", prep_dir / "mpnn_force_cache/force_train.pt")
    all_val_items = _flat_items_from_cache(prep_dir / "cache_val.pt", prep_dir / "mpnn_force_cache/force_val.pt")
    val_by_ck: Dict[str, List[Dict[str, Any]]] = {}
    for it in all_val_items:
        val_by_ck.setdefault(it["complex_key"], []).append(it)
    val_items = []
    for ck_k in sorted(val_by_ck.keys()):
        val_items.extend(sorted(val_by_ck[ck_k], key=lambda x: x["id"])[:5])
    leak = json.loads((prep_dir / "leakage_audit.json").read_text())
    nov_keys = {x["complex_key"] for x in (leak.get("validation_per_complex") or leak.get("val_per_complex") or []) if not x.get("is_ag_dup_90", False)}

    if args.full_train:
        train_split_name = "train_833"
        tr_items = all_tr_items
    else:
        train_split_name = "mini_train_160"
        mm = json.loads(Path(args.mini_manifest).read_text())
        keep_keys = set(mm["mini_train_160"])
        max_f = int(mm.get("frames_per_train_complex", 5))
        by_ck: Dict[str, List[Dict[str, Any]]] = {}
        for it in all_tr_items:
            if it["complex_key"] in keep_keys:
                by_ck.setdefault(it["complex_key"], []).append(it)
        tr_items = []
        for ck_k in sorted(by_ck.keys()):
            flist = sorted(by_ck[ck_k], key=lambda x: x["id"])
            tr_items.extend(flist[:max_f])
    print(f"[{args.exp_name}] Split={train_split_name}: {len(tr_items)} train items, {len(val_items)} val items", flush=True)

    _build_complete_templates_per_complex(tr_items)

    # Instantiate & warm-start SynergyEquiRefiner from FR-E9
    model = SynergyEquiRefiner(**model_cfg).to(dev)
    ck_ws = torch.load(args.warm_start, map_location="cpu", weights_only=False)
    ws_state = dict(ck_ws.get("ema_state") or ck_ws["model_state"])
    if "recyc_embed.weight" in ws_state and ws_state["recyc_embed.weight"].shape[0] > model.recyc_embed.weight.shape[0]:
        ws_state["recyc_embed.weight"] = ws_state["recyc_embed.weight"][: model.recyc_embed.weight.shape[0]]
    missing, unexpected = model.load_state_dict(ws_state, strict=False)
    assert not unexpected, f"Unexpected keys during warm-start: {unexpected}"
    print(f"[{args.exp_name}] Warm-started from {args.warm_start} (loaded={len(ws_state)}, new={len(missing)})", flush=True)
    if int(model_cfg.get("tta_steps", 2)) <= 0:
        for p_m in model.meta_fast_mod.parameters():
            p_m.requires_grad_(False)

    # Differential LR parameter groups
    base_params, new_params, meta_params = [], [], []
    for pn, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if pn.startswith("meta_fast_mod."):
            meta_params.append(p)
        elif any(pn.startswith(pref) for pref in ("adaln_", "pair_tri.", "opendde_sc.", "meta_ls.")):
            new_params.append(p)
        else:
            base_params.append(p)

    param_groups = []
    if base_params:
        param_groups.append({"params": base_params, "lr": args.lr_base, "base_lr": args.lr_base, "weight_decay": 1e-4})
    if new_params:
        param_groups.append({"params": new_params, "lr": args.lr_new, "base_lr": args.lr_new, "weight_decay": 1e-4})
    if meta_params:
        param_groups.append({"params": meta_params, "lr": args.lr_meta, "base_lr": args.lr_meta, "weight_decay": 0.0})
    opt = torch.optim.AdamW(param_groups)
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    train_curve: List[Dict[str, Any]] = []
    val_history: List[Dict[str, Any]] = []
    best_key = None
    best_summary: Optional[Dict[str, Any]] = None
    t0 = time.time()

    n_tr = len(tr_items)
    order = list(range(n_tr))
    rng.shuffle(order)
    ptr = 0

    def _next_batch() -> Dict[str, Any]:
        nonlocal ptr, order
        idxs = []
        while len(idxs) < args.batch_size:
            if ptr >= n_tr:
                rng.shuffle(order)
                ptr = 0
            idxs.append(order[ptr])
            ptr += 1
        b_cpu = _collate_with_x1_full([tr_items[i] for i in idxs])
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b_cpu.items()}

    for upd in range(1, args.total_updates + 1):
        # Cosine LR schedule with 20-step warmup on base/new
        prog = float(upd) / float(max(1, args.total_updates))
        lr_mult = min(1.0, float(upd) / 20.0) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * lr_mult

        model.train()
        opt.zero_grad()
        acc_m: Dict[str, float] = {}
        for _ in range(args.grad_accum):
            bdev = _next_batch()
            loss, m_step = compute_synergy_loss(
                model, bdev, mpnn, pmu, rng,
                w_clash=args.w_clash, w_sc=args.w_sc, w_dq=args.w_dq, w_funnel=args.w_funnel,
                fnat_f1_blend=args.fnat_f1_blend,
            )
            (loss / float(args.grad_accum)).backward()
            for km, vm in m_step.items():
                acc_m[km] = acc_m.get(km, 0.0) + vm / float(args.grad_accum)

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()
        acc_m["grad_norm"] = gnorm

        with torch.no_grad():
            for kp, vp in model.state_dict().items():
                if vp.is_floating_point():
                    ema_state[kp].mul_(0.985).add_(vp.detach(), alpha=0.015)
                else:
                    ema_state[kp].copy_(vp)

        if upd == 1 or upd % 20 == 0 or upd == args.total_updates:
            print(
                f"[{args.exp_name} u={upd:04d}] tot={acc_m['loss_total']:.4f} "
                f"(s1={acc_m['loss_s1']:.3f} dq={acc_m['loss_dq']:.3f} fun={acc_m['loss_funnel']:.3f} "
                f"f1={acc_m.get('fnat_f1_soft',0):.3f} pr={acc_m.get('prec_soft',0):.3f} cl={acc_m['loss_cl']:.3f} "
                f"eq={acc_m['loss_eq']:.4f} sc={acc_m['loss_sc']:.3f} gR={acc_m['g_rig']:.2f} bt={acc_m.get('beta_bt',1):.3f} "
                f"Lself={acc_m.get('l_self_before',0):.3f}->{acc_m.get('l_self_after',0):.3f}) gn={gnorm:.2f} t={time.time()-t0:.1f}s",
                flush=True,
            )
            train_curve.append({"update": upd, "elapsed_sec": round(time.time() - t0, 1), **acc_m})

        if upd % args.val_every == 0 or upd == args.total_updates:
            bak = copy.deepcopy(model.state_dict())
            model.load_state_dict(ema_state, strict=True)
            model.eval()
            vres = evaluate_val_fast(model, val_items, mpnn, pmu, nov_keys, dev, rank=0, world_size=1)
            model.load_state_dict(bak, strict=True)

            cm = vres["all_68"]["complex_macro"]; g68 = vres["all_68"]["gates"]
            oa, ia = cm["out"], cm["input"]
            cmn = vres["novel_ag_18"]["complex_macro"]; gn18 = vres["novel_ag_18"]["gates"]
            on, inn = cmn["out"], cmn["input"]
            d_dq = oa["dockq"] - ia["dockq"]
            d_f1 = oa["dockq_f1"] - ia["dockq_f1"]
            d_pr = oa["fnat_precision"] - ia["fnat_precision"]
            d_cn = oa.get("cn_rmse_gt", 0.0) - ia.get("cn_rmse_gt", 0.0)
            n_dq = on["dockq"] - inn["dockq"]
            print(
                f"  [VAL u={upd:04d}] All68: Dq={oa['dockq']:.4f}({d_dq:+.4f}) DqF1={oa['dockq_f1']:.4f}({d_f1:+.4f}) "
                f"dPrec={d_pr:+.4f} iR={oa['irmsd']:.3f}({oa['irmsd']-ia['irmsd']:+.3f}) LR={oa['lrmsd']:.3f}({oa['lrmsd']-ia['lrmsd']:+.3f}) "
                f"BB30={oa['bb_clash_30']:.3f} dCN={d_cn:+.4f} g={g68['n_gates']}/4 | "
                f"Nov18: Dq={on['dockq']:.4f}({n_dq:+.4f}) g={gn18['n_gates']}/4",
                flush=True,
            )
            row = {"update": upd, "elapsed_sec": round(time.time() - t0, 1), "train": acc_m, "all_68": vres["all_68"], "novel_ag_18": vres["novel_ag_18"]}
            val_history.append(row)

            ckpt_payload = {
                "model_module": "dhn_jit.models.synergy_equi_refiner",
                "model_class": "SynergyEquiRefiner",
                "model_cfg": model_cfg,
                "ema_state": {k: v.detach().cpu() for k, v in ema_state.items()},
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "exp_name": args.exp_name,
                "arm_name": args.exp_name,
                "arch_mode": "senm_hinge",
                "train_split": train_split_name,
                "updates": upd,
                "update": upd,
                "seed": args.seed,
                "val_summary": row,
            }
            torch.save(ckpt_payload, run_dir / f"checkpoints/u{upd:04d}.pt")
            torch.save(ckpt_payload, run_dir / "checkpoints/last.pt")

            # Strict Val(68) Anti-Goodhart selection: 4/4 gates + non-negative precision + covalent integrity first!
            sel = (
                int(g68["gate_pass"] and gn18["gate_pass"] and (d_pr >= -0.002) and abs(d_cn) <= 0.002),
                int(g68["gate_pass"] and (d_pr >= -0.002) and abs(d_cn) <= 0.002),
                int(g68["n_gates"]),
                round(float(d_dq) + 0.6 * float(n_dq) + 0.5 * float(d_f1) - 0.1 * max(0.0, d_cn), 6),
                -round(float(oa["irmsd"]), 6),
            )
            if best_key is None or sel > best_key:
                best_key = sel
                best_summary = row
                torch.save(ckpt_payload, run_dir / "checkpoints/best.pt")

    metrics_out = {
        "exp_name": args.exp_name,
        "train_split": train_split_name,
        "total_updates": args.total_updates,
        "seed": args.seed,
        "wall_sec": round(time.time() - t0, 1),
        "model_cfg": model_cfg,
        "best_update": best_summary["update"] if best_summary else args.total_updates,
        "best_val": best_summary,
        "curve": train_curve,
        "val_history": val_history,
    }
    atomic_json(run_dir / "train_metrics.json", metrics_out)
    print(f"[{args.exp_name}] FINISHED in {time.time()-t0:.1f}s! Best u={metrics_out['best_update']} -> {run_dir / 'checkpoints/best.pt'}", flush=True)


if __name__ == "__main__":
    main()
