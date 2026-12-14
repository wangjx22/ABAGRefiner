"""Unified, bug-fixed backbone + anti-Goodhart physical evaluation metrics for ABAG refinement.

Fixes the legacy `tv_eval_shared.py::dockq_bb` LRMSD bug where receptor self-RMSD
was computed instead of ligand RMSD after receptor Kabsch alignment, while also
recording `dockq_legacy` and full anti-Goodhart interface packing/clash metrics:
  - 5-atom inter-chain clashes (`bb_clash_30`, `bb_clash_25`, `ca_clash_36`, `ca_clash_38`, `cb_clash_36`)
  - Balanced contact precision / F1 (`cb_precision`, `cb_recall`, `cb_f1`, `fnat_precision`, `fnat_f1`, `dockq_f1`)
  - Interface center-of-mass distance (`d_com_iface`, `gt_d_com_iface`, `d_com_shift`, and `r_dcom`).
"""
from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from dhn_jit.geometry.se3 import (
    apply_se3,
    build_gt_interface_mask,
    build_virtual_cb,
    compute_irmsd,
    kabsch_transform,
)

K_IFACE = 10.0
CONTACT = 5.0

PHYSICAL_AVG_KEYS = (
    "dockq",
    "dockq_legacy",
    "dockq_f1",
    "irmsd",
    "lrmsd",
    "fnat",
    "fnat_precision",
    "fnat_f1",
    "cb_precision",
    "cb_recall",
    "cb_f1",
    "bb_clash_30",
    "bb_clash_25",
    "ca_clash_36",
    "ca_clash_38",
    "cb_clash_36",
    "d_com_iface",
)


def kabsch_align_pair(P_ref_mob: torch.Tensor, Q_ref_tgt: torch.Tensor, apply_to: torch.Tensor) -> torch.Tensor:
    """Fit rigid transform aligning P_ref_mob -> Q_ref_tgt and apply it to `apply_to`."""
    R, t = kabsch_transform(P_ref_mob.unsqueeze(0), Q_ref_tgt.unsqueeze(0))
    return apply_se3(apply_to.unsqueeze(0), R, t).squeeze(0)


def compute_true_dockq_bb(
    y: torch.Tensor,
    g: torch.Tensor,
    chain_type: torch.Tensor,
    valid: torch.Tensor,
) -> Dict[str, Any]:
    """Compute true CAPRI backbone DockQ inputs: Fnat recall/precision/F1 + true CAPRI LRMSD."""
    rec = (chain_type == 0) & valid
    lig = (chain_type == 1) & valid
    ag = g[rec].reshape(-1, 3)   # GT receptor atoms
    bg = g[lig].reshape(-1, 3)   # GT ligand atoms
    ay = y[rec].reshape(-1, 3)   # Model receptor atoms
    by = y[lig].reshape(-1, 3)   # Model ligand atoms

    dn = torch.cdist(ag, bg)
    dm = torch.cdist(ay, by)
    native = dn < CONTACT
    model = dm < CONTACT
    n_tp = int((native & model).sum().item())
    n_nat = int(native.sum().item())
    n_mod = int(model.sum().item())
    fnat = float(n_tp) / max(n_nat, 1)
    fnat_prec = float(n_tp) / max(n_mod, 1)
    fnat_f1 = (2.0 * float(n_tp)) / max(n_nat + n_mod, 1)

    # True CAPRI LRMSD: align receptor ay -> ag, apply transform to ligand by, measure vs bg
    R_rec, t_rec = kabsch_transform(ay.unsqueeze(0), ag.unsqueeze(0))
    by_aligned = apply_se3(by.unsqueeze(0), R_rec, t_rec).squeeze(0)
    lrmsd_true = float(torch.sqrt(((by_aligned - bg) ** 2).sum(dim=-1).mean()).item())

    # Legacy receptor self-RMSD (kept only for historical comparison)
    ay_aligned = apply_se3(ay.unsqueeze(0), R_rec, t_rec).squeeze(0)
    lrmsd_legacy = float(torch.sqrt(((ay_aligned - ag) ** 2).sum(dim=-1).mean()).item())

    return {
        "fnat": fnat,
        "fnat_precision": fnat_prec,
        "fnat_f1": fnat_f1,
        "lrmsd": lrmsd_true,
        "lrmsd_legacy_rec": lrmsd_legacy,
        "n_native_contacts": n_nat,
        "n_model_contacts": n_mod,
    }


def _iface_com_dist(
    coords: torch.Tensor,
    iface: torch.Tensor,
    valid: torch.Tensor,
    chain_type: torch.Tensor,
) -> float:
    ab = (chain_type == 0) & iface & valid
    ag = (chain_type == 1) & iface & valid
    if not ab.any():
        ab = (chain_type == 0) & valid
    if not ag.any():
        ag = (chain_type == 1) & valid
    if (not ab.any()) or (not ag.any()):
        return 0.0
    c_ab = coords[ab, 1, :].mean(dim=0)
    c_ag = coords[ag, 1, :].mean(dim=0)
    return float((c_ab - c_ag).norm().item())


def compute_physical_interface_stats(
    y: torch.Tensor,
    g: torch.Tensor,
    valid: torch.Tensor,
    iface: torch.Tensor,
    chain_type: torch.Tensor,
    aatype: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Compute unbiased inter-chain steric clashes, virtual-CB@8A Precision/F1, and interface COM gap."""
    ab_mask = (chain_type == 0) & valid
    ag_mask = (chain_type == 1) & valid
    d_com_y = _iface_com_dist(y, iface, valid, chain_type)
    d_com_g = _iface_com_dist(g, iface, valid, chain_type)

    if (not ab_mask.any()) or (not ag_mask.any()):
        return {
            "cb_precision": 0.0,
            "cb_recall": 0.0,
            "cb_f1": 0.0,
            "bb_clash_30": 0.0,
            "bb_clash_25": 0.0,
            "ca_clash_36": 0.0,
            "ca_clash_38": 0.0,
            "cb_clash_36": 0.0,
            "d_com_iface": d_com_y,
            "gt_d_com_iface": d_com_g,
        }

    # Virtual-CB @ 8.0 A Precision / Recall / F1
    cb_y = build_virtual_cb(y)
    cb_g = build_virtual_cb(g)
    d_cby = torch.cdist(cb_y[ab_mask], cb_y[ag_mask])
    d_cbg = torch.cdist(cb_g[ab_mask], cb_g[ag_mask])
    nat_cb = d_cbg < 8.0
    pred_cb = d_cby < 8.0
    tp_cb = int((nat_cb & pred_cb).sum().item())
    n_nat_cb = int(nat_cb.sum().item())
    n_pred_cb = int(pred_cb.sum().item())
    cb_prec = float(tp_cb) / max(n_pred_cb, 1)
    cb_rec = float(tp_cb) / max(n_nat_cb, 1)
    cb_f1 = (2.0 * float(tp_cb)) / max(n_nat_cb + n_pred_cb, 1)

    # Inter-chain backbone & virtual-CB steric clashes (counting each Ab-Ag residue pair once)
    y_ab = y[ab_mask]  # [Na, 4, 3]
    y_ag = y[ag_mask]  # [Nb, 4, 3]
    na, nb = y_ab.shape[0], y_ag.shape[0]
    d_bb = torch.cdist(y_ab.reshape(-1, 3), y_ag.reshape(-1, 3)).reshape(na, 4, nb, 4).permute(0, 2, 1, 3)

    # Exempt realistic H-bond distance for N-O / O-N (<2.65 vs <3.05 for other BB-BB)
    no_mask = torch.zeros((4, 4), dtype=torch.bool, device=y.device)
    no_mask[0, 3] = True
    no_mask[3, 0] = True
    bb_thresh = torch.where(no_mask, y.new_tensor(2.65), y.new_tensor(3.05)).view(1, 1, 4, 4)
    bb_clash_30 = float((d_bb < bb_thresh).sum().item())
    bb_clash_25 = float((d_bb < 2.50).sum().item())

    d_ca = d_bb[:, :, 1, 1]
    ca_clash_36 = float((d_ca < 3.60).sum().item())
    ca_clash_38 = float((d_ca < 3.80).sum().item())

    # Virtual-CB steric clashes (GLY index == 5 in AA3_TO_IDX; 20/21 = UNK/PAD)
    if aatype is not None:
        has_cb = valid & (aatype != 5) & (aatype < 20)
    else:
        has_cb = valid
    has_cb_ab = has_cb[ab_mask]
    has_cb_ag = has_cb[ag_mask]

    cb_ab = cb_y[ab_mask]
    cb_ag = cb_y[ag_mask]
    d_cb_bb = torch.cdist(cb_ab, y_ag.reshape(-1, 3)).reshape(na, nb, 4)
    d_bb_cb = torch.cdist(y_ab.reshape(-1, 3), cb_ag).reshape(na, 4, nb).permute(0, 2, 1)
    c_cb_cb = ((d_cby < 3.80) & (has_cb_ab[:, None] & has_cb_ag[None, :])).sum().item()
    c_cb_bb = ((d_cb_bb < 3.50) & has_cb_ab[:, None, None]).sum().item()
    c_bb_cb = ((d_bb_cb < 3.50) & has_cb_ag[None, :, None]).sum().item()
    cb_clash_36 = float(c_cb_cb + c_cb_bb + c_bb_cb)

    return {
        "cb_precision": cb_prec,
        "cb_recall": cb_rec,
        "cb_f1": cb_f1,
        "bb_clash_30": bb_clash_30,
        "bb_clash_25": bb_clash_25,
        "ca_clash_36": ca_clash_36,
        "ca_clash_38": ca_clash_38,
        "cb_clash_36": cb_clash_36,
        "d_com_iface": d_com_y,
        "gt_d_com_iface": d_com_g,
    }


def compute_cn_bond_stats(
    y: torch.Tensor,
    g: torch.Tensor,
    valid: torch.Tensor,
    pb: torch.Tensor,
    chain_ids: Sequence[str],
) -> Dict[str, Any]:
    """Compute pooled intra-chain peptide C_i - N_{i+1} bond length errors."""
    n_res = y.shape[0]
    if n_res <= 1:
        return {"n": 0, "sse_gt": 0.0, "sse_133": 0.0, "rmse_gt": 0.0, "rmse133": 0.0}
    same_chain = torch.tensor(
        [chain_ids[i] == chain_ids[i + 1] for i in range(n_res - 1)],
        dtype=torch.bool,
        device=y.device,
    )
    bo = (y[:-1, 2] - y[1:, 0]).norm(dim=-1)
    bg = (g[:-1, 2] - g[1:, 0]).norm(dim=-1)
    s = pb & valid[:-1] & valid[1:] & same_chain & torch.isfinite(bo) & torch.isfinite(bg)
    cnt = int(s.sum().item())
    if cnt == 0:
        return {"n": 0, "sse_gt": 0.0, "sse_133": 0.0, "rmse_gt": 0.0, "rmse133": 0.0}
    dd_gt = bo[s] - bg[s]
    dd_133 = bo[s] - 1.33
    sse_gt = float((dd_gt ** 2).sum().item())
    sse_133 = float((dd_133 ** 2).sum().item())
    return {
        "n": cnt,
        "sse_gt": sse_gt,
        "sse_133": sse_133,
        "rmse_gt": math.sqrt(sse_gt / cnt),
        "rmse133": math.sqrt(sse_133 / cnt),
    }


def repair_cn_bonds(
    y: torch.Tensor,
    act: torch.Tensor,
    pb: torch.Tensor,
    valid: torch.Tensor,
    d0: float = 1.33,
) -> torch.Tensor:
    """One-sided peptide C_i - N_{i+1} bond-length projection repair (matching tv_eval_shared.repair)."""
    y = y.clone()
    base = pb & valid[:-1] & valid[1:]
    idx = torch.where(base)[0]
    if idx.numel() == 0:
        return y
    c = y[idx, 2].clone()
    n = y[idx + 1, 0].clone()
    d = n - c
    r = d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    corr = (d0 - r) * (d / r)
    aL, aR = act[idx], act[idx + 1]
    two = aL & aR
    step_n = torch.where(aR[:, None], torch.where(two[:, None], corr / 2, corr), torch.zeros_like(corr))
    step_c = torch.where(aL[:, None], torch.where(two[:, None], -corr / 2, -corr), torch.zeros_like(corr))
    moved = torch.zeros_like(y)
    moved[idx, 2] = step_c
    moved[idx + 1, 0] = step_n
    return y + moved


def compute_single_metrics(
    y: torch.Tensor,
    g: torch.Tensor,
    valid: torch.Tensor,
    iface: torch.Tensor,
    pb: torch.Tensor,
    chain_type: torch.Tensor,
    chain_ids: Sequence[str],
    aatype: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Compute unified backbone-atom DockQ, DockQ_F1, precision/recall, RMSD, clash, and C-N metrics."""
    irmsd = float(compute_irmsd(y.unsqueeze(0), g.unsqueeze(0), iface.unsqueeze(0))[0].item())
    dq = compute_true_dockq_bb(y, g, chain_type, valid)
    t_ir = 1.0 / (1.0 + (irmsd / 1.5) ** 2)
    t_lr = 1.0 / (1.0 + (dq["lrmsd"] / 8.5) ** 2)
    t_lr_leg = 1.0 / (1.0 + (dq["lrmsd_legacy_rec"] / 8.5) ** 2)
    dockq_true = (dq["fnat"] + t_ir + t_lr) / 3.0
    dockq_leg = (dq["fnat"] + t_ir + t_lr_leg) / 3.0
    dockq_f1 = (dq["fnat_f1"] + t_ir + t_lr) / 3.0
    bonds = compute_cn_bond_stats(y, g, valid, pb, chain_ids)
    phys = compute_physical_interface_stats(y, g, valid, iface, chain_type, aatype=aatype)
    return {
        "dockq": dockq_true,
        "dockq_legacy": dockq_leg,
        "dockq_f1": dockq_f1,
        "irmsd": irmsd,
        "lrmsd": dq["lrmsd"],
        "lrmsd_legacy_rec": dq["lrmsd_legacy_rec"],
        "fnat": dq["fnat"],
        "fnat_precision": dq["fnat_precision"],
        "fnat_f1": dq["fnat_f1"],
        "cb_precision": phys["cb_precision"],
        "cb_recall": phys["cb_recall"],
        "cb_f1": phys["cb_f1"],
        "bb_clash_30": phys["bb_clash_30"],
        "bb_clash_25": phys["bb_clash_25"],
        "ca_clash_36": phys["ca_clash_36"],
        "ca_clash_38": phys["ca_clash_38"],
        "cb_clash_36": phys["cb_clash_36"],
        "d_com_iface": phys["d_com_iface"],
        "gt_d_com_iface": phys["gt_d_com_iface"],
        "cn_n": bonds["n"],
        "cn_sse_gt": bonds["sse_gt"],
        "cn_sse_133": bonds["sse_133"],
        "cn_rmse_gt": bonds["rmse_gt"],
        "cn_rmse133": bonds["rmse133"],
    }


def _agg_frame_list(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(items)
    cn_n = sum(x["cn_n"] for x in items)
    sse_gt = sum(x["cn_sse_gt"] for x in items)
    sse_133 = sum(x["cn_sse_133"] for x in items)
    out = {k: sum(x[k] for x in items) / n for k in PHYSICAL_AVG_KEYS}
    out["gt_d_com_iface"] = sum(x["gt_d_com_iface"] for x in items) / n
    out.update({
        "cn_n": cn_n,
        "cn_sse_gt": sse_gt,
        "cn_sse_133": sse_133,
        "cn_rmse_gt": math.sqrt(sse_gt / max(1, cn_n)),
        "cn_rmse133": math.sqrt(sse_133 / max(1, cn_n)),
        "n_frames": n,
    })
    return out


def paired_bootstrap_summary(
    deltas: Sequence[float],
    n_boot: int = 2000,
    seed: int = 4242,
) -> Dict[str, Any]:
    """Compute complex-level paired mean, median, win/tie/loss, 95% bootstrap CI, and paired t/sign p-value."""
    vals = [float(x) for x in deltas]
    n = len(vals)
    if n == 0:
        return {"n": 0}
    mean_v = sum(vals) / n
    svals = sorted(vals)
    median_v = svals[n // 2] if n % 2 == 1 else 0.5 * (svals[n // 2 - 1] + svals[n // 2])
    var = sum((x - mean_v) ** 2 for x in vals) / max(n - 1, 1)
    sd = math.sqrt(var)
    se = sd / math.sqrt(n)
    t_stat = mean_v / se if se > 0 else 0.0
    p_norm = math.erfc(abs(t_stat) / math.sqrt(2.0))

    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += vals[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    ci_lo = boots[int(0.025 * n_boot)]
    ci_hi = boots[min(n_boot - 1, int(0.975 * n_boot))]
    return {
        "n": n,
        "mean": mean_v,
        "median": median_v,
        "std": sd,
        "ci95": [ci_lo, ci_hi],
        "t_stat": t_stat,
        "p_value_norm": p_norm,
        "n_pos": sum(1 for x in vals if x > 1e-12),
        "n_neg": sum(1 for x in vals if x < -1e-12),
        "n_tie": sum(1 for x in vals if abs(x) <= 1e-12),
    }


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 1e-12 or vy <= 1e-12:
        return 0.0
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return float(cov / math.sqrt(vx * vy))


def summarize_eval_rows(frame_rows: List[Dict[str, Any]], n_boot: int = 2000) -> Dict[str, Any]:
    """Aggregate frame-level evaluation rows into complex-macro, frame-macro, and quality-bin summaries."""
    by_complex: Dict[str, List[Dict[str, Any]]] = {}
    for row in frame_rows:
        by_complex.setdefault(row["complex_key"], []).append(row)

    paired_keys = (
        "dockq", "dockq_legacy", "dockq_f1", "irmsd", "lrmsd", "fnat",
        "cb_precision", "cb_f1", "bb_clash_30", "ca_clash_36", "d_com_iface",
    )
    per_complex: List[Dict[str, Any]] = []
    for ck in sorted(by_complex):
        rows = by_complex[ck]
        inp = _agg_frame_list([r["input"] for r in rows])
        out = _agg_frame_list([r["out"] for r in rows])
        fix = _agg_frame_list([r["out_fix"] for r in rows])
        per_complex.append({
            "complex_key": ck,
            "pdb_id": rows[0]["pdb_id"],
            "folder": rows[0]["folder"],
            "n_res": rows[0]["n_res"],
            "n_frames": len(rows),
            "input": inp,
            "out": out,
            "out_fix": fix,
            "delta_out": {k: out[k] - inp[k] for k in paired_keys},
            "delta_fix": {k: fix[k] - inp[k] for k in paired_keys},
        })

    def _macro(blocks: List[Dict[str, Any]]) -> Dict[str, Any]:
        nc = max(1, len(blocks))
        cn_n = sum(b["cn_n"] for b in blocks)
        sse_gt = sum(b["cn_sse_gt"] for b in blocks)
        sse_133 = sum(b["cn_sse_133"] for b in blocks)
        res = {k: sum(b[k] for b in blocks) / nc for k in PHYSICAL_AVG_KEYS}
        res["gt_d_com_iface"] = sum(b["gt_d_com_iface"] for b in blocks) / nc
        res.update({
            "cn_n": cn_n,
            "cn_rmse_gt": math.sqrt(sse_gt / max(1, cn_n)),
            "cn_rmse133": math.sqrt(sse_133 / max(1, cn_n)),
        })
        return res

    gt_dcom_delta = [c["input"]["gt_d_com_iface"] - c["input"]["d_com_iface"] for c in per_complex]
    out_dcom_delta = [c["delta_out"]["d_com_iface"] for c in per_complex]
    fix_dcom_delta = [c["delta_fix"]["d_com_iface"] for c in per_complex]

    in_macro = _macro([c["input"] for c in per_complex])
    out_macro = _macro([c["out"] for c in per_complex])
    fix_macro = _macro([c["out_fix"] for c in per_complex])
    in_macro["d_com_shift"] = 0.0
    out_macro["d_com_shift"] = out_macro["d_com_iface"] - in_macro["d_com_iface"]
    fix_macro["d_com_shift"] = fix_macro["d_com_iface"] - in_macro["d_com_iface"]
    in_macro["r_dcom"] = 0.0
    out_macro["r_dcom"] = _pearson(out_dcom_delta, gt_dcom_delta)
    fix_macro["r_dcom"] = _pearson(fix_dcom_delta, gt_dcom_delta)

    complex_macro = {
        "n_complexes": len(per_complex),
        "n_frames": len(frame_rows),
        "input": in_macro,
        "out": out_macro,
        "out_fix": fix_macro,
        "paired_out": {
            m: paired_bootstrap_summary([c["delta_out"][m] for c in per_complex], n_boot=n_boot)
            for m in paired_keys
        },
        "paired_fix": {
            m: paired_bootstrap_summary([c["delta_fix"][m] for c in per_complex], n_boot=n_boot)
            for m in paired_keys
        },
    }

    frame_macro = {
        "n_frames": len(frame_rows),
        "input": _agg_frame_list([r["input"] for r in frame_rows]),
        "out": _agg_frame_list([r["out"] for r in frame_rows]),
        "out_fix": _agg_frame_list([r["out_fix"] for r in frame_rows]),
    }

    bins_spec = [("[0.00, 0.50)", 0.0, 0.5), ("[0.50, 0.65)", 0.5, 0.65),
                 ("[0.65, 0.80)", 0.65, 0.8), ("[0.80, 1.01)", 0.8, 1.01)]
    quality_bins: Dict[str, Any] = {}
    for label, lo, hi in bins_spec:
        sub = [c for c in per_complex if lo <= c["input"]["dockq"] < hi]
        if sub:
            quality_bins[label] = {
                "n_complexes": len(sub),
                "input": _macro([c["input"] for c in sub]),
                "out": _macro([c["out"] for c in sub]),
                "out_fix": _macro([c["out_fix"] for c in sub]),
                "delta_out_dockq": sum(c["delta_out"]["dockq"] for c in sub) / len(sub),
                "delta_fix_dockq": sum(c["delta_fix"]["dockq"] for c in sub) / len(sub),
                "delta_out_irmsd": sum(c["delta_out"]["irmsd"] for c in sub) / len(sub),
                "win_out": sum(1 for c in sub if c["delta_out"]["dockq"] > 0),
                "win_fix": sum(1 for c in sub if c["delta_fix"]["dockq"] > 0),
            }
        else:
            quality_bins[label] = {"n_complexes": 0}

    return {
        "complex_macro": complex_macro,
        "frame_macro": frame_macro,
        "quality_bins": quality_bins,
        "per_complex": per_complex,
    }


def eval_anti_goodhart_gates(val_summary: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate the 4 anti-Goodhart feasibility gates on raw `out` vs `input`."""
    cm = val_summary["complex_macro"]
    inp = cm["input"]
    out = cm["out"]
    clash_ok = (out["bb_clash_30"] <= inp["bb_clash_30"] + 0.15) and (out["ca_clash_36"] <= inp["ca_clash_36"] + 0.02)
    cn_ok = out["cn_rmse_gt"] <= inp["cn_rmse_gt"] + 0.015
    prec_ok = out["cb_precision"] >= inp["cb_precision"] - 0.015
    geom_ok = (out["irmsd"] <= inp["irmsd"] - 0.010) and (out["lrmsd"] <= inp["lrmsd"] - 0.050)
    n_gates = int(clash_ok) + int(cn_ok) + int(prec_ok) + int(geom_ok)
    score = (
        -(out["irmsd"] - inp["irmsd"])
        - 0.10 * (out["lrmsd"] - inp["lrmsd"])
        + 0.50 * (out["dockq_f1"] - inp["dockq_f1"])
    )
    return {
        "clash_ok": bool(clash_ok),
        "cn_ok": bool(cn_ok),
        "prec_ok": bool(prec_ok),
        "geom_ok": bool(geom_ok),
        "n_gates": n_gates,
        "gate_pass": int(n_gates == 4),
        "score": float(score),
    }


def selection_key_anti_goodhart(val_summary: Dict[str, Any], update: int) -> Tuple[int, int, float, float, int]:
    """Hard-gated checkpoint ranking rejecting inward-crush DockQ hacks."""
    g = eval_anti_goodhart_gates(val_summary)
    out = val_summary["complex_macro"]["out"]
    return (
        int(g["gate_pass"]),
        int(g["n_gates"]),
        round(float(g["score"]), 6),
        -round(float(out["irmsd"]), 6),
        -int(update),
    )
