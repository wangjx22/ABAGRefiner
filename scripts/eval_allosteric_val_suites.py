#!/usr/bin/env python3
"""Evaluate Track 2 (FR-D2 baseline + AllostericEquiRefiner FR-E*) on ALL 4 Zero-Leakage Validation Suites:

  Suite 1: EDM Val(68) & Val-Novel(18) (680 real decoys, full metrics + CDR/CDR3 & shell RMSD breakdown)
  Suite 2: Val-Equilibrium(68) (exact covalent-complete native x1_full + 0.16 A sub-A basin on Val68)
  Suite 3: Val-LocalLoopClash(68) (surgical single CDR3/epitope loop clash on Val68)
  Suite 4: AF3 ∩ Val(9) (45 AF3 decoys from the 9 Val68-overlapping PDBs excluded from AF3-Dedup-430)

Zero Test(519) or AF3-Dedup-430 usage! Also performs grid calibration of (tau_clash, tau_clean) strictly on Suites 1-4.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import multiprocessing as mp
import pickle
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dhn_jit.geometry.se3 import (  # noqa: E402
    _so3_exp_batch,
    apply_se3,
    backbone_frames,
    build_gt_interface_mask,
    build_virtual_cb,
    kabsch_transform,
    sample_gt_basin_input,
)
from dhn_jit.models.allosteric_equi_refiner import (  # noqa: E402
    AllostericEquiRefiner,
    apply_relative_peptide_closure,
    infer_subchains_and_roles,
)
from dhn_jit.models.equiqa_ranker import EquiQARanker  # noqa: E402
from dhn_jit.models.force_equiframe_refiner import ForceEquiRefiner  # noqa: E402
from dhn_jit.training.recovery import atomic_json  # noqa: E402
from eval_af3_external_benchmark import _decode_record  # noqa: E402
from eval_metrics_v2 import K_IFACE, compute_single_metrics, eval_anti_goodhart_gates, summarize_eval_rows  # noqa: E402
from eval_val_energy_gated_refiner import geodesic_manifold_interp  # noqa: E402
from extract_mpnn_cache import build_chain_and_res_idx  # noqa: E402
from extract_mpnn_force_cache import _load_mpnn, extract_gt_free_physics_and_forces_chunk  # noqa: E402
from extract_synth_neg_cache import _extract_hv_ln  # noqa: E402
from train_allosteric_refiner import build_covalent_complete_native, perturb_single_loop_clash  # noqa: E402
from train_force_refiner import compute_batched_gt_free_forces  # noqa: E402


def hierarchical_geodesic_interp(
    x0: torch.Tensor,          # [1, L, 4, 3]
    x_final: torch.Tensor,     # [1, L, 4, 3]
    rec_info: Dict[str, Any],  # outputs of last recycle (or {} for FR-D2)
    pb: torch.Tensor,          # [1, L-1]
    valid: torch.Tensor,       # [1, L]
    ct: torch.Tensor,          # [1, L]
    cdr: torch.Tensor,         # [1, L]
    cids: Sequence[str],
    gamma: float,
) -> torch.Tensor:
    """Exact cumulative multi-domain SE(3)_sub x SE(3)^N_flex geodesic interpolation from x0 -> x_final."""
    if gamma <= 0.0:
        return x0
    if gamma >= 1.0:
        return x_final
    if "x_rigid" not in rec_info or "sub_role" not in rec_info:
        return geodesic_manifold_interp(x0, x_final, gamma)

    c0 = x0.float()
    cf = x_final.float()
    meta = infer_subchains_and_roles(c0, ct, cdr, valid, pb, chain_ids=[cids])
    sr = meta["sub_role"]

    # 1. Exact cumulative multi-domain rigid geodesic for VH(0), VL(1), Ag(2)
    x_rig1 = c0.clone()
    x_rig_g = c0.clone()
    for role_id in (0, 1, 2):
        m = (sr == role_id) & valid
        if int(m.sum().item()) < 4:
            continue
        m_core = (m & (~cdr)) if role_id in (0, 1) else m
        if int(m_core.sum().item()) < 4:
            m_core = m
        R_d, t_d = kabsch_transform(c0[:, :, 1, :], cf[:, :, 1, :], mask=m_core)
        x_d1 = apply_se3(c0, R_d, t_d)
        x_rig1 = torch.where(m[:, :, None, None], x_d1, x_rig1)

        cen = c0[0, m[0], 1, :].mean(dim=0, keepdim=True)
        t_cen_1 = x_d1[0, m[0], 1, :].mean(dim=0, keepdim=True)
        trc = R_d[:, 0, 0] + R_d[:, 1, 1] + R_d[:, 2, 2]
        theta = torch.acos(((trc - 1.0) * 0.5).clamp(-1.0 + 1e-7, 1.0 - 1e-7))
        skew_v = torch.stack([
            R_d[:, 2, 1] - R_d[:, 1, 2],
            R_d[:, 0, 2] - R_d[:, 2, 0],
            R_d[:, 1, 0] - R_d[:, 0, 1],
        ], dim=-1)
        om_dom = 0.5 * skew_v / torch.sinc(theta / math.pi).clamp_min(1e-4).unsqueeze(-1)
        R_dg = _so3_exp_batch(float(gamma) * om_dom)
        x_dg = torch.einsum("bnac,bxc->bnax", c0 - cen[:, None, None, :], R_dg) + (cen + float(gamma) * (t_cen_1 - cen))[:, None, None, :]
        x_rig_g = torch.where(m[:, :, None, None], x_dg, x_rig_g)

    # 2. Local residual elastic/flexible SE(3)^N geodesic step from x_rig1 -> cf applied on x_rig_g
    Rr, tr = backbone_frames(x_rig1)
    Rf, tf = backbone_frames(cf)
    R_rel = torch.matmul(Rf, Rr.transpose(-2, -1))
    trc = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
    theta = torch.acos(((trc - 1.0) * 0.5).clamp(-1.0 + 1e-7, 1.0 - 1e-7))
    skew_v = torch.stack([
        R_rel[..., 2, 1] - R_rel[..., 1, 2],
        R_rel[..., 0, 2] - R_rel[..., 2, 0],
        R_rel[..., 1, 0] - R_rel[..., 0, 1],
    ], dim=-1)
    omega_flex = 0.5 * skew_v / torch.sinc(theta / math.pi).clamp_min(1e-4).unsqueeze(-1)
    dR_f = _so3_exp_batch((float(gamma) * omega_flex).reshape(-1, 3)).reshape_as(Rr)

    Rm, tm = backbone_frames(x_rig_g)
    Rm_g = torch.matmul(dR_f, Rm)
    dt_flex_loc = torch.einsum("bnx,bnxc->bnc", tf - tr, Rr)
    dt_flex_mg = torch.einsum("bnc,bnxc->bnx", dt_flex_loc, Rm)
    tm_g = tm + float(gamma) * dt_flex_mg

    x_loc_m = torch.einsum("bnax,bnxc->bnac", x_rig_g - tm.unsqueeze(2), Rm)
    x_out = torch.einsum("bnac,bnxc->bnax", x_loc_m, Rm_g) + tm_g.unsqueeze(2)
    x_out = apply_relative_peptide_closure(x_out, x_rig_g, pb, valid, step_size=0.25, n_steps=1)
    return torch.where(valid[:, :, None, None], x_out, c0)


@torch.no_grad()
def compute_regional_rmsd_stats(
    pred: torch.Tensor,    # [L, 4, 3]
    x0: torch.Tensor,      # [L, 4, 3]
    gt: torch.Tensor,      # [L, 4, 3]
    gm: torch.Tensor,      # [L]
    ct: torch.Tensor,      # [L]
    cdr: torch.Tensor,     # [L]
    cids: Sequence[str],
    gt_if: torch.Tensor,   # [L]
) -> Dict[str, float]:
    """Evaluate interface-outward regional RMSDs (CDR3, CDR, Epitope, Shells <6/6-10/10-16/>16A) after Ab-FW align."""
    cb_gt = build_virtual_cb(gt.unsqueeze(0))[0]
    d_mat = torch.cdist(cb_gt, cb_gt)
    inter = (ct.unsqueeze(1) != ct.unsqueeze(0)) & gm.unsqueeze(1) & gm.unsqueeze(0)
    d_inter = d_mat.masked_fill(~inter, 1e6).amin(dim=-1)

    # Identify CDR-H3 / longest CDR island on VH
    ab_cids = [cids[i] for i in range(len(cids)) if int(ct[i].item()) == 0]
    vh_cid = ab_cids[0] if ab_cids else None
    vh_cdr_runs: List[Tuple[int, int]] = []
    rs = None
    for i in range(len(cids) + 1):
        ok = (i < len(cids)) and (vh_cid is not None) and (cids[i] == vh_cid) and bool(cdr[i].item()) and bool(gm[i].item())
        if ok and rs is None:
            rs = i
        elif (not ok) and rs is not None:
            vh_cdr_runs.append((rs, i))
            rs = None
    cdr3_m = torch.zeros_like(gm)
    if vh_cdr_runs:
        s3, e3 = vh_cdr_runs[-1]
        cdr3_m[s3:e3] = True

    ab_fr = ((ct == 0) & (~cdr) & (~gt_if) & gm).unsqueeze(0)
    if ab_fr.sum() < 5:
        ab_fr = ((ct == 0) & gm).unsqueeze(0)

    def _aln_diffs(bb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        R_ab, t_ab = kabsch_transform(bb[None, :, 1, :], gt[None, :, 1, :], mask=ab_fr)
        bb_ab = apply_se3(bb.unsqueeze(0), R_ab, t_ab)[0]
        # Complex iRMSD-style local frame alignment for internal/shell errors & Ab-FW frame for CDR/Epitope in complex gauge
        ag_core = ((ct == 1) & (d_inter > 12.0) & gm).unsqueeze(0)
        if ag_core.sum() < 5:
            ag_core = ((ct == 1) & gm).unsqueeze(0)
        R_ag, t_ag = kabsch_transform(bb[None, :, 1, :], gt[None, :, 1, :], mask=ag_core)
        bb_ag = apply_se3(bb.unsqueeze(0), R_ag, t_ag)[0]
        bb_self = torch.where((ct == 0)[:, None, None], bb_ab, bb_ag)
        return (bb_ab[:, 1] - gt[:, 1]), (bb_self[:, 1] - gt[:, 1])

    d_ab_in, d_self_in = _aln_diffs(x0)
    d_ab_pr, d_self_pr = _aln_diffs(pred)

    out: Dict[str, float] = {}
    def _rms(vec: torch.Tensor, m: torch.Tensor) -> Optional[float]:
        return None if int(m.sum().item()) == 0 else float(vec[m].square().sum(-1).mean().sqrt().item())

    regions = [
        ("cdr3_in_abfr", cdr3_m & gm, d_ab_in, d_ab_pr),
        ("cdr_in_abfr", (ct == 0) & cdr & gm, d_ab_in, d_ab_pr),
        ("epi_in_abfr", (ct == 1) & gt_if & gm, d_ab_in, d_ab_pr),
        ("shell_0_6A_int", gm & (d_inter < 6.0), d_self_in, d_self_pr),
        ("shell_6_10A_int", gm & (d_inter >= 6.0) & (d_inter < 10.0), d_self_in, d_self_pr),
        ("shell_10_16A_int", gm & (d_inter >= 10.0) & (d_inter < 16.0), d_self_in, d_self_pr),
        ("shell_16plus_int", gm & (d_inter >= 16.0), d_self_in, d_self_pr),
    ]
    for name, m, vi, vp in regions:
        ri = _rms(vi, m); rp = _rms(vp, m)
        if ri is not None and rp is not None:
            out[f"in_{name}"] = ri
            out[f"out_{name}"] = rp
    return out


def _clash_and_contact_stats(coords: torch.Tensor, ff: torch.Tensor, ct: torch.Tensor, valid: torch.Tensor, aa: torch.Tensor) -> Dict[str, float]:
    c5 = float(ff[:, 42].float().sum().item()) * 0.5
    bb30 = float(ff[:, 43].float().sum().item()) * 0.5
    ca36 = float(ff[:, 44].float().sum().item()) * 0.5
    cb36 = float(ff[:, 45].float().sum().item()) * 0.5
    iface = build_gt_interface_mask(coords.unsqueeze(0), ct.unsqueeze(0), valid.unsqueeze(0), cutoff=10.0)[0].bool() & valid
    dlb_if = float(ff[iface, 2].float().mean().item()) if iface.any() else float(ff[valid, 2].float().mean().item())

    # Smooth CB@5.5A and 4-atom BB@5.0A pair counts for clean-input contact-retention guard
    cb = build_virtual_cb(coords.float())
    has_cb = valid & (aa != 5) & (aa < 20)
    ab = (ct == 0) & has_cb; ag = (ct == 1) & has_cb
    n_cb55 = 0.0
    if ab.any() and ag.any():
        d = torch.cdist(cb[ab], cb[ag])
        n_cb55 = float(torch.sigmoid((5.5 - d) / 0.35).sum().item())

    ab_v = (ct == 0) & valid; ag_v = (ct == 1) & valid
    n_bb50 = 0.0
    if ab_v.any() and ag_v.any():
        d_ca_if = torch.cdist(coords[ab_v, 1].float(), coords[ag_v, 1].float())
        nab = (d_ca_if < 12.0).any(dim=1); nag = (d_ca_if < 12.0).any(dim=0)
        if nab.any() and nag.any():
            dbb = torch.cdist(coords[ab_v][nab].float().reshape(-1, 3), coords[ag_v][nag].float().reshape(-1, 3))
            n_bb50 = float(torch.sigmoid((5.0 - dbb) / 0.25).sum().item())

    return {"c5": c5, "bb30": bb30, "ca36": ca36, "cb36": cb36, "dlb_if": dlb_if, "n_cb55": n_cb55, "n_bb50": n_bb50}


def _cn_rmse_133(x: torch.Tensor, pb: torch.Tensor) -> float:
    if x.shape[0] < 2 or int(pb.sum().item()) == 0:
        return 0.0
    d_cn = torch.sqrt((x[:-1, 2] - x[1:, 0]).square().sum(dim=-1) + 1e-12)
    return float((d_cn - 1.33)[pb.bool()].square().mean().sqrt().item())


def _worker(
    gpu_id: int,
    rank_idx: int,
    n_workers: int,
    fr_specs_json: str,
    qa_ckpt_path: str,
    prep_dir_str: str,
    af3_bundle_path: str,
    tmp_path_str: str,
    q: Any,
) -> None:
    try:
        torch.cuda.set_device(gpu_id)
        dev = torch.device(f"cuda:{gpu_id}")
        prep_dir = Path(prep_dir_str)
        fr_specs: List[Tuple[str, str]] = json.loads(fr_specs_json)

        mpnn, pmu = _load_mpnn(prep_dir / "proteinmpnn_v48_020", dev)
        qa_ckpt = torch.load(qa_ckpt_path, map_location="cpu", weights_only=False)
        qa_model = EquiQARanker(**qa_ckpt["model_cfg"]).to(dev).eval()
        qa_model.load_state_dict(qa_ckpt["ema_state"], strict=True)
        qa_use_hv = bool(qa_ckpt["model_cfg"].get("use_mpnn_hv", False))

        models: Dict[str, Any] = {}
        for name, ckpath in fr_specs:
            ck = torch.load(ckpath, map_location="cpu", weights_only=False)
            if "arch_mode" in ck or "arch_mode" in ck.get("model_cfg", {}):
                m = AllostericEquiRefiner(**ck["model_cfg"]).to(dev).eval()
            else:
                m = ForceEquiRefiner(**ck["model_cfg"]).to(dev).eval()
            m.load_state_dict(ck["ema_state"], strict=True)
            models[name] = m

        # Build the 4 Validation Suites deterministically (Zero Test/AF3-430 contact!)
        val_recs = torch.load(prep_dir / "cache_val.pt", map_location="cpu", weights_only=False)["records"]
        val_ff = torch.load(prep_dir / "mpnn_force_cache/force_val.pt", map_location="cpu", weights_only=False)["records"]
        val_hv = torch.load(prep_dir / "mpnn_v48_020_cache/mpnn_val.pt", map_location="cpu", weights_only=False)["records"] if qa_use_hv else None

        tasks: List[Dict[str, Any]] = []
        # Suite 1: EDM Val(68) (all 10 frames/complex)
        for ci, r in enumerate(val_recs):
            if ci % n_workers != rank_idx:
                continue
            L = int(r["num_residues"])
            for fi, fnum in enumerate(r["frames"]):
                iid = f"{r['complex_key']}_f{int(fnum):03d}"
                tasks.append({
                    "suite": "suite1_edm_val68",
                    "id": iid, "complex_key": r["complex_key"], "pdb_id": r["pdb_id"], "folder": r["folder"],
                    "x0": r["decoys"][fi].float(), "gt": r["gt"].float(), "gm": r["gt_mask"].bool(),
                    "ct": r["chain_type"].long(), "aa": r["aatype"].long(), "cdr": r["cdr_mask"].bool(),
                    "pb": r["peptide_bond_masks"][fi].bool() if L > 1 else torch.zeros(0, dtype=torch.bool),
                    "cids": r["chain_ids"],
                    "ff0": val_ff[iid].float(),
                    "hv0": val_hv[iid][:, :128] if val_hv is not None else None,
                })

            # Suite 2 (Equilibrium: exact native + 0.16 A micro-jitter) & Suite 3 (Loop-Fix clash) on Val(68)
            x1_full = build_covalent_complete_native(r["gt"].float(), r["gt_mask"].bool(), r["decoys"][0].float(), r["chain_type"].long(), r["peptide_bond_masks"][0].bool() if L > 1 else torch.zeros(0, dtype=torch.bool), r["chain_ids"])
            rng_c = random.Random(10000 + ci)
            torch.manual_seed(10000 + ci)
            pb0 = r["peptide_bond_masks"][0].bool() if L > 1 else torch.zeros(0, dtype=torch.bool)
            # Suite 2a: exact native, Suite 2b: 0.16A jitter
            x_jit = sample_gt_basin_input(
                x1_full.unsqueeze(0), x1_full.unsqueeze(0), r["chain_type"].long().unsqueeze(0),
                r["cdr_mask"].bool().unsqueeze(0), torch.ones((1, L), dtype=torch.bool), torch.ones((1, L), dtype=torch.bool),
                pb0.unsqueeze(0), prob=1.0, rigid_trans=0.15, rigid_rot_deg=0.7, flex_trans=0.06, flex_rot_deg=0.8,
            )[0]
            for tag, x_s2 in [("eq_exact", x1_full), ("eq_jitter", x_jit)]:
                tasks.append({
                    "suite": "suite2_val_equilibrium",
                    "id": f"{r['complex_key']}_{tag}", "complex_key": r["complex_key"], "pdb_id": r["pdb_id"], "folder": r["folder"],
                    "x0": x_s2, "gt": r["gt"].float(), "gm": r["gt_mask"].bool(),
                    "ct": r["chain_type"].long(), "aa": r["aatype"].long(), "cdr": r["cdr_mask"].bool(),
                    "pb": pb0, "cids": r["chain_ids"], "ff0": None, "hv0": None,
                })
            # Suite 3: Surgical Single-Loop Clash on Val(68)
            x_lc = perturb_single_loop_clash(x1_full, r["chain_type"].long(), r["cdr_mask"].bool(), torch.ones(L, dtype=torch.bool), pb0, r["chain_ids"], rng_c)
            tasks.append({
                "suite": "suite3_val_loopclash",
                "id": f"{r['complex_key']}_loopclash", "complex_key": r["complex_key"], "pdb_id": r["pdb_id"], "folder": r["folder"],
                "x0": x_lc, "gt": r["gt"].float(), "gm": r["gt_mask"].bool(),
                "ct": r["chain_type"].long(), "aa": r["aatype"].long(), "cdr": r["cdr_mask"].bool(),
                "pb": pb0, "cids": r["chain_ids"], "ff0": None, "hv0": None,
            })

        # Suite 4: AF3 ∩ Val(9) ONLY (in_val68 == True; completely excluded from AF3-Dedup-430!)
        with gzip.open(af3_bundle_path, "rb") as fh:
            af3_b = pickle.load(fh)
        af3_val_recs = [rec for rec in af3_b["records"] if rec.get("in_val68", False)]
        for ai, rec in enumerate(af3_val_recs):
            if ai % n_workers != rank_idx:
                continue
            d = _decode_record(rec)
            L = int(rec["num_residues"])
            for k in range(d["x0_all"].shape[0]):
                tasks.append({
                    "suite": "suite4_af3_val9",
                    "id": f"{rec['source_record_id']}_s{k}", "complex_key": rec["source_record_id"], "pdb_id": rec["pdb_id"], "folder": "AF3_VAL",
                    "x0": d["x0_all"][k].float(), "gt": d["gt"].float(), "gm": d["gt_mask"].bool(),
                    "ct": d["ct"].long(), "aa": d["aa"].long(), "cdr": d["cdr"].bool(),
                    "pb": d["pb_all"][k].bool() if L > 1 else torch.zeros(0, dtype=torch.bool),
                    "cids": d["cids"], "ff0": None, "hv0": None,
                })

        out_rows: Dict[str, List[Dict[str, Any]]] = {name: [] for name, _ in fr_specs}
        t0 = time.time()

        with torch.no_grad():
            for ti, tk in enumerate(tasks):
                x0 = tk["x0"].unsqueeze(0).to(dev)
                gt1 = tk["gt"].unsqueeze(0).to(dev)
                gm1 = tk["gm"].unsqueeze(0).to(dev)
                ct1 = tk["ct"].unsqueeze(0).to(dev)
                aa1 = tk["aa"].unsqueeze(0).to(dev)
                cdr1 = tk["cdr"].unsqueeze(0).to(dev)
                L = x0.shape[1]
                vd1 = torch.ones((1, L), dtype=torch.bool, device=dev)
                pb1 = tk["pb"].unsqueeze(0).to(dev) if L > 1 else torch.zeros((1, 0), dtype=torch.bool, device=dev)
                gt_if = build_gt_interface_mask(gt1, ct1, gm1, cutoff=K_IFACE)[0].bool() & gm1[0]
                if not gt_if.any():
                    continue
                ce1, ri1 = build_chain_and_res_idx(tk["cids"])
                ce1 = ce1.to(dev).unsqueeze(0); ri1 = ri1.to(dev).unsqueeze(0)

                if tk["ff0"] is not None:
                    ff0 = tk["ff0"].unsqueeze(0).to(dev)
                else:
                    ff_r0 = extract_gt_free_physics_and_forces_chunk(x0, ct1[0], aa1[0], tk["cids"], vd1[0], mpnn, pmu)
                    ff0 = torch.cat([ff_r0["scalars"], ff_r0["f_cpx_loc"], ff_r0["f_dlb_loc"], ff_r0["f_clash_loc"], ff_r0["clash_stats"]], dim=-1).float()
                if qa_use_hv:
                    hv0 = tk["hv0"].unsqueeze(0).to(dev) if tk["hv0"] is not None else _extract_hv_ln(mpnn, pmu, x0, aa1, ce1, ri1, vd1)
                else:
                    hv0 = None

                fine = (build_gt_interface_mask(x0, ct1, vd1, cutoff=10.0) | (cdr1 & vd1)) & vd1
                m_in = compute_single_metrics(x0[0], gt1[0], gm1[0], gt_if, pb1[0], ct1[0], tk["cids"], aatype=aa1[0])
                st0 = _clash_and_contact_stats(x0[0], ff0[0], ct1[0], vd1[0], aa1[0])
                cn0 = _cn_rmse_133(x0[0], pb1[0])

                for arm_name, fr_m in models.items():
                    force_fn = lambda xc: compute_batched_gt_free_forces(xc, ct1, aa1, [tk["cids"]], vd1, mpnn, pmu)
                    if isinstance(fr_m, AllostericEquiRefiner):
                        pred1, recs = fr_m(x0, aa1, ct1, cdr1, fine, vd1, pb1, force_fn, ff0, chain_ids=[tk["cids"]])
                    else:
                        pred1, recs = fr_m(x0, aa1, ct1, cdr1, fine, vd1, pb1, force_fn, ff0)
                    rec_last = recs[-1] if recs else {}

                    x05 = hierarchical_geodesic_interp(x0, pred1, rec_last, pb1, vd1, ct1, cdr1, tk["cids"], 0.5)
                    x025 = hierarchical_geodesic_interp(x0, pred1, rec_last, pb1, vd1, ct1, cdr1, tk["cids"], 0.25)
                    cands3 = torch.cat([pred1, x05, x025], dim=0)
                    ff_res = extract_gt_free_physics_and_forces_chunk(cands3, ct1[0], aa1[0], tk["cids"], vd1[0], mpnn, pmu)
                    ff3 = torch.cat([ff_res["scalars"], ff_res["f_cpx_loc"], ff_res["f_dlb_loc"], ff_res["f_clash_loc"], ff_res["clash_stats"]], dim=-1).float()
                    ff4 = torch.cat([ff0, ff3], dim=0)
                    cands4 = torch.cat([x0, cands3], dim=0)

                    if qa_use_hv:
                        hv3 = _extract_hv_ln(mpnn, pmu, cands3, aa1.expand(3, L), ce1.expand(3, L), ri1.expand(3, L), vd1.expand(3, L))
                        hv4 = torch.cat([hv0, hv3], dim=0)
                    else:
                        hv4 = None

                    q_scores = qa_model(
                        cands4, ff4, aa1.expand(4, L), ct1.expand(4, L), cdr1.expand(4, L), vd1.expand(4, L),
                        pb1.expand(4, max(0, L - 1)), mpnn_hv=hv4, group_shape=(1, 4),
                    )["score"].tolist()

                    cand_info = {}
                    for gi, gval in enumerate([0.0, 1.0, 0.5, 0.25]):
                        if gi == 0:
                            mg = m_in; stg = st0; cng = cn0
                            reg = {}
                        else:
                            xg = cands4[gi]
                            mg = compute_single_metrics(xg, gt1[0], gm1[0], gt_if, pb1[0], ct1[0], tk["cids"], aatype=aa1[0])
                            stg = _clash_and_contact_stats(xg, ff4[gi], ct1[0], vd1[0], aa1[0])
                            cng = _cn_rmse_133(xg, pb1[0])
                            reg = compute_regional_rmsd_stats(xg, x0[0], gt1[0], gm1[0], ct1[0], cdr1[0], tk["cids"], gt_if)

                        # Tightened guard_v2 + crystal-safe virtual-CB slack + legacy FR-D2 compatibility
                        c5_slack = 0.005 if st0["c5"] <= 0.01 else 1e-4
                        cb_ok = (stg["cb36"] <= max(st0["cb36"], 1.5) + 0.5 + 1e-6) or (stg["bb30"] < st0["bb30"] - 0.5)
                        clean_in = (st0["bb30"] < 0.5) and (st0["ca36"] < 0.5)
                        ret_ok = True if (not clean_in) else (stg["n_cb55"] >= 0.95 * st0["n_cb55"])
                        guard_v2 = (
                            (stg["bb30"] <= st0["bb30"] + 1e-6)
                            and (stg["ca36"] <= st0["ca36"] + 1e-6)
                            and cb_ok
                            and (stg["c5"] <= st0["c5"] + c5_slack)
                            and (cng <= cn0 + 0.0025 + 1e-6)
                            and ret_ok
                        )
                        cand_info[str(gval)] = {
                            "q": float(q_scores[gi]),
                            "dq": float(q_scores[gi] - q_scores[0]),
                            "dc5": float(stg["c5"] - st0["c5"]),
                            "dbb30": float(stg["bb30"] - st0["bb30"]),
                            "dcn133": float(cng - cn0),
                            "ddlb_if": float(stg["dlb_if"] - st0["dlb_if"]),
                            "dn_bb50": float(stg["n_bb50"] - st0["n_bb50"]),
                            "dn_cb55": float(stg["n_cb55"] - st0["n_cb55"]),
                            "guard_v2": bool(guard_v2),
                            "metrics": mg,
                            "regional": reg,
                        }

                    out_rows[arm_name].append({
                        "suite": tk["suite"], "id": tk["id"], "complex_key": tk["complex_key"],
                        "pdb_id": tk["pdb_id"], "folder": tk["folder"], "n_res": L,
                        "st0": st0, "cn0": cn0, "input": m_in, "cands": cand_info,
                    })

                if (ti + 1) % 60 == 0 or (ti + 1) == len(tasks):
                    print(f"[GPU {gpu_id}] {ti+1}/{len(tasks)} Val-Suite tasks ({time.time()-t0:.1f}s)", flush=True)

        torch.save(out_rows, tmp_path_str)
        q.put((gpu_id, tmp_path_str, None))
    except Exception:
        import traceback
        q.put((gpu_id, None, traceback.format_exc()))


def select_row_action(row: Dict[str, Any], policy: str, tau_clash: float = 0.005, tau_clean: float = 0.03) -> str:
    """Select the accepted geodesic interpolation step (`gamma`) under the specified gating policy."""
    cands = row["cands"]
    if policy == "raw_1.0":
        return "1.0"
    if policy == "guard_v2":
        for g in ("1.0", "0.5", "0.25"):
            if cands[g]["guard_v2"]:
                return g
        return "0.0"
    if policy == "fr_d2_legacy_002":
        st0 = row["st0"]; cn0 = row["cn0"]
        for g in ("1.0", "0.5", "0.25"):
            c = cands[g]
            if (c["dc5"] <= 0.05) and (c["dbb30"] <= 1e-6) and (c["metrics"]["ca_clash_36"] <= st0["ca36"] + 1e-6) and (c["dq"] >= 0.02):
                return g
        return "0.0"
    if policy == "gated_v3":
        # Contact-non-erosion & equilibrium-adaptive Basin-Argmax (Val-calibrated)
        st0 = row["st0"]
        in_clash = (st0["bb30"] >= 0.5) or (st0["ca36"] >= 0.5) or (st0["c5"] >= 0.08)
        best_g = "0.0"
        best_u = -1e9
        for g in ("0.25", "0.5", "1.0"):
            c = cands[g]
            if not c["guard_v2"]:
                continue
            dn_cb = float(c.get("dn_cb55", 0.0))
            dn_bb = float(c.get("dn_bb50", 0.0))
            relieved_bb = max(0.0, -float(c["dbb30"]))
            if in_clash:
                req = tau_clash if (c["dbb30"] < -0.5 or c["dc5"] <= -0.04) else max(tau_clash, 0.02)
                if c["dq"] < req:
                    continue
                if dn_cb < -(0.15 + 0.25 * relieved_bb):
                    continue
            else:
                if (c["dq"] < tau_clean) or (c["ddlb_if"] < -0.005):
                    continue
                if (dn_bb < -0.25) or (dn_cb < -0.10):
                    continue
            u = float(c["dq"]) - 0.10 * float(c["dc5"]) - 2.0 * max(0.0, float(c["dcn133"])) + 0.45 * min(0.0, dn_cb)
            if u > best_u:
                best_u = u
                best_g = g
        return best_g
    # Equilibrium-adaptive Basin-Argmax (`gated_v2`)
    st0 = row["st0"]
    in_clash = (st0["bb30"] >= 0.5) or (st0["ca36"] >= 0.5) or (st0["c5"] >= 0.15)
    best_g = "0.0"
    best_u = -1e9
    for g in ("0.25", "0.5", "1.0"):
        c = cands[g]
        if not c["guard_v2"]:
            continue
        if in_clash:
            req = tau_clash if (c["dbb30"] < -0.5 or c["dc5"] <= -0.05) else max(tau_clash, 0.02)
            if c["dq"] < req:
                continue
        else:
            if (c["dq"] < tau_clean) or (c["ddlb_if"] < -0.015):
                continue
        u = float(c["dq"]) - 0.10 * float(c["dc5"]) - 2.0 * max(0.0, float(c["dcn133"]))
        if u > best_u:
            best_u = u
            best_g = g
    return best_g


def summarize_suite(rows: List[Dict[str, Any]], policy: str, nov_keys: set, tau_clash: float, tau_clean: float) -> Dict[str, Any]:
    """Aggregate complex-macro DockQ, DockQ_F1, clash, and anti-Goodhart gate statistics for a suite."""
    eval_rows = []
    reg_acc: Dict[str, List[float]] = {}
    gamma_cnt = {"0.0": 0, "0.25": 0, "0.5": 0, "1.0": 0}
    for r in rows:
        g = select_row_action(r, policy, tau_clash, tau_clean)
        gamma_cnt[g] += 1
        out_m = r["cands"][g]["metrics"]
        eval_rows.append({
            "id": r["id"], "complex_key": r["complex_key"], "pdb_id": r["pdb_id"],
            "folder": r["folder"], "n_res": r["n_res"],
            "input": r["input"], "out": out_m, "out_fix": out_m,
        })
        if g != "0.0":
            for rk, rv in r["cands"][g]["regional"].items():
                reg_acc.setdefault(rk, []).append(rv)
        else:
            # 0 delta when rejected
            reg1 = r["cands"]["1.0"]["regional"]
            for rk, rv in reg1.items():
                if rk.startswith("in_"):
                    reg_acc.setdefault(rk, []).append(rv)
                    reg_acc.setdefault("out_" + rk[3:], []).append(rv)

    summ = summarize_eval_rows(eval_rows, n_boot=500)
    gates = eval_anti_goodhart_gates(summ)
    cm = summ["complex_macro"]
    out_d: Dict[str, Any] = {
        "n_complexes": cm.get("n_complexes", len({er["complex_key"] for er in eval_rows})),
        "n_frames": cm.get("n_frames", len(eval_rows)),
        "gammas": gamma_cnt,
        "in_dockq": cm["input"]["dockq"],
        "out_dockq": cm["out"]["dockq"],
        "d_dockq": round(cm["out"]["dockq"] - cm["input"]["dockq"], 5),
        "d_dqf1": round(cm["out"]["dockq_f1"] - cm["input"]["dockq_f1"], 5),
        "d_fnat": round(cm["out"]["fnat"] - cm["input"]["fnat"], 5),
        "d_fnat_prec": round(cm["out"]["fnat_precision"] - cm["input"]["fnat_precision"], 5),
        "d_irmsd": round(cm["out"]["irmsd"] - cm["input"]["irmsd"], 5),
        "d_lrmsd": round(cm["out"]["lrmsd"] - cm["input"]["lrmsd"], 5),
        "bb30": f"{cm['input']['bb_clash_30']:.3f}->{cm['out']['bb_clash_30']:.3f}",
        "ca36": f"{cm['input']['ca_clash_36']:.3f}->{cm['out']['ca_clash_36']:.3f}",
        "cb36": f"{cm['input']['cb_clash_36']:.3f}->{cm['out']['cb_clash_36']:.3f}",
        "d_cn_133": round(cm["out"].get("cn_rmse133", 0.0) - cm["input"].get("cn_rmse133", 0.0), 5),
        "d_cn_gt": round(cm["out"].get("cn_rmse_gt", 0.0) - cm["input"].get("cn_rmse_gt", 0.0), 5),
        "gates": f"{gates['n_gates']}/4",
        "gate_detail": gates,
    }
    nov_rows = [er for er in eval_rows if er["complex_key"] in nov_keys]
    if nov_rows:
        ns = summarize_eval_rows(nov_rows, n_boot=300)
        ncm = ns["complex_macro"]
        out_d["novel18_d_dockq"] = round(ncm["out"]["dockq"] - ncm["input"]["dockq"], 5)
        out_d["novel18_d_irmsd"] = round(ncm["out"]["irmsd"] - ncm["input"]["irmsd"], 5)
    reg_deltas = {}
    for k in list(reg_acc.keys()):
        if k.startswith("in_"):
            base = k[3:]
            vi = sum(reg_acc[k]) / len(reg_acc[k])
            vo = sum(reg_acc["out_" + base]) / len(reg_acc["out_" + base])
            reg_deltas[base] = {"in": round(vi, 4), "out": round(vo, 4), "delta": round(vo - vi, 5)}
    out_d["regional"] = reg_deltas
    return out_d


def main() -> None:
    """CLI entry point for evaluating checkpoints across the 4 validation suites."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa-ckpt", default=str(CODE_ROOT / "runs/force_equi_qa_20261205/qa_b/checkpoints/best.pt"))
    ap.add_argument("--fr-specs", required=True, help="Comma-separated name:ckpt_path pairs")
    ap.add_argument("--prep-dir", default=str(CODE_ROOT / "runs/arm_c_jit_fape_official_20261203/data_prep"))
    ap.add_argument("--af3-bundle", default=str(CODE_ROOT / "runs/force_equi_qa_20261205/af3_dedup_bundle.pkl.gz"))
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--gpus", default="0,2,3,4")
    ap.add_argument("--from-raw-cache", action="store_true")
    args = ap.parse_args()

    fr_specs = []
    for tok in args.fr_specs.split(","):
        if ":" in tok:
            n, p = tok.split(":", 1)
            fr_specs.append((n.strip(), p.strip()))
    assert fr_specs, "Need --fr-specs"
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    prep_dir = Path(args.prep_dir)
    raw_cache_p = out_json.with_suffix(".raw_rows.pt")

    if args.from_raw_cache and raw_cache_p.exists():
        merged = torch.load(raw_cache_p, map_location="cpu", weights_only=False)
        print(f"Loaded Val raw cache -> {raw_cache_p}", flush=True)
    else:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = []
        tmp_paths = []
        for ri, gid in enumerate(gpus):
            tp = str(out_json.parent / f"_tmp_val_s_{ri}.pt")
            tmp_paths.append(tp)
            p = ctx.Process(
                target=_worker,
                args=(gid, ri, len(gpus), json.dumps(fr_specs), args.qa_ckpt, str(prep_dir), args.af3_bundle, tp, q),
            )
            p.start()
            procs.append(p)

        merged: Dict[str, List[Dict[str, Any]]] = {n: [] for n, _ in fr_specs}
        for _ in gpus:
            gid, tp, err = q.get()
            if err is not None:
                for p in procs:
                    p.terminate()
                raise RuntimeError(f"Worker GPU {gid} failed:\n{err}")
            part = torch.load(tp, map_location="cpu", weights_only=False)
            for n, rows in part.items():
                merged[n].extend(rows)
            Path(tp).unlink(missing_ok=True)
        for p in procs:
            p.join()
        torch.save(merged, raw_cache_p)

    leak = json.loads((prep_dir / "leakage_audit.json").read_text())
    nov_keys = {x["complex_key"] for x in (leak.get("validation_per_complex") or leak.get("val_per_complex") or []) if not x.get("is_ag_dup_90", False)}

    report: Dict[str, Any] = {}
    for name, _ in fr_specs:
        rows = merged[name]
        by_suite: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            by_suite.setdefault(r["suite"], []).append(r)

        arm_res: Dict[str, Any] = {}
        base_pols = ["raw_1.0", "guard_v2"]
        if name == "FR-D2":
            base_pols.append("fr_d2_legacy_002")
        for pol in base_pols:
            arm_res[pol] = {sk: summarize_suite(sr, pol, nov_keys, 0.005, 0.03) for sk, sr in sorted(by_suite.items())}

        # Grid-calibrate gated_v3 (tau_clash, tau_clean) strictly on Val Suites 1-4
        best_cfg = None
        best_grid_score = -1e9
        grid_trials = {}
        for pol_g in ("gated_v2", "gated_v3"):
            for tc in (0.00, 0.02):
                for tclean in (0.02, 0.04, 0.05, 0.06, 0.08):
                    tag = f"{pol_g}_tc{tc:.2f}_tn{tclean:.2f}"
                    s_map = {sk: summarize_suite(sr, pol_g, nov_keys, tc, tclean) for sk, sr in sorted(by_suite.items())}
                    grid_trials[tag] = s_map
                    s1 = s_map.get("suite1_edm_val68", {})
                    s2 = s_map.get("suite2_val_equilibrium", {})
                    s3 = s_map.get("suite3_val_loopclash", {})
                    s4 = s_map.get("suite4_af3_val9", {})
                    sc = (
                        float(s1.get("d_dockq", 0.0))
                        + 0.5 * float(s1.get("novel18_d_dockq", 0.0))
                        + 0.5 * float(s4.get("d_dockq", 0.0))
                        + 0.3 * float(s3.get("d_dockq", 0.0))
                        + 2.0 * min(0.0, float(s2.get("d_dockq", 0.0)) + 0.0005)
                    )
                    if sc > best_grid_score:
                        best_grid_score = sc
                        best_cfg = (tag, pol_g, tc, tclean, s_map)
        arm_res["best_gated_v2"] = {"tag": best_cfg[0], "policy": best_cfg[1], "tau_clash": best_cfg[2], "tau_clean": best_cfg[3], "suites": best_cfg[4]}
        arm_res["grid_trials"] = grid_trials
        report[name] = arm_res

        print(f"\n=== {name} Summary across 4 Val Suites ===", flush=True)
        for pol_name, s_dict in [("raw_1.0", arm_res["raw_1.0"]), ("guard_v2", arm_res["guard_v2"]), (best_cfg[0], best_cfg[4])]:
            for sk, sv in s_dict.items():
                c3 = sv["regional"].get("cdr3_in_abfr", {}).get("delta", 0.0)
                s06 = sv["regional"].get("shell_0_6A_int", {}).get("delta", 0.0)
                n18 = sv.get("novel18_d_dockq", 0.0)
                print(
                    f"  [{pol_name:24s} | {sk:22s}] dDq={sv['d_dockq']:+.5f} (Nov18={n18:+.5f}) dF1={sv['d_dqf1']:+.5f} "
                    f"dFnat={sv['d_fnat']:+.4f} dPrec={sv['d_fnat_prec']:+.4f} dIR={sv['d_irmsd']:+.4f} "
                    f"BB30={sv['bb30']} CB36={sv['cb36']} dCN133={sv['d_cn_133']:+.5f} dCDR3={c3:+.4f} dSh06={s06:+.4f} g={sv['gates']}",
                    flush=True,
                )

    atomic_json(out_json, report)
    print(f"SAVED -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
