#!/usr/bin/env python3
"""Single-pass Blind Evaluation on Official Locked Test(519) (5,190 decoys) for AllostericEquiRefiner vs FR-D2.

Computes:
  - K=1 per-decoy refinement across all 5,190 decoys (complex-macro average over 519 complexes)
  - K=10 end-to-end QA-B Top-1 -> Refiner
  - Subsets: All(519), Non-Near-Dup(427), SeenAg(261), NovelAg(258), VHH, VH+VL
  - Regional structural improvements: CDR-H3, All-CDR, Ab Framework, Ag Epitope, and shells (<6, 6-10, 10-16, >16 A)
  - Paired 2,000-bootstrap 95% CIs and two-sided p-values vs Input AND directly vs FR-D2
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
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

from dhn_jit.geometry.se3 import apply_se3, build_gt_interface_mask, build_virtual_cb, kabsch_transform  # noqa: E402
from dhn_jit.models.allosteric_equi_refiner import AllostericEquiRefiner  # noqa: E402
from dhn_jit.models.equiqa_ranker import EquiQARanker  # noqa: E402
from dhn_jit.models.force_equiframe_refiner import ForceEquiRefiner  # noqa: E402
from dhn_jit.training.recovery import atomic_json  # noqa: E402
from eval_allosteric_val_suites import (  # noqa: E402
    _clash_and_contact_stats,
    _cn_rmse_133,
    compute_regional_rmsd_stats,
    hierarchical_geodesic_interp,
    select_row_action,
)
from eval_locked_test import _parse_test_complex  # noqa: E402
from eval_metrics_v2 import (  # noqa: E402
    K_IFACE,
    PHYSICAL_AVG_KEYS,
    compute_single_metrics,
    eval_anti_goodhart_gates,
    paired_bootstrap_summary,
    summarize_eval_rows,
)
from extract_mpnn_cache import build_chain_and_res_idx  # noqa: E402
from extract_mpnn_force_cache import _load_mpnn, extract_gt_free_physics_and_forces_chunk  # noqa: E402
from extract_synth_neg_cache import _extract_hv_ln  # noqa: E402


@torch.no_grad()
def compute_extended_regional_stats(
    pred: torch.Tensor,
    x0: torch.Tensor,
    gt: torch.Tensor,
    gm: torch.Tensor,
    ct: torch.Tensor,
    cdr: torch.Tensor,
    cids: Sequence[str],
    gt_if: torch.Tensor,
) -> Dict[str, float]:
    """Compute regional RMSD deltas across CDR-H3, all-CDR, epitope, framework, and 4 radial distance shells."""
    out = compute_regional_rmsd_stats(pred, x0, gt, gm, ct, cdr, cids, gt_if)
    # Add explicit Antibody Framework internal RMSD
    ab_fr = ((ct == 0) & (~cdr) & (~gt_if) & gm).unsqueeze(0)
    if ab_fr.sum() < 5:
        ab_fr = ((ct == 0) & gm).unsqueeze(0)
    fw_m = (ct == 0) & (~cdr) & gm
    if int(fw_m.sum().item()) >= 3:
        R0, t0 = kabsch_transform(x0[None, :, 1, :], gt[None, :, 1, :], mask=ab_fr)
        Rp, tp = kabsch_transform(pred[None, :, 1, :], gt[None, :, 1, :], mask=ab_fr)
        d0 = apply_se3(x0.unsqueeze(0), R0, t0)[0, fw_m, 1] - gt[fw_m, 1]
        dp = apply_se3(pred.unsqueeze(0), Rp, tp)[0, fw_m, 1] - gt[fw_m, 1]
        out["in_fw_int"] = float(d0.square().sum(-1).mean().sqrt().item())
        out["out_fw_int"] = float(dp.square().sum(-1).mean().sqrt().item())
    return out


def _detect_is_vhh(ct: torch.Tensor, cids: Sequence[str]) -> bool:
    ab_chains = {cids[i] for i in range(len(cids)) if int(ct[i].item()) == 0}
    return len(ab_chains) == 1


def _worker(
    gpu_id: int,
    rank_idx: int,
    n_workers: int,
    fr_specs_json: str,
    qa_ckpt_path: str,
    prep_dir_str: str,
    tmp_path_str: str,
    q: Any,
) -> None:
    try:
        t0 = time.time()
        prep_dir = Path(prep_dir_str)
        fr_specs: List[Tuple[str, str]] = json.loads(fr_specs_json)

        man_rows = json.loads((prep_dir / "manifest_test_LOCKED.json").read_text())
        by_ck: Dict[str, List[Dict[str, Any]]] = {}
        for r in man_rows:
            by_ck.setdefault(r["complex_key"], []).append(r)
        all_cks = sorted(by_ck.keys())
        my_cks = all_cks[rank_idx::n_workers]

        my_cpx: List[Tuple[str, List[Dict[str, Any]]]] = []
        for ck in my_cks:
            ck_out, items, err = _parse_test_complex((ck, by_ck[ck]))
            if err is not None:
                raise RuntimeError(f"Failed parsing {ck}: {err}")
            my_cpx.append((ck_out, sorted(items, key=lambda x: x["id"])))

        torch.cuda.set_device(gpu_id)
        dev = torch.device(f"cuda:{gpu_id}")
        mpnn, pmu = _load_mpnn(prep_dir / "proteinmpnn_v48_020", dev)

        qa_ck = torch.load(qa_ckpt_path, map_location="cpu", weights_only=False)
        qa_model = EquiQARanker(**qa_ck["model_cfg"]).to(dev).eval()
        qa_model.load_state_dict(qa_ck["ema_state"], strict=True)
        qa_use_hv = bool(qa_ck["model_cfg"].get("use_mpnn_hv", False))

        models: Dict[str, Tuple[Any, bool]] = {}
        for name, ckpath in fr_specs:
            ck = torch.load(ckpath, map_location="cpu", weights_only=False)
            is_allo = ("arch_mode" in ck) or ("arch_mode" in ck.get("model_cfg", {}))
            m = AllostericEquiRefiner(**ck["model_cfg"]).to(dev).eval() if is_allo else ForceEquiRefiner(**ck["model_cfg"]).to(dev).eval()
            m.load_state_dict(ck["ema_state"], strict=True)
            models[name] = (m, is_allo)

        test_ff = torch.load(prep_dir / "mpnn_force_cache/force_test.pt", map_location="cpu", weights_only=False)["records"]
        test_hv = torch.load(prep_dir / "mpnn_v48_020_cache/mpnn_test.pt", map_location="cpu", weights_only=False)["records"] if qa_use_hv else None

        complex_results: List[Dict[str, Any]] = []
        parity_done: Dict[str, bool] = {}

        with torch.no_grad():
            for ci, (ck, items) in enumerate(my_cpx):
                K = len(items)
                L = int(items[0]["num_residues"])
                cids = items[0]["chain_ids"]
                ct1 = torch.as_tensor(items[0]["chain_type"]).long().unsqueeze(0).to(dev)
                aa1 = torch.as_tensor(items[0]["aatype"]).long().unsqueeze(0).to(dev)
                cdr1 = torch.as_tensor(items[0]["cdr_mask"]).bool().unsqueeze(0).to(dev)
                vd1 = torch.ones((1, L), dtype=torch.bool, device=dev)
                gt1 = torch.as_tensor(items[0]["gt"]).float().unsqueeze(0).to(dev)
                gm1 = torch.as_tensor(items[0]["gt_mask"]).bool().unsqueeze(0).to(dev)
                gt_if = build_gt_interface_mask(gt1, ct1, gm1, cutoff=K_IFACE)[0].bool() & gm1[0]
                ce1, ri1 = build_chain_and_res_idx(cids)
                ce1 = ce1.to(dev).unsqueeze(0)
                ri1 = ri1.to(dev).unsqueeze(0)

                x0_all = torch.stack([torch.as_tensor(it["decoys"][0]).float() for it in items], dim=0).to(dev)
                pb_all = torch.stack([torch.as_tensor(it["peptide_bond_mask"]).bool() for it in items], dim=0).to(dev) if L > 1 else torch.zeros((K, 0), dtype=torch.bool, device=dev)
                ff0_all = torch.stack([test_ff[it["id"]].float() for it in items], dim=0).to(dev)
                hv0_all = torch.stack([test_hv[it["id"]][:, :128] for it in items], dim=0).to(dev) if test_hv is not None else None

                # Deterministic blinded permutation for QA-B ranking
                rng_shuf = random.Random(20261205 + hash(ck) % 1000000)
                perm = list(range(K))
                rng_shuf.shuffle(perm)
                perm_t = torch.tensor(perm, dtype=torch.long, device=dev)
                q0_shuf = []
                for start in range(0, K, 5):
                    sl = perm_t[start : start + 5]
                    ks = sl.shape[0]
                    sc_s = qa_model(
                        x0_all[sl], ff0_all[sl],
                        aa1.expand(ks, L), ct1.expand(ks, L), cdr1.expand(ks, L), vd1.expand(ks, L),
                        pb_all[sl], mpnn_hv=(hv0_all[sl] if hv0_all is not None else None), group_shape=(ks, 1),
                    )["score"].tolist()
                    q0_shuf.extend(sc_s)
                ties_cpx = int(len(set(round(s, 9) for s in q0_shuf)) < len(q0_shuf))
                q0_orig = [0.0] * K
                for pos, oi in enumerate(perm):
                    q0_orig[oi] = float(q0_shuf[pos])

                def _batch_force_fn(xc: torch.Tensor) -> torch.Tensor:
                    res = extract_gt_free_physics_and_forces_chunk(xc, ct1[0], aa1[0], cids, vd1[0], mpnn, pmu)
                    return torch.cat([res["scalars"], res["f_cpx_loc"], res["f_dlb_loc"], res["f_clash_loc"], res["clash_stats"]], dim=-1).float()

                # Precompute input metrics & stats once per frame
                m_in_list = []
                st0_list = []
                cn0_list = []
                for k_i in range(K):
                    m_in_list.append(compute_single_metrics(x0_all[k_i], gt1[0], gm1[0], gt_if, pb_all[k_i], ct1[0], cids, aatype=aa1[0]))
                    st0_list.append(_clash_and_contact_stats(x0_all[k_i], ff0_all[k_i], ct1[0], vd1[0], aa1[0]))
                    cn0_list.append(_cn_rmse_133(x0_all[k_i], pb_all[k_i]))

                arms_frames: Dict[str, List[Dict[str, Any]]] = {n: [] for n, _ in fr_specs}

                for arm_name, (m_fr, is_allo) in models.items():
                    pred_chunks = []
                    recs_last_list = []
                    for start in range(0, K, 5):
                        sl = slice(start, min(K, start + 5))
                        ks = sl.stop - sl.start
                        fine_s = (build_gt_interface_mask(x0_all[sl], ct1.expand(ks, L), vd1.expand(ks, L), cutoff=10.0) | (cdr1 & vd1).expand(ks, L)) & vd1.expand(ks, L)
                        if is_allo:
                            p_chunk, recs_s = m_fr(
                                x0_all[sl], aa1.expand(ks, L), ct1.expand(ks, L), cdr1.expand(ks, L),
                                fine_s, vd1.expand(ks, L), pb_all[sl], _batch_force_fn, ff0_all[sl],
                                chain_ids=[cids] * ks,
                            )
                        else:
                            p_chunk, recs_s = m_fr(
                                x0_all[sl], aa1.expand(ks, L), ct1.expand(ks, L), cdr1.expand(ks, L),
                                fine_s, vd1.expand(ks, L), pb_all[sl], _batch_force_fn, ff0_all[sl],
                            )
                        if (not parity_done.get(arm_name, False)) and rank_idx == 0:
                            if is_allo:
                                p_b1, _ = m_fr(x0_all[0:1], aa1, ct1, cdr1, fine_s[0:1], vd1, pb_all[0:1], _batch_force_fn, ff0_all[0:1], chain_ids=[cids])
                            else:
                                p_b1, _ = m_fr(x0_all[0:1], aa1, ct1, cdr1, fine_s[0:1], vd1, pb_all[0:1], _batch_force_fn, ff0_all[0:1])
                            perr = float((p_chunk[0] - p_b1[0]).abs().max().item())
                            print(f"[{arm_name} B=5 vs B=1 parity on {ck}] max_err={perr:.2e} A", flush=True)
                            assert perr < 2e-3, f"Parity error for {arm_name}: {perr}"
                            parity_done[arm_name] = True
                        pred_chunks.append(p_chunk)
                        recs_last_list.append(recs_s[-1] if (is_allo and recs_s) else {})

                    pred1_all = torch.cat(pred_chunks, dim=0)
                    # Hierarchical geodesic interpolation for g=0.5, 0.25
                    x05_list, x025_list = [], []
                    for k_i in range(K):
                        ri_k = recs_last_list[k_i // 5]
                        x05_list.append(hierarchical_geodesic_interp(x0_all[k_i : k_i + 1], pred1_all[k_i : k_i + 1], ri_k, pb_all[k_i : k_i + 1], vd1, ct1, cdr1, cids, 0.5)[0])
                        x025_list.append(hierarchical_geodesic_interp(x0_all[k_i : k_i + 1], pred1_all[k_i : k_i + 1], ri_k, pb_all[k_i : k_i + 1], vd1, ct1, cdr1, cids, 0.25)[0])
                    x05_all = torch.stack(x05_list, dim=0)
                    x025_all = torch.stack(x025_list, dim=0)

                    # Compute forces & QA-B scores for g=1.0, 0.5, 0.25 in batched chunks of 5
                    cand_stacks = [x0_all, pred1_all, x05_all, x025_all]
                    ff_stacks: List[torch.Tensor] = [ff0_all]
                    q_stacks: List[List[float]] = [q0_orig]
                    for g_idx in (1, 2, 3):
                        xc_all = cand_stacks[g_idx]
                        ff_list_g = []
                        q_list_g = []
                        for start in range(0, K, 5):
                            sl = slice(start, min(K, start + 5))
                            ks = sl.stop - sl.start
                            ff_c = _batch_force_fn(xc_all[sl])
                            hv_c = _extract_hv_ln(mpnn, pmu, xc_all[sl], aa1.expand(ks, L), ce1.expand(ks, L), ri1.expand(ks, L), vd1.expand(ks, L)) if qa_use_hv else None
                            sc_c = qa_model(
                                xc_all[sl], ff_c,
                                aa1.expand(ks, L), ct1.expand(ks, L), cdr1.expand(ks, L), vd1.expand(ks, L),
                                pb_all[sl], mpnn_hv=hv_c, group_shape=(ks, 1),
                            )["score"].tolist()
                            ff_list_g.append(ff_c)
                            q_list_g.extend(sc_c)
                        ff_stacks.append(torch.cat(ff_list_g, dim=0))
                        q_stacks.append(q_list_g)

                    for k_i in range(K):
                        st0 = st0_list[k_i]
                        cn0 = cn0_list[k_i]
                        cand_info: Dict[str, Any] = {}
                        for gi, gval in enumerate([0.0, 1.0, 0.5, 0.25]):
                            if gi == 0:
                                mg = m_in_list[k_i]; stg = st0; cng = cn0; reg = {}
                            else:
                                xg = cand_stacks[gi][k_i]
                                mg = compute_single_metrics(xg, gt1[0], gm1[0], gt_if, pb_all[k_i], ct1[0], cids, aatype=aa1[0])
                                stg = _clash_and_contact_stats(xg, ff_stacks[gi][k_i], ct1[0], vd1[0], aa1[0])
                                cng = _cn_rmse_133(xg, pb_all[k_i])
                                reg = compute_extended_regional_stats(xg, x0_all[k_i], gt1[0], gm1[0], ct1[0], cdr1[0], cids, gt_if)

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
                                "q": float(q_stacks[gi][k_i]),
                                "dq": float(q_stacks[gi][k_i] - q0_orig[k_i]),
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
                        arms_frames[arm_name].append({
                            "id": items[k_i]["id"],
                            "q_score": q0_orig[k_i],
                            "st0": st0,
                            "cn0": cn0,
                            "input": m_in_list[k_i],
                            "cands": cand_info,
                        })

                complex_results.append({
                    "complex_key": ck,
                    "pdb_id": items[0]["pdb_id"],
                    "folder": items[0]["folder"],
                    "n_res": L,
                    "is_vhh": _detect_is_vhh(ct1[0], cids),
                    "ties": ties_cpx,
                    "shuf_perm": perm,
                    "shuf_scores": q0_shuf,
                    "arms": arms_frames,
                })

                if (ci + 1) % 20 == 0 or (ci + 1) == len(my_cpx):
                    print(f"[GPU {gpu_id}] {ci+1}/{len(my_cpx)} Locked Test complexes ({time.time()-t0:.1f}s)", flush=True)

        torch.save(complex_results, tmp_path_str)
        q.put((gpu_id, tmp_path_str, None))
    except Exception:
        import traceback
        q.put((gpu_id, None, traceback.format_exc()))


def _agg_ms(ms: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(1, len(ms))
    cn_n = sum(m["cn_n"] for m in ms)
    sse_gt = sum(m["cn_sse_gt"] for m in ms)
    sse_133 = sum(m["cn_sse_133"] for m in ms)
    out = {k: sum(m[k] for m in ms) / n for k in PHYSICAL_AVG_KEYS}
    out["gt_d_com_iface"] = sum(m["gt_d_com_iface"] for m in ms) / n
    out["cn_n"] = cn_n
    out["cn_sse_gt"] = sse_gt
    out["cn_sse_133"] = sse_133
    out["cn_rmse_gt"] = math.sqrt(sse_gt / max(1, cn_n))
    out["cn_rmse133"] = math.sqrt(sse_133 / max(1, cn_n))
    return out


def _macro_blocks(blocks: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(1, len(blocks))
    cn_n = sum(b["cn_n"] for b in blocks)
    sse_gt = sum(b["cn_sse_gt"] for b in blocks)
    sse_133 = sum(b["cn_sse_133"] for b in blocks)
    out = {k: sum(b[k] for b in blocks) / n for k in PHYSICAL_AVG_KEYS}
    out["gt_d_com_iface"] = sum(b["gt_d_com_iface"] for b in blocks) / n
    out["cn_n"] = cn_n
    out["cn_rmse_gt"] = math.sqrt(sse_gt / max(1, cn_n))
    out["cn_rmse133"] = math.sqrt(sse_133 / max(1, cn_n))
    return out


def _summarize_arm_subset(
    complexes: List[Dict[str, Any]],
    arm_name: str,
    policy: str,
    tau_clash: float,
    tau_clean: float,
    n_boot: int = 2000,
    ref_k1_blocks: Optional[List[Dict[str, Any]]] = None,
    ref_k10_blocks: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    nc = len(complexes)
    if nc == 0:
        return {"n_complexes": 0}, [], []

    k1_rows = []
    k1_blocks = []
    k1_in_blocks = []
    k10_out_blocks = []
    k10_qa_blocks = []
    k10_m10_blocks = []
    reg_acc: Dict[str, List[float]] = {}
    reg_k10_acc: Dict[str, List[float]] = {}
    gamma_cnt = {"0.0": 0, "0.25": 0, "0.5": 0, "1.0": 0}

    for c in complexes:
        frs = c["arms"][arm_name]
        # QA-B Top-1 index strictly on shuffled order
        perm = c["shuf_perm"]
        sc = c["shuf_scores"]
        top1_i = perm[max(range(len(perm)), key=lambda j: sc[j])]

        c_out_ms = []
        c_in_ms = []
        c_reg_in: Dict[str, List[float]] = {}
        c_reg_out: Dict[str, List[float]] = {}
        for fi, fr in enumerate(frs):
            g = select_row_action(fr, policy, tau_clash, tau_clean)
            gamma_cnt[g] += 1
            out_m = fr["cands"][g]["metrics"]
            in_m = fr["input"]
            c_out_ms.append(out_m)
            c_in_ms.append(in_m)
            k1_rows.append({
                "id": fr["id"], "complex_key": c["complex_key"],
                "pdb_id": c["pdb_id"], "folder": c["folder"], "n_res": c["n_res"],
                "input": in_m, "out": out_m, "out_fix": out_m,
            })
            reg_src = fr["cands"][g]["regional"] if g != "0.0" else fr["cands"]["1.0"]["regional"]
            for rk, rv in reg_src.items():
                if rk.startswith("in_"):
                    base = rk[3:]
                    vo = rv if g == "0.0" else reg_src["out_" + base]
                    c_reg_in.setdefault(base, []).append(rv)
                    c_reg_out.setdefault(base, []).append(vo)
                    if fi == top1_i:
                        reg_k10_acc.setdefault("in_" + base, []).append(rv)
                        reg_k10_acc.setdefault("out_" + base, []).append(vo)
            if fi == top1_i:
                k10_out_blocks.append(_agg_ms([out_m]))
                k10_qa_blocks.append(_agg_ms([in_m]))

        k1_blocks.append(_agg_ms(c_out_ms))
        k1_in_blocks.append(_agg_ms(c_in_ms))
        k10_m10_blocks.append(_agg_ms(c_in_ms))
        for base in c_reg_in:
            reg_acc.setdefault("in_" + base, []).append(sum(c_reg_in[base]) / len(c_reg_in[base]))
            reg_acc.setdefault("out_" + base, []).append(sum(c_reg_out[base]) / len(c_reg_out[base]))

    summ_k1 = summarize_eval_rows(k1_rows, n_boot=n_boot)
    gates_k1 = eval_anti_goodhart_gates(summ_k1)
    cm_clean = {k: v for k, v in summ_k1["complex_macro"].items() if k not in ("out_fix", "paired_fix")}

    k10_macro = _macro_blocks(k10_out_blocks)
    k10_qa_macro = _macro_blocks(k10_qa_blocks)
    k10_m10_macro = _macro_blocks(k10_m10_blocks)

    def _paired_dict(bl_a, bl_b):
        return {
            k: paired_bootstrap_summary([s * (bl_a[i][k] - bl_b[i][k]) for i in range(nc)], n_boot=n_boot)
            for k, s in [("dockq", 1.0), ("dockq_f1", 1.0), ("irmsd", -1.0), ("lrmsd", -1.0), ("fnat", 1.0), ("fnat_precision", 1.0), ("bb_clash_30", -1.0)]
        }

    def _reg_summ(acc: Dict[str, List[float]]) -> Dict[str, Any]:
        out_r = {}
        for rk in sorted(acc.keys()):
            if rk.startswith("in_"):
                base = rk[3:]
                vi = sum(acc[rk]) / len(acc[rk])
                vo = sum(acc["out_" + base]) / len(acc["out_" + base])
                deltas = [acc["out_" + base][i] - acc[rk][i] for i in range(len(acc[rk]))]
                bt = paired_bootstrap_summary([-d for d in deltas], n_boot=min(1000, n_boot))
                out_r[base] = {
                    "n": len(deltas),
                    "in": round(vi, 4),
                    "out": round(vo, 4),
                    "delta": round(vo - vi, 5),
                    "p_value": bt.get("p_value_norm"),
                }
        return out_r

    res: Dict[str, Any] = {
        "n_complexes": nc,
        "n_frames": len(k1_rows),
        "gammas": gamma_cnt,
        "k1": {
            "complex_macro": cm_clean,
            "paired_vs_input": summ_k1["complex_macro"]["paired_out"],
            "gates": gates_k1,
            "regional_complex_macro": _reg_summ(reg_acc),
        },
        "k10": {
            "mean_of_10": k10_m10_macro,
            "qa_top1": k10_qa_macro,
            "unified_top1": k10_macro,
            "paired_vs_mean10": _paired_dict(k10_out_blocks, k10_m10_blocks),
            "paired_vs_qa_top1": _paired_dict(k10_out_blocks, k10_qa_blocks),
            "gates_vs_qa_top1": eval_anti_goodhart_gates({"complex_macro": {"input": k10_qa_macro, "out": k10_macro}}),
            "regional_top1": _reg_summ(reg_k10_acc),
        },
    }
    if ref_k1_blocks is not None and len(ref_k1_blocks) == nc:
        res["k1"]["paired_vs_fr_d2"] = _paired_dict(k1_blocks, ref_k1_blocks)
    if ref_k10_blocks is not None and len(ref_k10_blocks) == nc:
        res["k10"]["paired_vs_fr_d2"] = _paired_dict(k10_out_blocks, ref_k10_blocks)
    return res, k1_blocks, k10_out_blocks


def main() -> None:
    """CLI entry point for locked Test(519) blind refinement and regional shell evaluation."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--fr-specs", required=True, help="Comma-separated name:ckpt_path pairs (put FR-D2 first for paired comparisons)")
    ap.add_argument("--policies", required=True, help="JSON dict mapping arm_name -> {policy, tau_clash, tau_clean}")
    ap.add_argument("--qa-ckpt", default=str(CODE_ROOT / "runs/force_equi_qa_20261205/qa_b/checkpoints/best.pt"))
    ap.add_argument("--prep-dir", default=str(CODE_ROOT / "runs/arm_c_jit_fape_official_20261203/data_prep"))
    ap.add_argument("--gpus", default="0,2,3,4,5")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--from-cache", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    fr_specs = [(tok.split(":", 1)[0].strip(), tok.split(":", 1)[1].strip()) for tok in args.fr_specs.split(",") if ":" in tok]
    pol_map: Dict[str, Dict[str, Any]] = json.loads(args.policies)
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    prep_dir = Path(args.prep_dir)
    raw_cache_p = out_json.parent / "_raw_allosteric_test519_cache.pt"

    if args.from_cache and raw_cache_p.exists():
        all_cpx = torch.load(raw_cache_p, map_location="cpu", weights_only=False)
        print(f"Loaded raw test cache ({len(all_cpx)} complexes) -> {raw_cache_p}", flush=True)
    else:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = []
        for k, gid in enumerate(gpus):
            tmp_p = str(out_json.parent / f"_tmp_allo_test_g{gid}.pt")
            p = ctx.Process(target=_worker, args=(gid, k, len(gpus), json.dumps(fr_specs), args.qa_ckpt, str(prep_dir), tmp_p, q))
            p.start()
            procs.append(p)
        all_cpx: List[Dict[str, Any]] = []
        for _ in gpus:
            gid, tp, err = q.get()
            if err is not None:
                for pp in procs:
                    pp.terminate()
                raise RuntimeError(f"Worker GPU {gid} failed:\n{err}")
            all_cpx.extend(torch.load(tp, map_location="cpu", weights_only=False))
            Path(tp).unlink(missing_ok=True)
        for pp in procs:
            pp.join()
        all_cpx.sort(key=lambda x: x["complex_key"])
        torch.save(all_cpx, raw_cache_p)
        print(f"Saved raw test cache ({len(all_cpx)} complexes) -> {raw_cache_p}", flush=True)

    assert len(all_cpx) == 519, f"Expected 519 complexes, got {len(all_cpx)}"
    assert sum(c["ties"] for c in all_cpx) == 0, "Score ties detected!"

    leak = json.loads((prep_dir / "leakage_audit.json").read_text())
    test_leak = {x["complex_key"]: x for x in leak["test_per_complex"]}
    subsets = {
        "all_519": all_cpx,
        "non_near_dup_427": [c for c in all_cpx if not test_leak[c["complex_key"]].get("is_near_dup_90", False)],
        "seen_ag_261": [c for c in all_cpx if test_leak[c["complex_key"]].get("is_ag_dup_90", False)],
        "novel_ag_258": [c for c in all_cpx if not test_leak[c["complex_key"]].get("is_ag_dup_90", False)],
        "vhh": [c for c in all_cpx if c["is_vhh"]],
        "vh_vl": [c for c in all_cpx if not c["is_vhh"]],
    }

    report: Dict[str, Any] = {
        "fr_specs": dict(fr_specs),
        "policies": pol_map,
        "elapsed_sec": time.time() - t_all,
        "arms": {},
    }
    ref_blocks_by_sub: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = {}

    for arm_name, _ in fr_specs:
        pcfg = pol_map[arm_name]
        pol_list = [pcfg]
        # Always also record raw_1.0, guard_v2, and gated_v3 (when not locked) for transparency
        extra_pols = []
        for ep, tc_e, tn_e in (("raw_1.0", 0.0, 0.03), ("guard_v2", 0.0, 0.03), ("gated_v3", 0.0, 0.05)):
            if ep != pcfg["policy"]:
                extra_pols.append({"policy": ep, "tau_clash": tc_e, "tau_clean": tn_e})

        arm_out: Dict[str, Any] = {"locked_policy": pcfg, "subsets": {}, "aux_policies_all519": {}}
        for sname, sub in subsets.items():
            rk1, rk10 = ref_blocks_by_sub.get(sname, (None, None))
            nb = 2000 if sname in ("all_519", "non_near_dup_427", "novel_ag_258") else 1000
            res_s, bk1, bk10 = _summarize_arm_subset(
                sub, arm_name, pcfg["policy"], float(pcfg.get("tau_clash", 0.0)), float(pcfg.get("tau_clean", 0.03)),
                n_boot=nb, ref_k1_blocks=rk1, ref_k10_blocks=rk10,
            )
            arm_out["subsets"][sname] = res_s
            if arm_name == "FR-D2":
                ref_blocks_by_sub[sname] = (bk1, bk10)

        for ep in extra_pols:
            rk1, rk10 = ref_blocks_by_sub.get("all_519", (None, None))
            res_e, _, _ = _summarize_arm_subset(
                subsets["all_519"], arm_name, ep["policy"], ep["tau_clash"], ep["tau_clean"],
                n_boot=1000, ref_k1_blocks=(rk1 if arm_name != "FR-D2" else None), ref_k10_blocks=(rk10 if arm_name != "FR-D2" else None),
            )
            arm_out["aux_policies_all519"][ep["policy"]] = res_e

        report["arms"][arm_name] = arm_out

        print(f"\n=== LOCKED TEST(519) :: {arm_name} ({pcfg}) ===", flush=True)
        for sname in ("all_519", "non_near_dup_427", "novel_ag_258", "vhh", "vh_vl"):
            sr = arm_out["subsets"][sname]
            if sr.get("n_complexes", 0) == 0:
                continue
            cm = sr["k1"]["complex_macro"]
            inp, out = cm["input"], cm["out"]
            p_in = sr["k1"]["paired_vs_input"]["dockq"].get("p_value_norm", 1.0)
            vs_d2 = ""
            if "paired_vs_fr_d2" in sr["k1"]:
                d2p = sr["k1"]["paired_vs_fr_d2"]["dockq"]
                vs_d2 = f" vsD2={d2p['mean']:+.5f}(p={d2p.get('p_value_norm',1):.2e})"
            reg = sr["k1"]["regional_complex_macro"]
            c3 = reg.get("cdr3_in_abfr", {}).get("delta", 0.0)
            s06 = reg.get("shell_0_6A_int", {}).get("delta", 0.0)
            print(
                f"  [{sname:16s} N={sr['n_complexes']:3d}] K1 Dq={out['dockq']:.4f}({out['dockq']-inp['dockq']:+.4f}, p={p_in:.2e}){vs_d2} "
                f"DqF1={out['dockq_f1']:.4f}({out['dockq_f1']-inp['dockq_f1']:+.4f}) "
                f"iR={out['irmsd']:.4f}({out['irmsd']-inp['irmsd']:+.4f}) LR={out['lrmsd']:.4f}({out['lrmsd']-inp['lrmsd']:+.4f}) "
                f"BB30={out['bb_clash_30']:.3f}({inp['bb_clash_30']:.3f}) dCN={out['cn_rmse133']-inp['cn_rmse133']:+.5f} "
                f"dCDR3={c3:+.4f} dSh06={s06:+.4f} g={sr['k1']['gates']['n_gates']}/4",
                flush=True,
            )
            k10 = sr["k10"]
            u1, q1 = k10["unified_top1"], k10["qa_top1"]
            p10 = k10["paired_vs_qa_top1"]["dockq"].get("p_value_norm", 1.0)
            print(
                f"    K10 QA->Ref: Dq={u1['dockq']:.4f} (vsQA {u1['dockq']-q1['dockq']:+.4f}, p={p10:.2e}) "
                f"DqF1={u1['dockq_f1']:.4f} iR={u1['irmsd']:.4f} BB30={u1['bb_clash_30']:.3f} g={k10['gates_vs_qa_top1']['n_gates']}/4",
                flush=True,
            )

    atomic_json(out_json, report)
    print(f"SAVED -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
