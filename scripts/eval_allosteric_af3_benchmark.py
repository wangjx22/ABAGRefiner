#!/usr/bin/env python3
"""Single-pass Blind Evaluation on Deduplicated External AlphaFold 3 Benchmark (AF3-Dedup-430, 2,150 models).

Compares locked AllostericEquiRefiner champion against Input and FR-D2 across:
  - K=1 All-5 (2,150 models, 430 complexes macro), K=1 AF3 PlatTop-1 -> Refiner, K=5 QA-B Top-1 -> Refiner
  - Subsets: AF3-Dedup-430, StrictDisjoint-351, NonNearDup-392, NovelAg-291, VHH-41, VH+VL-389
  - CAPRI quality strata: Incorrect (<0.23), Acceptable (0.23-0.49), Medium (0.49-0.80), High (>=0.80)
  - Regional RMSDs: CDR-H3, All-CDR, Ab Framework, Ag Epitope, and shells (<6, 6-10, 10-16, >16 A)
  - Paired 2,000-bootstrap 95% CIs and two-sided p-values vs Input AND directly vs FR-D2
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

from dhn_jit.geometry.se3 import build_gt_interface_mask  # noqa: E402
from dhn_jit.models.allosteric_equi_refiner import AllostericEquiRefiner  # noqa: E402
from dhn_jit.models.equiqa_ranker import EquiQARanker  # noqa: E402
from dhn_jit.models.force_equiframe_refiner import ForceEquiRefiner  # noqa: E402
from dhn_jit.training.recovery import atomic_json  # noqa: E402
from eval_af3_external_benchmark import _decode_record, compute_or_load_seq_leakage, run_gate_af3_0  # noqa: E402
from eval_allosteric_locked_test import _agg_ms, _macro_blocks, compute_extended_regional_stats  # noqa: E402
from eval_allosteric_val_suites import (  # noqa: E402
    _clash_and_contact_stats,
    _cn_rmse_133,
    hierarchical_geodesic_interp,
    select_row_action,
)
from eval_metrics_v2 import (  # noqa: E402
    K_IFACE,
    compute_single_metrics,
    eval_anti_goodhart_gates,
    paired_bootstrap_summary,
    summarize_eval_rows,
)
from extract_mpnn_cache import build_chain_and_res_idx  # noqa: E402
from extract_mpnn_force_cache import _load_mpnn, extract_gt_free_physics_and_forces_chunk  # noqa: E402
from extract_synth_neg_cache import _extract_hv_ln  # noqa: E402


def _worker(
    gpu_id: int,
    rank_idx: int,
    n_workers: int,
    bundle_path_str: str,
    fr_specs_json: str,
    qa_ckpt_path: str,
    prep_dir_str: str,
    tmp_path_str: str,
    q: Any,
) -> None:
    try:
        t0 = time.time()
        with gzip.open(bundle_path_str, "rb") as gz:
            bundle = pickle.load(gz)
        all_recs = sorted(bundle["records"], key=lambda r: r["source_record_id"])
        # Exclude in_val68 strictly (AF3-Dedup-430)
        eval_recs = [r for r in all_recs if not r.get("in_val68", False)]
        my_recs = eval_recs[rank_idx::n_workers]

        torch.cuda.set_device(gpu_id)
        dev = torch.device(f"cuda:{gpu_id}")
        mpnn, pmu = _load_mpnn(Path(prep_dir_str) / "proteinmpnn_v48_020", dev)

        qa_ck = torch.load(qa_ckpt_path, map_location="cpu", weights_only=False)
        qa_model = EquiQARanker(**qa_ck["model_cfg"]).to(dev).eval()
        qa_model.load_state_dict(qa_ck["ema_state"], strict=True)
        qa_use_hv = bool(qa_ck["model_cfg"].get("use_mpnn_hv", False))

        fr_specs: List[Tuple[str, str]] = json.loads(fr_specs_json)
        models: Dict[str, Tuple[Any, bool]] = {}
        for name, ckpath in fr_specs:
            ck = torch.load(ckpath, map_location="cpu", weights_only=False)
            is_allo = ("arch_mode" in ck) or ("arch_mode" in ck.get("model_cfg", {}))
            m = AllostericEquiRefiner(**ck["model_cfg"]).to(dev).eval() if is_allo else ForceEquiRefiner(**ck["model_cfg"]).to(dev).eval()
            m.load_state_dict(ck["ema_state"], strict=True)
            models[name] = (m, is_allo)

        complex_results: List[Dict[str, Any]] = []
        parity_done: Dict[str, bool] = {}

        with torch.no_grad():
            for ci, rec in enumerate(my_recs):
                dec = _decode_record(rec)
                K = dec["x0_all"].shape[0]
                L = int(rec["num_residues"])
                cids = dec["cids"]
                ct1 = dec["ct"].unsqueeze(0).to(dev)
                aa1 = dec["aa"].unsqueeze(0).to(dev)
                cdr1 = dec["cdr"].unsqueeze(0).to(dev)
                vd1 = torch.ones((1, L), dtype=torch.bool, device=dev)
                gt1 = dec["gt"].unsqueeze(0).to(dev)
                gm1 = dec["gt_mask"].unsqueeze(0).to(dev)
                gt_if = build_gt_interface_mask(gt1, ct1, gm1, cutoff=K_IFACE)[0].bool() & gm1[0]
                ce1, ri1 = build_chain_and_res_idx(cids)
                ce1 = ce1.to(dev).unsqueeze(0)
                ri1 = ri1.to(dev).unsqueeze(0)

                x0_all = dec["x0_all"].to(dev)
                pb_all = dec["pb_all"].to(dev)

                def _batch_force_fn(xc: torch.Tensor) -> torch.Tensor:
                    res = extract_gt_free_physics_and_forces_chunk(xc, ct1[0], aa1[0], cids, vd1[0], mpnn, pmu)
                    return torch.cat([res["scalars"], res["f_cpx_loc"], res["f_dlb_loc"], res["f_clash_loc"], res["clash_stats"]], dim=-1).float()

                ff0_all = _batch_force_fn(x0_all)
                hv0_all = _extract_hv_ln(mpnn, pmu, x0_all, aa1.expand(K, L), ce1.expand(K, L), ri1.expand(K, L), vd1.expand(K, L)) if qa_use_hv else None

                rng_shuf = random.Random(20261205 + hash(rec["source_record_id"]) % 1000000)
                perm = list(range(K))
                rng_shuf.shuffle(perm)
                perm_t = torch.tensor(perm, dtype=torch.long, device=dev)
                sc_s = qa_model(
                    x0_all[perm_t], ff0_all[perm_t],
                    aa1.expand(K, L), ct1.expand(K, L), cdr1.expand(K, L), vd1.expand(K, L),
                    pb_all[perm_t], mpnn_hv=(hv0_all[perm_t] if hv0_all is not None else None), group_shape=(K, 1),
                )["score"].tolist()
                ties_cpx = int(len(set(round(s, 9) for s in sc_s)) < len(sc_s))
                q0_orig = [0.0] * K
                for pos, oi in enumerate(perm):
                    q0_orig[oi] = float(sc_s[pos])

                m_in_list, st0_list, cn0_list = [], [], []
                for k_i in range(K):
                    m_in_list.append(compute_single_metrics(x0_all[k_i], gt1[0], gm1[0], gt_if, pb_all[k_i], ct1[0], cids, aatype=aa1[0]))
                    st0_list.append(_clash_and_contact_stats(x0_all[k_i], ff0_all[k_i], ct1[0], vd1[0], aa1[0]))
                    cn0_list.append(_cn_rmse_133(x0_all[k_i], pb_all[k_i]))

                fine_all = (build_gt_interface_mask(x0_all, ct1.expand(K, L), vd1.expand(K, L), cutoff=10.0) | (cdr1 & vd1).expand(K, L)) & vd1.expand(K, L)
                arms_frames: Dict[str, List[Dict[str, Any]]] = {n: [] for n, _ in fr_specs}

                for arm_name, (m_fr, is_allo) in models.items():
                    if is_allo:
                        pred1_all, recs_s = m_fr(
                            x0_all, aa1.expand(K, L), ct1.expand(K, L), cdr1.expand(K, L),
                            fine_all, vd1.expand(K, L), pb_all, _batch_force_fn, ff0_all,
                            chain_ids=[cids] * K,
                        )
                    else:
                        pred1_all, recs_s = m_fr(
                            x0_all, aa1.expand(K, L), ct1.expand(K, L), cdr1.expand(K, L),
                            fine_all, vd1.expand(K, L), pb_all, _batch_force_fn, ff0_all,
                        )
                    if (not parity_done.get(arm_name, False)) and rank_idx == 0:
                        if is_allo:
                            p_b1, _ = m_fr(x0_all[0:1], aa1, ct1, cdr1, fine_all[0:1], vd1, pb_all[0:1], _batch_force_fn, ff0_all[0:1], chain_ids=[cids])
                        else:
                            p_b1, _ = m_fr(x0_all[0:1], aa1, ct1, cdr1, fine_all[0:1], vd1, pb_all[0:1], _batch_force_fn, ff0_all[0:1])
                        perr = float((pred1_all[0] - p_b1[0]).abs().max().item())
                        print(f"[{arm_name} AF3 B=5 vs B=1 parity on {rec['pdb_id']}] max_err={perr:.2e} A", flush=True)
                        assert perr < 2e-3, f"Parity error for {arm_name}: {perr}"
                        parity_done[arm_name] = True

                    rec_last = recs_s[-1] if (is_allo and recs_s) else {}
                    x05_all = torch.stack([hierarchical_geodesic_interp(x0_all[k_i : k_i + 1], pred1_all[k_i : k_i + 1], rec_last, pb_all[k_i : k_i + 1], vd1, ct1, cdr1, cids, 0.5)[0] for k_i in range(K)], dim=0)
                    x025_all = torch.stack([hierarchical_geodesic_interp(x0_all[k_i : k_i + 1], pred1_all[k_i : k_i + 1], rec_last, pb_all[k_i : k_i + 1], vd1, ct1, cdr1, cids, 0.25)[0] for k_i in range(K)], dim=0)

                    cand_stacks = [x0_all, pred1_all, x05_all, x025_all]
                    ff_stacks: List[torch.Tensor] = [ff0_all]
                    q_stacks: List[List[float]] = [q0_orig]
                    for g_idx in (1, 2, 3):
                        xc = cand_stacks[g_idx]
                        ff_c = _batch_force_fn(xc)
                        hv_c = _extract_hv_ln(mpnn, pmu, xc, aa1.expand(K, L), ce1.expand(K, L), ri1.expand(K, L), vd1.expand(K, L)) if qa_use_hv else None
                        sc_c = qa_model(
                            xc, ff_c,
                            aa1.expand(K, L), ct1.expand(K, L), cdr1.expand(K, L), vd1.expand(K, L),
                            pb_all, mpnn_hv=hv_c, group_shape=(K, 1),
                        )["score"].tolist()
                        ff_stacks.append(ff_c)
                        q_stacks.append(sc_c)

                    for k_i in range(K):
                        st0 = st0_list[k_i]; cn0 = cn0_list[k_i]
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
                            "sample": k_i,
                            "q_score": q0_orig[k_i],
                            "af3_meta": rec["sample_meta"][k_i],
                            "st0": st0,
                            "cn0": cn0,
                            "input": m_in_list[k_i],
                            "cands": cand_info,
                        })

                complex_results.append({
                    "source_record_id": rec["source_record_id"],
                    "pdb_id": rec["pdb_id"],
                    "batch": rec["batch"],
                    "ab_modality": rec["ab_modality"],
                    "in_roles_train1310": rec["in_roles_train1310"],
                    "in_test519": rec["in_test519"],
                    "n_res": L,
                    "ties": ties_cpx,
                    "shuf_perm": perm,
                    "shuf_scores": sc_s,
                    "arms": arms_frames,
                })

                if (ci + 1) % 25 == 0 or (ci + 1) == len(my_recs):
                    print(f"[GPU {gpu_id}] {ci+1}/{len(my_recs)} AF3-430 complexes ({time.time()-t0:.1f}s)", flush=True)

        torch.save(complex_results, tmp_path_str)
        q.put((gpu_id, tmp_path_str, None))
    except Exception:
        import traceback
        q.put((gpu_id, None, traceback.format_exc()))


def _summarize_af3_arm(
    complexes: List[Dict[str, Any]],
    arm_name: str,
    policy: str,
    tau_clash: float,
    tau_clean: float,
    n_boot: int = 2000,
    ref_blocks: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Tuple[Dict[str, Any], Dict[str, List[Dict[str, Any]]]]:
    nc = len(complexes)
    if nc == 0:
        return {"n_complexes": 0}, {}

    k1_rows_all, k1_rows_top = [], []
    bl_all_out, bl_all_in = [], []
    bl_plat_out, bl_plat_in = [], []
    bl_qa_out, bl_qa_in = [], []
    reg_all_acc: Dict[str, List[float]] = {}
    reg_plat_acc: Dict[str, List[float]] = {}
    gamma_cnt = {"0.0": 0, "0.25": 0, "0.5": 0, "1.0": 0}

    for c in complexes:
        frs = c["arms"][arm_name]
        perm = c["shuf_perm"]; sc = c["shuf_scores"]
        qa_i = perm[max(range(len(perm)), key=lambda j: sc[j])]
        plat_i = next(i for i, f in enumerate(frs) if f["af3_meta"]["is_platform_top"])

        c_out_ms, c_in_ms = [], []
        c_reg_in: Dict[str, List[float]] = {}
        c_reg_out: Dict[str, List[float]] = {}
        for fi, fr in enumerate(frs):
            g = select_row_action(fr, policy, tau_clash, tau_clean)
            gamma_cnt[g] += 1
            out_m = fr["cands"][g]["metrics"]
            in_m = fr["input"]
            c_out_ms.append(out_m); c_in_ms.append(in_m)
            row_d = {
                "id": f"{c['source_record_id']}__s{fr['sample']}",
                "complex_key": c["source_record_id"],
                "pdb_id": c["pdb_id"], "folder": c["batch"], "n_res": c["n_res"],
                "input": in_m, "out": out_m, "out_fix": out_m,
            }
            k1_rows_all.append(row_d)
            reg_src = fr["cands"][g]["regional"] if g != "0.0" else fr["cands"]["1.0"]["regional"]
            for rk, rv in reg_src.items():
                if rk.startswith("in_"):
                    base = rk[3:]
                    vo = rv if g == "0.0" else reg_src["out_" + base]
                    c_reg_in.setdefault(base, []).append(rv)
                    c_reg_out.setdefault(base, []).append(vo)
                    if fi == plat_i:
                        reg_plat_acc.setdefault("in_" + base, []).append(rv)
                        reg_plat_acc.setdefault("out_" + base, []).append(vo)
            if fi == plat_i:
                k1_rows_top.append(row_d)
                bl_plat_out.append(_agg_ms([out_m]))
                bl_plat_in.append(_agg_ms([in_m]))
            if fi == qa_i:
                bl_qa_out.append(_agg_ms([out_m]))
                bl_qa_in.append(_agg_ms([in_m]))

        bl_all_out.append(_agg_ms(c_out_ms))
        bl_all_in.append(_agg_ms(c_in_ms))
        for base in c_reg_in:
            reg_all_acc.setdefault("in_" + base, []).append(sum(c_reg_in[base]) / len(c_reg_in[base]))
            reg_all_acc.setdefault("out_" + base, []).append(sum(c_reg_out[base]) / len(c_reg_out[base]))

    def _paired(ba, bb):
        return {
            k: paired_bootstrap_summary([s * (ba[i][k] - bb[i][k]) for i in range(nc)], n_boot=n_boot)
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
                out_r[base] = {"n": len(deltas), "in": round(vi, 4), "out": round(vo, 4), "delta": round(vo - vi, 5), "p_value": bt.get("p_value_norm")}
        return out_r

    s_all = summarize_eval_rows(k1_rows_all, n_boot=n_boot)
    s_top = summarize_eval_rows(k1_rows_top, n_boot=n_boot)

    qa_out_mac = _macro_blocks(bl_qa_out); qa_in_mac = _macro_blocks(bl_qa_in)
    plat_out_mac = _macro_blocks(bl_plat_out); plat_in_mac = _macro_blocks(bl_plat_in)
    mean5_mac = _macro_blocks(bl_all_in)

    out = {
        "n_complexes": nc,
        "n_frames": len(k1_rows_all),
        "gammas": gamma_cnt,
        "k1_all5": {
            "complex_macro": {k: v for k, v in s_all["complex_macro"].items() if k not in ("out_fix", "paired_fix")},
            "paired_vs_input": s_all["complex_macro"]["paired_out"],
            "gates": eval_anti_goodhart_gates(s_all),
            "regional_complex_macro": _reg_summ(reg_all_acc),
        },
        "k1_plat_top1": {
            "complex_macro": {k: v for k, v in s_top["complex_macro"].items() if k not in ("out_fix", "paired_fix")},
            "paired_vs_input": s_top["complex_macro"]["paired_out"],
            "gates": eval_anti_goodhart_gates(s_top),
            "regional_top1": _reg_summ(reg_plat_acc),
        },
        "k5_qab_top1": {
            "mean5": mean5_mac,
            "qa_top1_in": qa_in_mac,
            "qa_top1_out": qa_out_mac,
            "paired_vs_qa_in": _paired(bl_qa_out, bl_qa_in),
            "paired_vs_mean5": _paired(bl_qa_out, bl_all_in),
            "gates_vs_qa_in": eval_anti_goodhart_gates({"complex_macro": {"input": qa_in_mac, "out": qa_out_mac}}),
        },
    }
    if ref_blocks is not None:
        out["k1_all5"]["paired_vs_fr_d2"] = _paired(bl_all_out, ref_blocks["all"])
        out["k1_plat_top1"]["paired_vs_fr_d2"] = _paired(bl_plat_out, ref_blocks["plat"])
        out["k5_qab_top1"]["paired_vs_fr_d2"] = _paired(bl_qa_out, ref_blocks["qa"])

    return out, {"all": bl_all_out, "plat": bl_plat_out, "qa": bl_qa_out}


def main() -> None:
    """CLI entry point for zero-shot AlphaFold 3 (AF3-Dedup-430) allosteric benchmark evaluation."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--fr-specs", required=True)
    ap.add_argument("--policies", required=True)
    ap.add_argument("--bundle", default=str(CODE_ROOT / "runs/force_equi_qa_20261205/af3_dedup_bundle.pkl.gz"))
    ap.add_argument("--dedup-ref", default=str(CODE_ROOT / "runs/force_equi_qa_20261205/train_val_dedup_ref.json"))
    ap.add_argument("--seq-leak", default=str(CODE_ROOT / "runs/force_equi_qa_20261205/af3_seq_leakage.json"))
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
    raw_cache_p = out_json.parent / "_raw_allosteric_af3_430_cache.pt"

    with gzip.open(args.bundle, "rb") as gz:
        bundle = pickle.load(gz)
    dedup_ref = json.loads(Path(args.dedup_ref).read_text())
    seq_leak = compute_or_load_seq_leakage(bundle["records"], dedup_ref, Path(args.seq_leak))
    gate0 = run_gate_af3_0(bundle["records"], dedup_ref)

    if args.from_cache and raw_cache_p.exists():
        all_cpx = torch.load(raw_cache_p, map_location="cpu", weights_only=False)
        print(f"Loaded AF3 raw cache ({len(all_cpx)} complexes) -> {raw_cache_p}", flush=True)
    else:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = []
        for k, gid in enumerate(gpus):
            tmp_p = str(out_json.parent / f"_tmp_allo_af3_g{gid}.pt")
            p = ctx.Process(target=_worker, args=(gid, k, len(gpus), args.bundle, json.dumps(fr_specs), args.qa_ckpt, args.prep_dir, tmp_p, q))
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
        all_cpx.sort(key=lambda x: x["source_record_id"])
        torch.save(all_cpx, raw_cache_p)
        print(f"Saved AF3 raw cache ({len(all_cpx)} complexes) -> {raw_cache_p}", flush=True)

    assert len(all_cpx) == 430, f"Expected 430 complexes in AF3-Dedup-430, got {len(all_cpx)}"
    assert sum(c["ties"] for c in all_cpx) == 0, "Score ties detected!"

    for c in all_cpx:
        sl = seq_leak[c["source_record_id"]]
        c["is_ag_dup_90"] = bool(sl["is_ag_dup_90"])
        c["is_near_dup_90"] = bool(sl["is_near_dup_90"])

    subsets = {
        "af3_dedup_430": all_cpx,
        "af3_strict_disjoint": [c for c in all_cpx if not c["in_roles_train1310"]],
        "af3_non_near_dup_90": [c for c in all_cpx if not c["is_near_dup_90"]],
        "af3_novel_ag_lt90": [c for c in all_cpx if not c["is_ag_dup_90"]],
        "af3_vhh": [c for c in all_cpx if c["ab_modality"] == "VHH"],
        "af3_vh_vl": [c for c in all_cpx if c["ab_modality"] != "VHH"],
    }

    first_arm = fr_specs[0][0]
    strata_specs = [
        ("incorrect_lt_0.23", 0.0, 0.23),
        ("refinable_ge_0.23", 0.23, 1.01),
        ("acceptable_0.23_0.49", 0.23, 0.49),
        ("medium_0.49_0.80", 0.49, 0.80),
        ("high_0.80_1.01", 0.80, 1.01),
    ]
    capri_subsets = {
        lbl: [c for c in all_cpx if lo <= (sum(f["input"]["dockq"] for f in c["arms"][first_arm]) / 5.0) < hi]
        for lbl, lo, hi in strata_specs
    }

    report: Dict[str, Any] = {
        "gate_af3_0": gate0,
        "fr_specs": dict(fr_specs),
        "policies": pol_map,
        "elapsed_sec": time.time() - t_all,
        "arms": {},
    }
    ref_blocks_sub: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    ref_blocks_capri: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}

    for arm_name, _ in fr_specs:
        pcfg = pol_map[arm_name]
        arm_out: Dict[str, Any] = {"locked_policy": pcfg, "subsets": {}, "capri_strata": {}, "aux_policies_430": {}}
        for sname, sub in subsets.items():
            nb = 2000 if sname in ("af3_dedup_430", "af3_strict_disjoint", "af3_novel_ag_lt90") else 1000
            res_s, blks = _summarize_af3_arm(
                sub, arm_name, pcfg["policy"], float(pcfg.get("tau_clash", 0.0)), float(pcfg.get("tau_clean", 0.03)),
                n_boot=nb, ref_blocks=ref_blocks_sub.get(sname),
            )
            arm_out["subsets"][sname] = res_s
            if arm_name == "FR-D2":
                ref_blocks_sub[sname] = blks

        for lbl, sub in capri_subsets.items():
            res_c, blks = _summarize_af3_arm(
                sub, arm_name, pcfg["policy"], float(pcfg.get("tau_clash", 0.0)), float(pcfg.get("tau_clean", 0.03)),
                n_boot=1000, ref_blocks=ref_blocks_capri.get(lbl),
            )
            arm_out["capri_strata"][lbl] = res_c
            if arm_name == "FR-D2":
                ref_blocks_capri[lbl] = blks

        for ep, tc_e, tn_e in (("raw_1.0", 0.0, 0.03), ("guard_v2", 0.0, 0.03), ("gated_v3", 0.0, 0.05)):
            if ep != pcfg["policy"]:
                res_e, _ = _summarize_af3_arm(
                    subsets["af3_dedup_430"], arm_name, ep, tc_e, tn_e,
                    n_boot=1000, ref_blocks=(ref_blocks_sub.get("af3_dedup_430") if arm_name != "FR-D2" else None),
                )
                arm_out["aux_policies_430"][ep] = res_e

        report["arms"][arm_name] = arm_out

        print(f"\n=== AF3-DEDUP-430 :: {arm_name} ({pcfg}) ===", flush=True)
        for sname in ("af3_dedup_430", "af3_strict_disjoint", "af3_novel_ag_lt90", "af3_vhh"):
            sr = arm_out["subsets"][sname]
            cm = sr["k1_all5"]["complex_macro"]; inp, out = cm["input"], cm["out"]
            p_in = sr["k1_all5"]["paired_vs_input"]["dockq"].get("p_value_norm", 1.0)
            vs_d2 = ""
            if "paired_vs_fr_d2" in sr["k1_all5"]:
                d2p = sr["k1_all5"]["paired_vs_fr_d2"]["dockq"]
                vs_d2 = f" vsD2={d2p['mean']:+.5f}(p={d2p.get('p_value_norm',1):.2e})"
            reg = sr["k1_all5"]["regional_complex_macro"]
            c3 = reg.get("cdr3_in_abfr", {}).get("delta", 0.0)
            s06 = reg.get("shell_0_6A_int", {}).get("delta", 0.0)
            print(
                f"  [{sname:19s} N={sr['n_complexes']:3d}] K1-All5 Dq={out['dockq']:.4f}({out['dockq']-inp['dockq']:+.4f}, p={p_in:.2e}){vs_d2} "
                f"DqF1={out['dockq_f1']:.4f}({out['dockq_f1']-inp['dockq_f1']:+.4f}) "
                f"iR={out['irmsd']:.4f}({out['irmsd']-inp['irmsd']:+.4f}) BB30={out['bb_clash_30']:.3f}({inp['bb_clash_30']:.3f}) "
                f"dCN={out['cn_rmse133']-inp['cn_rmse133']:+.5f} dCDR3={c3:+.4f} dSh06={s06:+.4f} g={sr['k1_all5']['gates']['n_gates']}/4",
                flush=True,
            )
            pt = sr["k1_plat_top1"]["complex_macro"]; pi, po = pt["input"], pt["out"]
            ppt = sr["k1_plat_top1"]["paired_vs_input"]["dockq"].get("p_value_norm", 1.0)
            print(
                f"    PlatTop1->Ref: Dq={po['dockq']:.4f}({po['dockq']-pi['dockq']:+.4f}, p={ppt:.2e}) "
                f"iR={po['irmsd']:.4f}({po['irmsd']-pi['irmsd']:+.4f}) BB30={po['bb_clash_30']:.3f}({pi['bb_clash_30']:.3f})",
                flush=True,
            )
        for lbl, _lo, _hi in strata_specs:
            cs = arm_out["capri_strata"][lbl]
            if cs.get("n_complexes", 0) == 0:
                continue
            cm = cs["k1_all5"]["complex_macro"]; inp, out = cm["input"], cm["out"]
            print(f"    Stratum [{lbl:20s} N={cs['n_complexes']:3d}]: dDq={out['dockq']-inp['dockq']:+.5f} dIR={out['irmsd']-inp['irmsd']:+.4f} BB30={inp['bb_clash_30']:.3f}->{out['bb_clash_30']:.3f}", flush=True)

    atomic_json(out_json, report)
    print(f"SAVED -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
