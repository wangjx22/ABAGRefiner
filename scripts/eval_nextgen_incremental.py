#!/usr/bin/env python3
"""Fast Incremental Blind Benchmark Evaluator for Next-Gen Arms (`M0..M6` on Mini-100 OR `FR-F` on Full 519/430).

Reuses cached input metrics, `QA-B` rankings, `FR-D2`, and `FR-E9` from `_raw_allosteric_test519_cache.pt`
and `_raw_allosteric_af3_430_cache.pt`, running GPU inference ONLY for the newly added arm(s).
Computes paired 2,000-bootstrap 95% CIs and two-sided p-values vs Input AND vs a designated reference arm
(e.g. `M0_base` on Mini-100, or `FR-D2` & `FR-E9` on Full 519/430).
"""
from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dhn_jit.geometry.se3 import build_gt_interface_mask  # noqa: E402
from dhn_jit.models.allosteric_equi_refiner import AllostericEquiRefiner  # noqa: E402
from dhn_jit.models.equiqa_ranker import EquiQARanker  # noqa: E402
from dhn_jit.models.force_equiframe_refiner import ForceEquiRefiner  # noqa: E402
from dhn_jit.training.recovery import atomic_json  # noqa: E402
from eval_af3_external_benchmark import _decode_record  # noqa: E402
from eval_allosteric_af3_benchmark import _summarize_af3_arm  # noqa: E402
from eval_allosteric_locked_test import (  # noqa: E402
    _summarize_arm_subset,
    compute_extended_regional_stats,
)
from eval_allosteric_val_suites import (  # noqa: E402
    _clash_and_contact_stats,
    _cn_rmse_133,
    hierarchical_geodesic_interp,
)
from eval_locked_test import _parse_test_complex  # noqa: E402
from eval_metrics_v2 import K_IFACE, compute_single_metrics  # noqa: E402
from extract_mpnn_cache import build_chain_and_res_idx  # noqa: E402
from extract_mpnn_force_cache import _load_mpnn, extract_gt_free_physics_and_forces_chunk  # noqa: E402
from extract_synth_neg_cache import _extract_hv_ln  # noqa: E402


def _eval_arms_on_complex(
    models: Dict[str, Tuple[Any, bool]],
    x0_all: torch.Tensor,
    pb_all: torch.Tensor,
    ff0_all: torch.Tensor,
    q0_orig: List[float],
    m_in_list: List[Dict[str, Any]],
    st0_list: List[Dict[str, float]],
    cn0_list: List[float],
    gt1: torch.Tensor,
    gm1: torch.Tensor,
    gt_if: torch.Tensor,
    ct1: torch.Tensor,
    aa1: torch.Tensor,
    cdr1: torch.Tensor,
    vd1: torch.Tensor,
    ce1: torch.Tensor,
    ri1: torch.Tensor,
    cids: List[str],
    mpnn: Any,
    pmu: Any,
    qa_model: Any,
    qa_use_hv: bool,
    frame_meta_list: List[Dict[str, Any]],
    is_af3: bool,
) -> Dict[str, List[Dict[str, Any]]]:
    K, L = x0_all.shape[0], x0_all.shape[1]

    def _batch_force_fn(xc: torch.Tensor) -> torch.Tensor:
        res = extract_gt_free_physics_and_forces_chunk(xc, ct1[0], aa1[0], cids, vd1[0], mpnn, pmu)
        return torch.cat([res["scalars"], res["f_cpx_loc"], res["f_dlb_loc"], res["f_clash_loc"], res["clash_stats"]], dim=-1).float()

    out_arms: Dict[str, List[Dict[str, Any]]] = {n: [] for n in models}
    with torch.no_grad():
        for arm_name, (m_fr, is_allo) in models.items():
            pred_chunks, recs_last = [], []
            for start in range(0, K, 5):
                sl = slice(start, min(K, start + 5))
                ks = sl.stop - sl.start
                fine_s = (build_gt_interface_mask(x0_all[sl], ct1.expand(ks, L), vd1.expand(ks, L), cutoff=10.0) | (cdr1 & vd1).expand(ks, L)) & vd1.expand(ks, L)
                if is_allo:
                    p_ch, recs_s = m_fr(
                        x0_all[sl], aa1.expand(ks, L), ct1.expand(ks, L), cdr1.expand(ks, L),
                        fine_s, vd1.expand(ks, L), pb_all[sl], _batch_force_fn, ff0_all[sl], chain_ids=[cids] * ks,
                    )
                else:
                    p_ch, recs_s = m_fr(
                        x0_all[sl], aa1.expand(ks, L), ct1.expand(ks, L), cdr1.expand(ks, L),
                        fine_s, vd1.expand(ks, L), pb_all[sl], _batch_force_fn, ff0_all[sl],
                    )
                pred_chunks.append(p_ch)
                recs_last.append(recs_s[-1] if (is_allo and recs_s) else {})
            pred1_all = torch.cat(pred_chunks, dim=0)
            x05_all = torch.stack([hierarchical_geodesic_interp(x0_all[k : k + 1], pred1_all[k : k + 1], recs_last[k // 5], pb_all[k : k + 1], vd1, ct1, cdr1, cids, 0.5)[0] for k in range(K)], dim=0)
            x025_all = torch.stack([hierarchical_geodesic_interp(x0_all[k : k + 1], pred1_all[k : k + 1], recs_last[k // 5], pb_all[k : k + 1], vd1, ct1, cdr1, cids, 0.25)[0] for k in range(K)], dim=0)

            cand_stacks = [x0_all, pred1_all, x05_all, x025_all]
            ff_stacks: List[torch.Tensor] = [ff0_all]
            q_stacks: List[List[float]] = [q0_orig]
            for gi in (1, 2, 3):
                xc_all = cand_stacks[gi]
                ff_l, q_l = [], []
                for start in range(0, K, 5):
                    sl = slice(start, min(K, start + 5))
                    ks = sl.stop - sl.start
                    ff_c = _batch_force_fn(xc_all[sl])
                    hv_c = _extract_hv_ln(mpnn, pmu, xc_all[sl], aa1.expand(ks, L), ce1.expand(ks, L), ri1.expand(ks, L), vd1.expand(ks, L)) if qa_use_hv else None
                    sc_c = qa_model(
                        xc_all[sl], ff_c, aa1.expand(ks, L), ct1.expand(ks, L), cdr1.expand(ks, L), vd1.expand(ks, L),
                        pb_all[sl], mpnn_hv=hv_c, group_shape=(ks, 1),
                    )["score"].tolist()
                    ff_l.append(ff_c); q_l.extend(sc_c)
                ff_stacks.append(torch.cat(ff_l, dim=0))
                q_stacks.append(q_l)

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
                row_out = {
                    "q_score": q0_orig[k_i], "st0": st0, "cn0": cn0,
                    "input": m_in_list[k_i], "cands": cand_info,
                }
                row_out.update(frame_meta_list[k_i])
                out_arms[arm_name].append(row_out)
    return out_arms


def _worker_inc(
    gpu_id: int,
    rank_idx: int,
    n_workers: int,
    bench_kind: str,
    target_keys: List[str],
    base_cache_path: str,
    fr_specs_json: str,
    qa_ckpt_path: str,
    prep_dir_str: str,
    af3_bundle_path: str,
    tmp_path_str: str,
    q: Any,
) -> None:
    try:
        t0 = time.time()
        torch.cuda.set_device(gpu_id)
        dev = torch.device(f"cuda:{gpu_id}")
        prep_dir = Path(prep_dir_str)
        mpnn, pmu = _load_mpnn(prep_dir / "proteinmpnn_v48_020", dev)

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

        base_cpx = torch.load(base_cache_path, map_location="cpu", weights_only=False)
        key_col = "complex_key" if bench_kind == "test519" else "source_record_id"
        base_map = {c[key_col]: c for c in base_cpx}
        my_keys = target_keys[rank_idx::n_workers]

        out_map: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        if bench_kind == "test519":
            man_rows = json.loads((prep_dir / "manifest_test_LOCKED.json").read_text())
            by_ck: Dict[str, List[Dict[str, Any]]] = {}
            for r in man_rows:
                by_ck.setdefault(r["complex_key"], []).append(r)
            test_ff = torch.load(prep_dir / "mpnn_force_cache/force_test.pt", map_location="cpu", weights_only=False)["records"]

            for ci, ck in enumerate(my_keys):
                _, items, err = _parse_test_complex((ck, by_ck[ck]))
                assert err is None, err
                items = sorted(items, key=lambda x: x["id"])
                bc = base_map[ck]
                ref_arm = next(iter(bc["arms"].values()))
                K = len(items); L = int(items[0]["num_residues"]); cids = items[0]["chain_ids"]
                ct1 = torch.as_tensor(items[0]["chain_type"]).long().unsqueeze(0).to(dev)
                aa1 = torch.as_tensor(items[0]["aatype"]).long().unsqueeze(0).to(dev)
                cdr1 = torch.as_tensor(items[0]["cdr_mask"]).bool().unsqueeze(0).to(dev)
                vd1 = torch.ones((1, L), dtype=torch.bool, device=dev)
                gt1 = torch.as_tensor(items[0]["gt"]).float().unsqueeze(0).to(dev)
                gm1 = torch.as_tensor(items[0]["gt_mask"]).bool().unsqueeze(0).to(dev)
                gt_if = build_gt_interface_mask(gt1, ct1, gm1, cutoff=K_IFACE)[0].bool() & gm1[0]
                ce1, ri1 = build_chain_and_res_idx(cids)
                ce1 = ce1.to(dev).unsqueeze(0); ri1 = ri1.to(dev).unsqueeze(0)
                x0_all = torch.stack([torch.as_tensor(it["decoys"][0]).float() for it in items], dim=0).to(dev)
                pb_all = torch.stack([torch.as_tensor(it["peptide_bond_mask"]).bool() for it in items], dim=0).to(dev) if L > 1 else torch.zeros((K, 0), dtype=torch.bool, device=dev)
                ff0_all = torch.stack([test_ff[it["id"]].float() for it in items], dim=0).to(dev)

                q0_orig = [float(f["q_score"]) for f in ref_arm]
                m_in_list = [f["input"] for f in ref_arm]
                st0_list = [f["st0"] for f in ref_arm]
                cn0_list = [float(f["cn0"]) for f in ref_arm]
                fmeta = [{"id": items[k]["id"]} for k in range(K)]

                out_map[ck] = _eval_arms_on_complex(
                    models, x0_all, pb_all, ff0_all, q0_orig, m_in_list, st0_list, cn0_list,
                    gt1, gm1, gt_if, ct1, aa1, cdr1, vd1, ce1, ri1, cids,
                    mpnn, pmu, qa_model, qa_use_hv, fmeta, is_af3=False,
                )
                if (ci + 1) % 20 == 0 or (ci + 1) == len(my_keys):
                    print(f"[GPU {gpu_id} test] {ci+1}/{len(my_keys)} ({time.time()-t0:.1f}s)", flush=True)
        else:
            with gzip.open(af3_bundle_path, "rb") as gz:
                bundle = pickle.load(gz)
            rec_map = {r["source_record_id"]: r for r in bundle["records"]}
            for ci, sid in enumerate(my_keys):
                rec = rec_map[sid]
                dec = _decode_record(rec)
                bc = base_map[sid]
                ref_arm = next(iter(bc["arms"].values()))
                K = dec["x0_all"].shape[0]; L = int(rec["num_residues"]); cids = dec["cids"]
                ct1 = dec["ct"].unsqueeze(0).to(dev); aa1 = dec["aa"].unsqueeze(0).to(dev); cdr1 = dec["cdr"].unsqueeze(0).to(dev)
                vd1 = torch.ones((1, L), dtype=torch.bool, device=dev)
                gt1 = dec["gt"].unsqueeze(0).to(dev); gm1 = dec["gt_mask"].unsqueeze(0).to(dev)
                gt_if = build_gt_interface_mask(gt1, ct1, gm1, cutoff=K_IFACE)[0].bool() & gm1[0]
                ce1, ri1 = build_chain_and_res_idx(cids)
                ce1 = ce1.to(dev).unsqueeze(0); ri1 = ri1.to(dev).unsqueeze(0)
                x0_all = dec["x0_all"].to(dev); pb_all = dec["pb_all"].to(dev)
                with torch.no_grad():
                    ff_r0 = extract_gt_free_physics_and_forces_chunk(x0_all, ct1[0], aa1[0], cids, vd1[0], mpnn, pmu)
                    ff0_all = torch.cat([ff_r0["scalars"], ff_r0["f_cpx_loc"], ff_r0["f_dlb_loc"], ff_r0["f_clash_loc"], ff_r0["clash_stats"]], dim=-1).float()
                q0_orig = [float(f["q_score"]) for f in ref_arm]
                m_in_list = [f["input"] for f in ref_arm]
                st0_list = [f["st0"] for f in ref_arm]
                cn0_list = [float(f["cn0"]) for f in ref_arm]
                fmeta = [{"sample": k, "af3_meta": rec["sample_meta"][k]} for k in range(K)]

                out_map[sid] = _eval_arms_on_complex(
                    models, x0_all, pb_all, ff0_all, q0_orig, m_in_list, st0_list, cn0_list,
                    gt1, gm1, gt_if, ct1, aa1, cdr1, vd1, ce1, ri1, cids,
                    mpnn, pmu, qa_model, qa_use_hv, fmeta, is_af3=True,
                )
                if (ci + 1) % 25 == 0 or (ci + 1) == len(my_keys):
                    print(f"[GPU {gpu_id} af3] {ci+1}/{len(my_keys)} ({time.time()-t0:.1f}s)", flush=True)

        torch.save(out_map, tmp_path_str)
        q.put((gpu_id, tmp_path_str, None))
    except Exception:
        import traceback
        q.put((gpu_id, None, traceback.format_exc()))


def main() -> None:
    """CLI entry point for controlled Mini-Train(160) incremental ablation evaluation."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=["test519", "af3"])
    ap.add_argument("--fr-specs", required=True, help="Comma-separated new arm name:ckpt_path pairs")
    ap.add_argument("--policies", required=True, help="JSON dict mapping arm_name -> {policy, tau_clash, tau_clean}")
    ap.add_argument("--ref-arm", default="FR-D2", help="Arm name to use for paired_vs_ref bootstrap comparisons")
    ap.add_argument("--include-cached-arms", default="FR-D2,FR-E9", help="Comma-separated existing arms from base cache to include in report")
    ap.add_argument("--mini-manifest", default=None, help="If set, restrict to mini_test_100 / mini_af3_100")
    ap.add_argument("--base-cache", default=None)
    ap.add_argument("--qa-ckpt", default=str(CODE_ROOT / "runs/force_equi_qa_20261205/qa_b/checkpoints/best.pt"))
    ap.add_argument("--prep-dir", default=str(CODE_ROOT / "runs/arm_c_jit_fape_official_20261203/data_prep"))
    ap.add_argument("--af3-bundle", default=str(CODE_ROOT / "runs/force_equi_qa_20261205/af3_dedup_bundle.pkl.gz"))
    ap.add_argument("--seq-leak", default=str(CODE_ROOT / "runs/force_equi_qa_20261205/af3_seq_leakage.json"))
    ap.add_argument("--gpus", default="2,3")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--save-cache", default=None)
    ap.add_argument("--from-cache", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    base_cache_p = Path(args.base_cache) if args.base_cache else (
        CODE_ROOT / ("runs/allosteric_equi_20261206/_raw_allosteric_test519_cache.pt" if args.bench == "test519" else "runs/allosteric_equi_20261206/_raw_allosteric_af3_430_cache.pt")
    )
    all_cpx = torch.load(base_cache_p, map_location="cpu", weights_only=False)
    key_col = "complex_key" if args.bench == "test519" else "source_record_id"
    if args.mini_manifest:
        mm = json.loads(Path(args.mini_manifest).read_text())
        keep_set = set(mm["mini_test_100"] if args.bench == "test519" else mm["mini_af3_100"])
        all_cpx = [c for c in all_cpx if c[key_col] in keep_set]
    target_keys = sorted(c[key_col] for c in all_cpx)
    cpx_by_key = {c[key_col]: c for c in all_cpx}

    fr_specs = [(tok.split(":", 1)[0].strip(), tok.split(":", 1)[1].strip()) for tok in args.fr_specs.split(",") if ":" in tok]
    pol_map: Dict[str, Dict[str, Any]] = json.loads(args.policies)
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    inc_cache_p = Path(args.save_cache) if args.save_cache else out_json.with_suffix(".raw_inc.pt")

    if args.from_cache and inc_cache_p.exists():
        inc_map = torch.load(inc_cache_p, map_location="cpu", weights_only=False)
        print(f"Loaded incremental cache ({len(inc_map)} complexes) -> {inc_cache_p}", flush=True)
    else:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = []
        for ri, gid in enumerate(gpus):
            tp = str(out_json.parent / f"_tmp_inc_{args.bench}_g{gid}.pt")
            p = ctx.Process(
                target=_worker_inc,
                args=(gid, ri, len(gpus), args.bench, target_keys, str(base_cache_p), json.dumps(fr_specs), args.qa_ckpt, args.prep_dir, args.af3_bundle, tp, q),
            )
            p.start()
            procs.append(p)
        inc_map: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        for _ in gpus:
            gid, tp, err = q.get()
            if err is not None:
                for pp in procs:
                    pp.terminate()
                raise RuntimeError(f"Worker GPU {gid} failed:\n{err}")
            inc_map.update(torch.load(tp, map_location="cpu", weights_only=False))
            Path(tp).unlink(missing_ok=True)
        for pp in procs:
            pp.join()
        torch.save(inc_map, inc_cache_p)
        print(f"Saved incremental cache ({len(inc_map)} complexes) -> {inc_cache_p}", flush=True)

    # Merge new arms into cpx records
    for k, arm_dict in inc_map.items():
        if k in cpx_by_key:
            cpx_by_key[k]["arms"].update(arm_dict)

    cached_arms = [a.strip() for a in args.include_cached_arms.split(",") if a.strip() and a.strip() in all_cpx[0]["arms"]]
    new_arms = [n for n, _ in fr_specs]
    eval_arm_order = []
    for a in ([args.ref_arm] + cached_arms + new_arms):
        if a in all_cpx[0]["arms"] and a not in eval_arm_order and a in pol_map:
            eval_arm_order.append(a)

    report: Dict[str, Any] = {"bench": args.bench, "n_complexes": len(all_cpx), "ref_arm": args.ref_arm, "policies": pol_map, "elapsed_sec": time.time() - t_all, "arms": {}}

    if args.bench == "test519":
        leak = json.loads((Path(args.prep_dir) / "leakage_audit.json").read_text())
        test_leak = {x["complex_key"]: x for x in leak["test_per_complex"]}
        subsets = {
            "all": all_cpx,
            "non_near_dup": [c for c in all_cpx if not test_leak[c["complex_key"]].get("is_near_dup_90", False)],
            "seen_ag": [c for c in all_cpx if test_leak[c["complex_key"]].get("is_ag_dup_90", False)],
            "novel_ag": [c for c in all_cpx if not test_leak[c["complex_key"]].get("is_ag_dup_90", False)],
            "vhh": [c for c in all_cpx if c["is_vhh"]],
            "vh_vl": [c for c in all_cpx if not c["is_vhh"]],
        }
        ref_by_sub: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = {}
        for aname in eval_arm_order:
            pcfg = pol_map[aname]
            aout: Dict[str, Any] = {"locked_policy": pcfg, "subsets": {}, "aux_policies_all": {}}
            for sn, sub in subsets.items():
                rk1, rk10 = ref_by_sub.get(sn, (None, None))
                nb = 2000 if sn in ("all", "novel_ag", "non_near_dup") else 1000
                rs, bk1, bk10 = _summarize_arm_subset(sub, aname, pcfg["policy"], float(pcfg.get("tau_clash", 0.0)), float(pcfg.get("tau_clean", 0.05)), n_boot=nb, ref_k1_blocks=rk1, ref_k10_blocks=rk10)
                aout["subsets"][sn] = rs
                if aname == args.ref_arm:
                    ref_by_sub[sn] = (bk1, bk10)
            for ep, tc_e, tn_e in (("raw_1.0", 0.0, 0.03), ("guard_v2", 0.0, 0.03)):
                if ep != pcfg["policy"]:
                    rk1, rk10 = ref_by_sub.get("all", (None, None))
                    re, _, _ = _summarize_arm_subset(subsets["all"], aname, ep, tc_e, tn_e, n_boot=1000, ref_k1_blocks=(rk1 if aname != args.ref_arm else None), ref_k10_blocks=(rk10 if aname != args.ref_arm else None))
                    aout["aux_policies_all"][ep] = re
            report["arms"][aname] = aout
            cm = aout["subsets"]["all"]["k1"]["complex_macro"]; inp, out = cm["input"], cm["out"]
            reg = aout["subsets"]["all"]["k1"]["regional_complex_macro"]
            p_in = aout["subsets"]["all"]["k1"]["paired_vs_input"]["dockq"].get("p_value_norm", 1.0)
            vs_ref = ""
            if "paired_vs_fr_d2" in aout["subsets"]["all"]["k1"]:
                rp = aout["subsets"]["all"]["k1"]["paired_vs_fr_d2"]["dockq"]
                vs_ref = f" vs{args.ref_arm}={rp['mean']:+.5f}(p={rp.get('p_value_norm',1):.2e})"
            cm_n = aout["subsets"]["novel_ag"]["k1"]["complex_macro"]
            print(
                f"[TEST N={len(all_cpx)}] {aname:18s} | K1 Dq={out['dockq']:.4f}({out['dockq']-inp['dockq']:+.4f}, p={p_in:.2e}){vs_ref} "
                f"DqF1={out['dockq_f1']:.4f}({out['dockq_f1']-inp['dockq_f1']:+.4f}) iR={out['irmsd']:.4f}({out['irmsd']-inp['irmsd']:+.4f}) "
                f"BB30={out['bb_clash_30']:.3f}({inp['bb_clash_30']:.3f}) dCN={out['cn_rmse133']-inp['cn_rmse133']:+.5f} "
                f"dCDR3={reg.get('cdr3_in_abfr',{}).get('delta',0):+.4f} dSh06={reg.get('shell_0_6A_int',{}).get('delta',0):+.4f} "
                f"g={aout['subsets']['all']['k1']['gates']['n_gates']}/4 | NovAg dDq={cm_n['out']['dockq']-cm_n['input']['dockq']:+.4f}",
                flush=True,
            )
    else:
        seq_leak = json.loads(Path(args.seq_leak).read_text())
        for c in all_cpx:
            sl = seq_leak[c["source_record_id"]]
            c["is_ag_dup_90"] = bool(sl["is_ag_dup_90"])
            c["is_near_dup_90"] = bool(sl["is_near_dup_90"])
        subsets = {
            "all": all_cpx,
            "strict_disjoint": [c for c in all_cpx if not c["in_roles_train1310"]],
            "non_near_dup_90": [c for c in all_cpx if not c["is_near_dup_90"]],
            "novel_ag_lt90": [c for c in all_cpx if not c["is_ag_dup_90"]],
            "vhh": [c for c in all_cpx if c["ab_modality"] == "VHH"],
            "vh_vl": [c for c in all_cpx if c["ab_modality"] != "VHH"],
        }
        first_arm = eval_arm_order[0]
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
        ref_sub: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        ref_cap: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        for aname in eval_arm_order:
            pcfg = pol_map[aname]
            aout = {"locked_policy": pcfg, "subsets": {}, "capri_strata": {}, "aux_policies_all": {}}
            for sn, sub in subsets.items():
                nb = 2000 if sn in ("all", "strict_disjoint", "novel_ag_lt90") else 1000
                rs, blks = _summarize_af3_arm(sub, aname, pcfg["policy"], float(pcfg.get("tau_clash", 0.0)), float(pcfg.get("tau_clean", 0.05)), n_boot=nb, ref_blocks=ref_sub.get(sn))
                aout["subsets"][sn] = rs
                if aname == args.ref_arm:
                    ref_sub[sn] = blks
            for lbl, sub in capri_subsets.items():
                rc, blks = _summarize_af3_arm(sub, aname, pcfg["policy"], float(pcfg.get("tau_clash", 0.0)), float(pcfg.get("tau_clean", 0.05)), n_boot=1000, ref_blocks=ref_cap.get(lbl))
                aout["capri_strata"][lbl] = rc
                if aname == args.ref_arm:
                    ref_cap[lbl] = blks
            for ep in ("raw_1.0", "guard_v2"):
                if ep != pcfg["policy"]:
                    re, _ = _summarize_af3_arm(subsets["all"], aname, ep, 0.0, 0.03, n_boot=1000, ref_blocks=(ref_sub.get("all") if aname != args.ref_arm else None))
                    aout["aux_policies_all"][ep] = re
            report["arms"][aname] = aout
            cm = aout["subsets"]["all"]["k1_all5"]["complex_macro"]; inp, out = cm["input"], cm["out"]
            reg = aout["subsets"]["all"]["k1_all5"]["regional_complex_macro"]
            ref_cm = aout["capri_strata"]["refinable_ge_0.23"]["k1_all5"]["complex_macro"]
            print(
                f"[AF3 N={len(all_cpx)}] {aname:18s} | All5 Dq={out['dockq']:.4f}({out['dockq']-inp['dockq']:+.4f}) "
                f"DqF1={out['dockq_f1']:.4f}({out['dockq_f1']-inp['dockq_f1']:+.4f}) iR={out['irmsd']:.4f}({out['irmsd']-inp['irmsd']:+.4f}) "
                f"BB30={out['bb_clash_30']:.3f}({inp['bb_clash_30']:.3f}) dCDR3={reg.get('cdr3_in_abfr',{}).get('delta',0):+.4f} "
                f"| Refinable dDq={ref_cm['out']['dockq']-ref_cm['input']['dockq']:+.4f} dIR={ref_cm['out']['irmsd']-ref_cm['input']['irmsd']:+.4f}",
                flush=True,
            )

    atomic_json(out_json, report)
    print(f"SAVED -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
