#!/usr/bin/env python3
"""Zero-shot out-of-domain external benchmark evaluation on deduplicated AlphaFold 3 Ab-Ag decoys."""
from __future__ import annotations

import argparse
import difflib
import gzip
import json
import math
import multiprocessing as mp
import pickle
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dhn_jit.data.pdb_io import infer_peptide_bond_mask  # noqa: E402
from dhn_jit.geometry.se3 import apply_se3, build_gt_interface_mask, kabsch_transform  # noqa: E402
from dhn_jit.models.equiqa_ranker import EquiQARanker  # noqa: E402
from dhn_jit.models.force_equiframe_refiner import ForceEquiRefiner  # noqa: E402
from dhn_jit.training.recovery import atomic_json  # noqa: E402
from eval_metrics_v2 import (  # noqa: E402
    K_IFACE,
    PHYSICAL_AVG_KEYS,
    compute_single_metrics,
    eval_anti_goodhart_gates,
    paired_bootstrap_summary,
    summarize_eval_rows,
)
from eval_val_energy_gated_refiner import _clash_totals, geodesic_manifold_interp  # noqa: E402
from extract_mpnn_cache import build_chain_and_res_idx  # noqa: E402
from extract_mpnn_force_cache import (  # noqa: E402
    _compute_per_res_clash_stats_and_force,
    _load_mpnn,
    extract_gt_free_physics_and_forces_chunk,
)
from extract_synth_neg_cache import _extract_hv_ln  # noqa: E402

_TR833_GLOBAL: List[Dict[str, Any]] = []


def _init_seq_worker(train_refs: List[Dict[str, Any]]) -> None:
    global _TR833_GLOBAL
    _TR833_GLOBAL = train_refs


def _compute_seq_id_one(item: Tuple[str, str, List[str]]) -> Tuple[str, Dict[str, Any]]:
    sid, ab_seq, ag_seqs = item
    ag_cat = "".join(ag_seqs)
    max_ab = 0.0
    max_ag = 0.0
    best_ab = ""
    best_ag = ""

    sm_ab = difflib.SequenceMatcher(None, "", ab_seq, autojunk=False)
    for tr in _TR833_GLOBAL:
        sm_ab.set_seq1(tr["ab_seq"])
        if sm_ab.real_quick_ratio() > max_ab and sm_ab.quick_ratio() > max_ab:
            r_ab = sm_ab.ratio()
            if r_ab > max_ab:
                max_ab = r_ab
                best_ab = tr["pdb_id"]

    ag_targets = list(dict.fromkeys([ag_cat] + [c for c in ag_seqs if c]))
    for q in ag_targets:
        sm_ag = difflib.SequenceMatcher(None, "", q, autojunk=False)
        for tr in _TR833_GLOBAL:
            cands = [tr["ag_seq"]] + tr.get("ag_chain_seqs", [])
            for ref_s in cands:
                if not ref_s:
                    continue
                sm_ag.set_seq1(ref_s)
                if sm_ag.real_quick_ratio() > max_ag and sm_ag.quick_ratio() > max_ag:
                    r_ag = sm_ag.ratio()
                    if r_ag > max_ag:
                        max_ag = r_ag
                        best_ag = tr["pdb_id"]

    max_ab_r = round(max_ab, 4)
    max_ag_r = round(max_ag, 4)
    return sid, {
        "max_ab_id_vs_train833": max_ab_r,
        "max_ag_id_vs_train833": max_ag_r,
        "best_ab_match_pdb": best_ab,
        "best_ag_match_pdb": best_ag,
        "is_ag_dup_90": bool(max_ag_r > 0.90),
        "is_near_dup_90": bool(max_ab_r > 0.90 and max_ag_r > 0.90),
    }


def compute_or_load_seq_leakage(records: List[Dict[str, Any]], dedup_ref: Dict[str, Any], cache_path: Path) -> Dict[str, Dict[str, Any]]:
    """Compute or load cached sequence-identity deduplication flags against training splits."""
    if cache_path.exists():
        data = json.loads(cache_path.read_text())
        if len(data) == len(records) and all(r["source_record_id"] in data for r in records):
            return data
    t0 = time.time()
    tasks = [(r["source_record_id"], r["ab_seq"], r["ag_seqs"]) for r in records]
    out: Dict[str, Dict[str, Any]] = {}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=16, mp_context=ctx, initializer=_init_seq_worker, initargs=(dedup_ref["train833"],)) as ex:
        for sid, res in ex.map(_compute_seq_id_one, tasks, chunksize=8):
            out[sid] = res
    atomic_json(cache_path, out)
    print(f"[Seq Leakage Audit] Computed exact vs Train(833) identities for {len(out)} complexes in {time.time()-t0:.1f}s -> {cache_path}", flush=True)
    return out


def _spearman_1d(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.size < 2 or np.std(xa) < 1e-12 or np.std(ya) < 1e-12:
        return None
    def _rank(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        ranks = np.empty_like(a, dtype=np.float64)
        ranks[order] = np.arange(len(a), dtype=np.float64)
        _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
        for idx_v, cnt in enumerate(counts):
            if cnt > 1:
                m = inv == idx_v
                ranks[m] = ranks[m].mean()
        return ranks
    rx = _rank(xa); ry = _rank(ya)
    rx -= rx.mean(); ry -= ry.mean()
    den = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    return None if den < 1e-12 else float((rx * ry).sum() / den)


def _pearson_1d(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.size < 2 or np.std(xa) < 1e-12 or np.std(ya) < 1e-12:
        return None
    xa -= xa.mean(); ya -= ya.mean()
    den = math.sqrt(float((xa * xa).sum() * (ya * ya).sum()))
    return None if den < 1e-12 else float((xa * ya).sum() / den)


def _decode_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    L = int(rec["num_residues"])
    K = len(rec["x0_samples_f32_bytes"])
    x0 = torch.stack(
        [torch.from_numpy(np.frombuffer(b, dtype=np.float32).copy()).view(L, 4, 3) for b in rec["x0_samples_f32_bytes"]],
        dim=0,
    )
    gt = torch.from_numpy(np.frombuffer(rec["gt_f32_bytes"], dtype=np.float32).copy()).view(L, 4, 3)
    gm = torch.tensor(rec["gt_mask"], dtype=torch.bool)
    gt_ca = torch.from_numpy(np.frombuffer(rec["gt_ca_f32_bytes"], dtype=np.float32).copy()).view(L, 3)
    gt_ca_m = torch.tensor(rec["gt_ca_mask"], dtype=torch.bool)
    cids = list(rec["chain_ids"])
    res_ids = []
    pos_map: Dict[str, int] = {}
    for ch in cids:
        pos_map[ch] = pos_map.get(ch, 0) + 1
        res_ids.append((ch, pos_map[ch], ""))
    pb_all = torch.stack([infer_peptide_bond_mask(res_ids, coords=x0[k]) for k in range(K)], dim=0)
    return {
        "x0_all": x0,
        "pb_all": pb_all,
        "gt": gt,
        "gt_mask": gm,
        "gt_ca": gt_ca,
        "gt_ca_mask": gt_ca_m,
        "ct": torch.tensor(rec["chain_type"], dtype=torch.long),
        "aa": torch.tensor(rec["aatype"], dtype=torch.long),
        "cdr": torch.tensor(rec["cdr_mask"], dtype=torch.bool),
        "cids": cids,
    }


def run_gate_af3_0(records: List[Dict[str, Any]], dedup_ref: Dict[str, Any]) -> Dict[str, Any]:
    """Verify 0 train/val leakage and exact <1e-3 A coordinate/RMSD parity with official AF3 CSVs."""
    tr_pdbs = {x["pdb_id"].upper() for x in dedup_ref["train833"]}
    tr_sids = {x["source_record_id"] for x in dedup_ref["train833"] if x["source_record_id"]}
    val_pdbs = {x.upper() for x in dedup_ref["val68"]["pdb_ids"]}
    val_sids = set(dedup_ref["val68"]["source_record_ids"])
    rtr_pdbs = {x.upper() for x in dedup_ref["roles_train1310"]["pdb_ids"]}
    rtr_sids = set(dedup_ref["roles_train1310"]["source_record_ids"])

    for r in records:
        assert (r["pdb_id"].upper() not in tr_pdbs) and (r["source_record_id"] not in tr_sids), f"Train833 leakage: {r['pdb_id']}"
        if not r["in_val68"]:
            assert (r["pdb_id"].upper() not in val_pdbs) and (r["source_record_id"] not in val_sids), f"Val68 leakage: {r['pdb_id']}"
            if not r["in_roles_train1310"]:
                assert (r["pdb_id"].upper() not in rtr_pdbs) and (r["source_record_id"] not in rtr_sids), f"RolesTrain leakage: {r['pdb_id']}"

    max_ca_err = 0.0
    max_bb_err = 0.0
    bb_checked = 0
    zero_gt_if = 0
    for rec in records:
        dec = _decode_record(rec)
        x0 = dec["x0_all"]
        K = x0.shape[0]
        m_ca = dec["gt_ca_mask"]
        p_ca = x0[:, m_ca, 1, :]
        q_ca = dec["gt_ca"][m_ca].unsqueeze(0).expand(K, -1, -1)
        R, t = kabsch_transform(p_ca, q_ca)
        al = apply_se3(p_ca, R, t)
        rms_ca = torch.sqrt(((al - q_ca) ** 2).sum(dim=-1).mean(dim=-1)).tolist()
        for k in range(K):
            err = abs(float(rms_ca[k]) - float(rec["sample_meta"][k]["csv_ca_rmsd_A"]))
            if err > max_ca_err:
                max_ca_err = err
            if 4 * int(dec["gt_mask"].sum().item()) == int(rec["sample_meta"][k]["backbone_atoms_compared"]):
                gm = dec["gt_mask"]
                pb = x0[k : k + 1, gm].reshape(1, -1, 3)
                qb = dec["gt"][gm].reshape(1, -1, 3)
                Rb, tb = kabsch_transform(pb, qb)
                alb = apply_se3(pb, Rb, tb)
                rms_bb = float(torch.sqrt(((alb - qb) ** 2).sum(dim=-1).mean()).item())
                berr = abs(rms_bb - float(rec["sample_meta"][k]["csv_backbone_rmsd_A"]))
                if berr > max_bb_err:
                    max_bb_err = berr
                bb_checked += 1
        gt_if = build_gt_interface_mask(dec["gt"].unsqueeze(0), dec["ct"].unsqueeze(0), dec["gt_mask"].unsqueeze(0), cutoff=K_IFACE)[0].bool() & dec["gt_mask"]
        if not gt_if.any():
            zero_gt_if += 1

    assert max_ca_err < 1e-3, f"CA RMSD parity failed: max_err={max_ca_err}"
    assert max_bb_err < 1e-3, f"Backbone RMSD parity failed: max_err={max_bb_err}"
    assert zero_gt_if == 0, f"Found {zero_gt_if} complexes with empty GT interface mask"
    gate = {
        "n_records_checked": len(records),
        "n_models_checked": len(records) * 5,
        "max_ca_rmsd_parity_err_A": max_ca_err,
        "max_bb_rmsd_parity_err_A": max_bb_err,
        "bb_parity_models_checked": bb_checked,
        "zero_gt_iface_complexes": zero_gt_if,
        "train833_overlap": 0,
    }
    print("[Gate AF3-0 PASS]", json.dumps(gate), flush=True)
    return gate


def _worker(
    gpu_id: int,
    rank_idx: int,
    n_workers: int,
    bundle_path_str: str,
    qa_ckpt_path: str,
    fr_ckpt_path: str,
    prep_dir_str: str,
    tmp_path_str: str,
    q: Any,
) -> None:
    try:
        t0 = time.time()
        with gzip.open(bundle_path_str, "rb") as gz:
            bundle = pickle.load(gz)
        all_recs = sorted(bundle["records"], key=lambda r: r["source_record_id"])
        my_recs = all_recs[rank_idx::n_workers]

        torch.cuda.set_device(gpu_id)
        dev = torch.device(f"cuda:{gpu_id}")
        mpnn, pmu = _load_mpnn(Path(prep_dir_str) / "proteinmpnn_v48_020", dev)

        qa_ck = torch.load(qa_ckpt_path, map_location="cpu", weights_only=False)
        qa_model = EquiQARanker(**qa_ck["model_cfg"]).to(dev).eval()
        qa_model.load_state_dict(qa_ck["ema_state"], strict=True)
        qa_use_hv = bool(qa_ck["model_cfg"].get("use_mpnn_hv", False))
        assert not bool(qa_ck["model_cfg"].get("use_set_rank", False))

        fr_ck = torch.load(fr_ckpt_path, map_location="cpu", weights_only=False)
        fr_model = ForceEquiRefiner(**fr_ck["model_cfg"]).to(dev).eval()
        fr_model.load_state_dict(fr_ck["ema_state"], strict=True)

        complex_results: List[Dict[str, Any]] = []
        parity_checked = False
        f_clash_abs_max = 0.0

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
                fc_m = float(ff0_all[:, :, 30:42].abs().max().item())
                if fc_m > f_clash_abs_max:
                    f_clash_abs_max = fc_m

                hv0_all = _extract_hv_ln(mpnn, pmu, x0_all, aa1.expand(K, L), ce1.expand(K, L), ri1.expand(K, L), vd1.expand(K, L)) if qa_use_hv else None

                frame_iface = build_gt_interface_mask(x0_all, ct1.expand(K, L), vd1.expand(K, L), cutoff=K_IFACE).bool() & vd1.expand(K, L)
                std_aa = (aa1[0] < 20) & vd1[0]
                u_mask = frame_iface.any(dim=0) & std_aa
                if not u_mask.any():
                    u_mask = std_aa
                mpnn_ll_union = ff0_all[:, u_mask, 0].mean(dim=1).tolist()
                mpnn_ll_all = ff0_all[:, std_aa, 0].mean(dim=1).tolist()
                mpnn_dl_union = ff0_all[:, u_mask, 2].mean(dim=1).tolist()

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

                fine_all = (build_gt_interface_mask(x0_all, ct1.expand(K, L), vd1.expand(K, L), cutoff=10.0) | (cdr1 & vd1).expand(K, L)) & vd1.expand(K, L)
                pred1_all, _ = fr_model(
                    x0_all, aa1.expand(K, L), ct1.expand(K, L), cdr1.expand(K, L),
                    fine_all, vd1.expand(K, L), pb_all, _batch_force_fn, ff0_all,
                )
                if (not parity_checked) and rank_idx == 0:
                    p_b1, _ = fr_model(
                        x0_all[0:1], aa1, ct1, cdr1, fine_all[0:1], vd1, pb_all[0:1], _batch_force_fn, ff0_all[0:1],
                    )
                    p_err = float((pred1_all[0] - p_b1[0]).abs().max().item())
                    print(f"[Batched B=5 vs B=1 parity check on {rec['pdb_id']}] max_err={p_err:.2e} A", flush=True)
                    assert p_err < 1e-3, f"Batched B=5 parity error: {p_err}"
                    parity_checked = True

                x05_all = geodesic_manifold_interp(x0_all, pred1_all, 0.5)
                x025_all = geodesic_manifold_interp(x0_all, pred1_all, 0.25)

                c5_0_list, bb30_0_list, ca36_0_list = [], [], []
                for k_i in range(K):
                    c50, bb0, ca0 = _clash_totals(ff0_all[k_i])
                    c5_0_list.append(c50); bb30_0_list.append(bb0); ca36_0_list.append(ca0)

                def _stats_ok_batch(x_cand: torch.Tensor) -> List[bool]:
                    st, _ = _compute_per_res_clash_stats_and_force(x_cand, ct1.expand(K, L), vd1.expand(K, L), aa1.expand(K, L))
                    oks = []
                    for k_i in range(K):
                        c5_g = float(st[k_i, :, 0].sum().item()) * 0.5
                        bb_g = float(st[k_i, :, 1].sum().item()) * 0.5
                        ca_g = float(st[k_i, :, 2].sum().item()) * 0.5
                        oks.append((c5_g <= c5_0_list[k_i] + 0.05) and (bb_g <= bb30_0_list[k_i] + 1e-6) and (ca_g <= ca36_0_list[k_i] + 1e-6))
                    return oks

                ok_10 = _stats_ok_batch(pred1_all)
                ok_05 = _stats_ok_batch(x05_all)
                ok_025 = _stats_ok_batch(x025_all)

                guard_g_idx = [1 if ok_10[i] else (2 if ok_05[i] else (3 if ok_025[i] else 0)) for i in range(K)]

                gated_g_idx = [0] * K
                cand_stacks = [x0_all, pred1_all, x05_all, x025_all]
                ok_stacks = [None, ok_10, ok_05, ok_025]
                resolved = [False] * K

                for g_i in (1, 2, 3):
                    need_ks = [k_i for k_i in range(K) if (not resolved[k_i]) and ok_stacks[g_i][k_i]]
                    if not need_ks:
                        continue
                    ks_t = torch.tensor(need_ks, dtype=torch.long, device=dev)
                    xc = cand_stacks[g_i][ks_t]
                    ff_c = _batch_force_fn(xc)
                    hv_c = _extract_hv_ln(mpnn, pmu, xc, aa1.expand(len(need_ks), L), ce1.expand(len(need_ks), L), ri1.expand(len(need_ks), L), vd1.expand(len(need_ks), L)) if qa_use_hv else None
                    sc_c = qa_model(
                        xc, ff_c,
                        aa1.expand(len(need_ks), L), ct1.expand(len(need_ks), L), cdr1.expand(len(need_ks), L), vd1.expand(len(need_ks), L),
                        pb_all[ks_t], mpnn_hv=hv_c, group_shape=(len(need_ks), 1),
                    )["score"].tolist()
                    for j, k_i in enumerate(need_ks):
                        if sc_c[j] - q0_orig[k_i] >= 0.02:
                            gated_g_idx[k_i] = g_i
                            resolved[k_i] = True

                frames_out = []
                for k_i in range(K):
                    m_in = compute_single_metrics(x0_all[k_i], gt1[0], gm1[0], gt_if, pb_all[k_i], ct1[0], cids, aatype=aa1[0])
                    m_raw = compute_single_metrics(pred1_all[k_i], gt1[0], gm1[0], gt_if, pb_all[k_i], ct1[0], cids, aatype=aa1[0])

                    gg = guard_g_idx[k_i]
                    m_guard = m_in if gg == 0 else (m_raw if gg == 1 else compute_single_metrics(cand_stacks[gg][k_i], gt1[0], gm1[0], gt_if, pb_all[k_i], ct1[0], cids, aatype=aa1[0]))

                    qg = gated_g_idx[k_i]
                    m_gated = m_in if qg == 0 else (m_raw if qg == 1 else (m_guard if qg == gg else compute_single_metrics(cand_stacks[qg][k_i], gt1[0], gm1[0], gt_if, pb_all[k_i], ct1[0], cids, aatype=aa1[0])))

                    frames_out.append({
                        "sample": k_i,
                        "q_score": q0_orig[k_i],
                        "mpnn_ll_union": float(mpnn_ll_union[k_i]),
                        "mpnn_ll_all": float(mpnn_ll_all[k_i]),
                        "mpnn_dl_union": float(mpnn_dl_union[k_i]),
                        "af3_meta": rec["sample_meta"][k_i],
                        "guard_gamma_idx": gg,
                        "gated_gamma_idx": qg,
                        "m_in": m_in,
                        "m_raw": m_raw,
                        "m_guard": m_guard,
                        "m_gated": m_gated,
                    })

                complex_results.append({
                    "source_record_id": rec["source_record_id"],
                    "pdb_id": rec["pdb_id"],
                    "batch": rec["batch"],
                    "ab_modality": rec["ab_modality"],
                    "in_val68": rec["in_val68"],
                    "in_roles_train1310": rec["in_roles_train1310"],
                    "in_test519": rec["in_test519"],
                    "n_res": L,
                    "ties": ties_cpx,
                    "shuf_perm": perm,
                    "shuf_scores": sc_s,
                    "frames": frames_out,
                })

                if (ci + 1) % 25 == 0 or (ci + 1) == len(my_recs):
                    print(f"[GPU {gpu_id}] {ci+1}/{len(my_recs)} AF3 complexes ({time.time()-t0:.1f}s)", flush=True)

        torch.save({"complexes": complex_results, "f_clash_abs_max": f_clash_abs_max}, tmp_path_str)
        q.put((gpu_id, tmp_path_str, None))
    except Exception:
        import traceback
        q.put((gpu_id, None, traceback.format_exc()))


def _summarize_k1_rows(rows: List[Dict[str, Any]], n_boot: int = 2000) -> Dict[str, Any]:
    if not rows:
        return {"n_complexes": 0, "n_frames": 0}
    summ = summarize_eval_rows(rows, n_boot=n_boot)
    gates = eval_anti_goodhart_gates(summ)
    cm_clean = {k: v for k, v in summ["complex_macro"].items() if k not in ("out_fix", "paired_fix")}
    return {
        "n_complexes": summ["complex_macro"]["n_complexes"],
        "n_frames": len(rows),
        "complex_macro": cm_clean,
        "paired_out": summ["complex_macro"]["paired_out"],
        "gates": gates,
    }


def _summarize_k1(complexes: List[Dict[str, Any]], out_key: str, top1_only: bool = False, n_boot: int = 2000) -> Dict[str, Any]:
    rows = []
    for c in complexes:
        for f in c["frames"]:
            if top1_only and (not f["af3_meta"]["is_platform_top"]):
                continue
            rows.append({
                "id": f"{c['source_record_id']}__s{f['sample']}",
                "complex_key": c["source_record_id"],
                "pdb_id": c["pdb_id"],
                "folder": c["batch"],
                "n_res": c["n_res"],
                "input": f["m_in"],
                "out": f[out_key],
                "out_fix": f[out_key],
            })
    return _summarize_k1_rows(rows, n_boot=n_boot)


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


def _zscore_list(xs: Sequence[float]) -> List[float]:
    arr = np.asarray(xs, dtype=np.float64)
    sd = float(np.std(arr))
    if sd < 1e-8:
        return [0.0] * len(xs)
    mu = float(np.mean(arr))
    return ((arr - mu) / sd).tolist()


def _summarize_k5(complexes: List[Dict[str, Any]], n_boot: int = 2000) -> Dict[str, Any]:
    nc = len(complexes)
    if nc == 0:
        return {"n_complexes": 0}

    mean5_blocks = [_agg_ms([f["m_in"] for f in c["frames"]]) for c in complexes]
    mean5_macro = _macro_blocks(mean5_blocks)

    csv_keys = ("csv_DockQ", "csv_iRMSD", "csv_LRMSD", "csv_fnat", "csv_F1")
    mean5_csv_blocks = [{k: sum(f["af3_meta"][k] for f in c["frames"]) / len(c["frames"]) for k in csv_keys} for c in complexes]

    def _eval_sel(idx_fn, m_key: str = "m_in", ref_blocks=None) -> Dict[str, Any]:
        blocks = []
        csv_rows = []
        for c in complexes:
            idx = idx_fn(c)
            fr = c["frames"][idx]
            blocks.append(_agg_ms([fr[m_key]]))
            csv_rows.append({k: fr["af3_meta"][k] for k in csv_keys})
        macro = _macro_blocks(blocks)
        csv_macro = {k: sum(r[k] for r in csv_rows) / nc for k in csv_keys}
        paired_vs_mean5 = {
            k: paired_bootstrap_summary([s * (blocks[i][k] - mean5_blocks[i][k]) for i in range(nc)], n_boot=n_boot)
            for k, s in [("dockq", 1.0), ("dockq_f1", 1.0), ("irmsd", -1.0), ("lrmsd", -1.0), ("fnat", 1.0), ("fnat_precision", 1.0), ("bb_clash_30", -1.0)]
        }
        csv_paired_vs_mean5 = {
            "csv_DockQ": paired_bootstrap_summary([csv_rows[i]["csv_DockQ"] - mean5_csv_blocks[i]["csv_DockQ"] for i in range(nc)], n_boot=n_boot),
            "csv_iRMSD": paired_bootstrap_summary([-(csv_rows[i]["csv_iRMSD"] - mean5_csv_blocks[i]["csv_iRMSD"]) for i in range(nc)], n_boot=n_boot),
        }
        out = {
            "metrics": macro,
            "csv_official_metrics": csv_macro,
            "paired_vs_mean5": paired_vs_mean5,
            "csv_paired_vs_mean5": csv_paired_vs_mean5,
            "gates_vs_mean5": eval_anti_goodhart_gates({"complex_macro": {"input": mean5_macro, "out": macro}}),
        }
        if ref_blocks is not None:
            ref_macro = _macro_blocks(ref_blocks)
            out["paired_vs_ref"] = {
                k: paired_bootstrap_summary([s * (blocks[i][k] - ref_blocks[i][k]) for i in range(nc)], n_boot=n_boot)
                for k, s in [("dockq", 1.0), ("dockq_f1", 1.0), ("irmsd", -1.0), ("lrmsd", -1.0), ("bb_clash_30", -1.0)]
            }
            out["gates_vs_ref"] = eval_anti_goodhart_gates({"complex_macro": {"input": ref_macro, "out": macro}})
        return out

    def _qa_idx(c: Dict[str, Any]) -> int:
        perm = c["shuf_perm"]
        sc = c["shuf_scores"]
        return perm[max(range(len(perm)), key=lambda j: sc[j])]

    def _af3_plat_idx(c: Dict[str, Any]) -> int:
        return next(i for i, f in enumerate(c["frames"]) if f["af3_meta"]["is_platform_top"])

    def _hybrid_idx(c: Dict[str, Any]) -> int:
        z_af3 = _zscore_list([f["af3_meta"]["ranking_score_full_precision"] for f in c["frames"]])
        z_qa = _zscore_list([f["q_score"] for f in c["frames"]])
        comb = [a + b for a, b in zip(z_af3, z_qa)]
        return max(range(len(comb)), key=lambda i: comb[i])

    qa_blocks = [_agg_ms([c["frames"][_qa_idx(c)]["m_in"]]) for c in complexes]
    af3_blocks = [_agg_ms([c["frames"][_af3_plat_idx(c)]["m_in"]]) for c in complexes]
    hyb_blocks = [_agg_ms([c["frames"][_hybrid_idx(c)]["m_in"]]) for c in complexes]

    rankers = {
        "oracle_best5_dockq": _eval_sel(lambda c: max(range(5), key=lambda i: c["frames"][i]["m_in"]["dockq"]), "m_in"),
        "oracle_best5_csv_dockq": _eval_sel(lambda c: max(range(5), key=lambda i: c["frames"][i]["af3_meta"]["csv_DockQ"]), "m_in"),
        "mpnn_ll_cpx_union": _eval_sel(lambda c: max(range(5), key=lambda i: c["frames"][i]["mpnn_ll_union"]), "m_in"),
        "mpnn_ll_cpx_all": _eval_sel(lambda c: max(range(5), key=lambda i: c["frames"][i]["mpnn_ll_all"]), "m_in"),
        "mpnn_dl_bind_union": _eval_sel(lambda c: max(range(5), key=lambda i: c["frames"][i]["mpnn_dl_union"]), "m_in"),
        "qa_b_top1": _eval_sel(_qa_idx, "m_in"),
        "af3_platform_top1": _eval_sel(_af3_plat_idx, "m_in"),
        "af3_pair_iptm_top1": _eval_sel(lambda c: max(range(5), key=lambda i: c["frames"][i]["af3_meta"]["abag_chain_pair_iptm_mean"]), "m_in"),
        "af3_neg_pae_top1": _eval_sel(lambda c: max(range(5), key=lambda i: -c["frames"][i]["af3_meta"]["abag_pae_mean_A"]), "m_in"),
        "hybrid_z_af3_plus_qab_posthoc": _eval_sel(_hybrid_idx, "m_in", ref_blocks=af3_blocks),
        "unified_qab_fr_guard": _eval_sel(_qa_idx, "m_guard", ref_blocks=qa_blocks),
        "unified_qab_fr_gated": _eval_sel(_qa_idx, "m_gated", ref_blocks=qa_blocks),
        "unified_af3plat_fr_guard": _eval_sel(_af3_plat_idx, "m_guard", ref_blocks=af3_blocks),
        "unified_af3plat_fr_gated": _eval_sel(_af3_plat_idx, "m_gated", ref_blocks=af3_blocks),
        "unified_hybrid_fr_gated_posthoc": _eval_sel(_hybrid_idx, "m_gated", ref_blocks=hyb_blocks),
    }

    rhos_qa_dq, rhos_af3_dq, rhos_hyb_dq = [], [], []
    rhos_qa_ir, rhos_af3_ir = [], []
    for c in complexes:
        perm = c["shuf_perm"]
        sc_qa = c["shuf_scores"]
        sc_af3 = [c["frames"][p]["af3_meta"]["ranking_score_full_precision"] for p in perm]
        sc_hyb = [a + b for a, b in zip(_zscore_list(sc_af3), _zscore_list(sc_qa))]
        dqs = [c["frames"][p]["m_in"]["dockq"] for p in perm]
        nirs = [-c["frames"][p]["m_in"]["irmsd"] for p in perm]
        for lst, sc in [(rhos_qa_dq, sc_qa), (rhos_af3_dq, sc_af3), (rhos_hyb_dq, sc_hyb)]:
            rv = _spearman_1d(sc, dqs)
            if rv is not None:
                lst.append(rv)
        for lst, sc in [(rhos_qa_ir, sc_qa), (rhos_af3_ir, sc_af3)]:
            rv = _spearman_1d(sc, nirs)
            if rv is not None:
                lst.append(rv)

    return {
        "n_complexes": nc,
        "total_ties": sum(c["ties"] for c in complexes),
        "mean_of_5": mean5_macro,
        "mean_of_5_csv_official": {k: sum(b[k] for b in mean5_csv_blocks) / nc for k in csv_keys},
        "rankers": rankers,
        "spearman_rho": {
            "qa_b_dockq": sum(rhos_qa_dq) / max(1, len(rhos_qa_dq)),
            "af3_rank_dockq": sum(rhos_af3_dq) / max(1, len(rhos_af3_dq)),
            "hybrid_dockq": sum(rhos_hyb_dq) / max(1, len(rhos_hyb_dq)),
            "qa_b_neg_irmsd": sum(rhos_qa_ir) / max(1, len(rhos_qa_ir)),
            "af3_rank_neg_irmsd": sum(rhos_af3_ir) / max(1, len(rhos_af3_ir)),
        },
    }


def main() -> None:
    """CLI entry point for external zero-shot AlphaFold 3 ranking and refinement evaluation."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(CODE_ROOT / "runs/force_equi_qa_20261205/af3_dedup_bundle.pkl.gz"))
    ap.add_argument("--dedup-ref", default=str(CODE_ROOT / "runs/force_equi_qa_20261205/train_val_dedup_ref.json"))
    ap.add_argument("--qa-ckpt", default=str(CODE_ROOT / "runs/force_equi_qa_20261205/qa_b/checkpoints/best.pt"))
    ap.add_argument("--fr-ckpt", default=str(CODE_ROOT / "runs/force_equi_qa_20261205/fr_d2/checkpoints/best.pt"))
    ap.add_argument("--prep-dir", default=str(CODE_ROOT / "runs/arm_c_jit_fape_official_20261203/data_prep"))
    ap.add_argument("--gpus", default="0,1,3,4")
    ap.add_argument("--out-json", default=str(CODE_ROOT / "runs/force_equi_qa_20261205/af3_external_eval.json"))
    ap.add_argument("--from-cache", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    out_json = Path(args.out_json)
    raw_cache_p = out_json.parent / "_raw_af3_eval_cache.pt"
    seq_leak_p = out_json.parent / "af3_seq_leakage.json"

    with gzip.open(args.bundle, "rb") as gz:
        bundle = pickle.load(gz)
    dedup_ref = json.loads(Path(args.dedup_ref).read_text())

    # Parallel 16-worker exact seq-id audit BEFORE CUDA init
    seq_leak = compute_or_load_seq_leakage(bundle["records"], dedup_ref, seq_leak_p)
    gate0 = run_gate_af3_0(bundle["records"], dedup_ref)

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    assert 5 not in gpus, "NEVER touch tenant-occupied GPU 5!"

    if args.from_cache and raw_cache_p.exists():
        saved = torch.load(raw_cache_p, map_location="cpu", weights_only=False)
        all_cpx = saved["complexes"]
        f_clash_max = saved["f_clash_abs_max"]
        print(f"Loaded AF3 raw cache ({len(all_cpx)} complexes, f_clash_abs_max={f_clash_max:.3f}) -> {raw_cache_p}", flush=True)
    else:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = []
        for k, gid in enumerate(gpus):
            tmp_p = str(out_json.parent / f"_tmp_af3_eval_g{gid}.pt")
            p = ctx.Process(target=_worker, args=(gid, k, len(gpus), args.bundle, args.qa_ckpt, args.fr_ckpt, args.prep_dir, tmp_p, q))
            p.start()
            procs.append(p)

        all_cpx = []
        f_clash_max = 0.0
        for _ in gpus:
            gid, tp, err = q.get()
            if err is not None:
                for pp in procs:
                    pp.terminate()
                raise RuntimeError(f"Worker GPU {gid} failed:\n{err}")
            part = torch.load(tp, map_location="cpu", weights_only=False)
            all_cpx.extend(part["complexes"])
            f_clash_max = max(f_clash_max, float(part["f_clash_abs_max"]))
            Path(tp).unlink(missing_ok=True)
        for pp in procs:
            pp.join()

        all_cpx.sort(key=lambda x: x["source_record_id"])
        torch.save({"complexes": all_cpx, "f_clash_abs_max": f_clash_max}, raw_cache_p)
        print(f"Saved AF3 raw cache ({len(all_cpx)} complexes, f_clash_abs_max={f_clash_max:.3f}) -> {raw_cache_p}", flush=True)

    assert f_clash_max > 0.0, "f_clash_loc was zero on AF3 decoys!"
    total_ties = sum(c["ties"] for c in all_cpx)
    assert total_ties == 0, f"Detected {total_ties} score ties on AF3!"

    for c in all_cpx:
        sl = seq_leak[c["source_record_id"]]
        c["is_ag_dup_90"] = bool(sl["is_ag_dup_90"])
        c["is_near_dup_90"] = bool(sl["is_near_dup_90"])
        c["max_ab_id_vs_train833"] = sl["max_ab_id_vs_train833"]
        c["max_ag_id_vs_train833"] = sl["max_ag_id_vs_train833"]

    m_in_dq = [f["m_in"]["dockq"] for c in all_cpx for f in c["frames"]]
    csv_dq = [f["af3_meta"]["csv_DockQ"] for c in all_cpx for f in c["frames"]]
    m_in_ir = [f["m_in"]["irmsd"] for c in all_cpx for f in c["frames"]]
    csv_ir = [f["af3_meta"]["csv_iRMSD"] for c in all_cpx for f in c["frames"]]
    metric_parity = {
        "pearson_dockq_bb_vs_csv_dockq2": _pearson_1d(m_in_dq, csv_dq),
        "spearman_dockq_bb_vs_csv_dockq2": _spearman_1d(m_in_dq, csv_dq),
        "pearson_irmsd_bb_vs_csv_irmsd": _pearson_1d(m_in_ir, csv_ir),
        "mean_abs_diff_irmsd": float(np.mean(np.abs(np.asarray(m_in_ir) - np.asarray(csv_ir)))),
    }
    print("[Metric Parity bb vs official DockQ2]", json.dumps(metric_parity), flush=True)

    cpx_439 = all_cpx
    cpx_430 = [c for c in all_cpx if not c["in_val68"]]
    cpx_strict = [c for c in cpx_430 if not c["in_roles_train1310"]]
    cpx_nnd = [c for c in cpx_430 if not c["is_near_dup_90"]]
    cpx_nov = [c for c in cpx_430 if not c["is_ag_dup_90"]]
    cpx_seen = [c for c in cpx_430 if c["is_ag_dup_90"]]
    cpx_vhh = [c for c in cpx_430 if c["ab_modality"] == "VHH"]
    cpx_vhvl = [c for c in cpx_430 if c["ab_modality"] != "VHH"]
    cpx_test519 = [c for c in cpx_430 if c["in_test519"]]

    def _run_subset(sub: List[Dict[str, Any]], n_boot: int) -> Dict[str, Any]:
        if not sub:
            return {"n_complexes": 0}
        return {
            "n_complexes": len(sub),
            "k1_all5": {
                "raw": _summarize_k1(sub, "m_raw", top1_only=False, n_boot=n_boot),
                "guard_only": _summarize_k1(sub, "m_guard", top1_only=False, n_boot=n_boot),
                "gated_002": _summarize_k1(sub, "m_gated", top1_only=False, n_boot=n_boot),
            },
            "k1_af3_platform_top1": {
                "raw": _summarize_k1(sub, "m_raw", top1_only=True, n_boot=n_boot),
                "guard_only": _summarize_k1(sub, "m_guard", top1_only=True, n_boot=n_boot),
                "gated_002": _summarize_k1(sub, "m_gated", top1_only=True, n_boot=n_boot),
            },
            "k5": _summarize_k5(sub, n_boot=n_boot),
        }

    g_map = {0: "0.0", 1: "1.0", 2: "0.5", 3: "0.25"}
    guard_gammas = {v: 0 for v in g_map.values()}
    gated_gammas = {v: 0 for v in g_map.values()}
    for c in cpx_430:
        for f in c["frames"]:
            guard_gammas[g_map[f["guard_gamma_idx"]]] += 1
            gated_gammas[g_map[f["gated_gamma_idx"]]] += 1

    strata_specs = [
        ("incorrect_lt_0.23", 0.0, 0.23),
        ("refinable_ge_0.23", 0.23, 1.01),
        ("acceptable_0.23_0.49", 0.23, 0.49),
        ("medium_0.49_0.80", 0.49, 0.80),
        ("high_0.80_1.01", 0.80, 1.01),
    ]
    capri_bins_mean5 = {}
    capri_bins_top1 = {}
    for lbl, lo, hi in strata_specs:
        sub_m5 = [c for c in cpx_430 if lo <= (sum(f["m_in"]["dockq"] for f in c["frames"]) / 5.0) < hi]
        capri_bins_mean5[lbl] = _run_subset(sub_m5, n_boot=1000)
        sub_t1 = [c for c in cpx_430 if lo <= next(f["m_in"]["dockq"] for f in c["frames"] if f["af3_meta"]["is_platform_top"]) < hi]
        capri_bins_top1[lbl] = _run_subset(sub_t1, n_boot=1000)

    leak_counts_430 = {
        "n_430": len(cpx_430),
        "n_strict_disjoint_roles_train1310": len(cpx_strict),
        "n_non_near_dup_90": len(cpx_nnd),
        "n_novel_ag_lt90": len(cpx_nov),
        "n_seen_ag_gt90": len(cpx_seen),
        "n_vhh": len(cpx_vhh),
        "n_vh_vl": len(cpx_vhvl),
        "n_in_test519": len(cpx_test519),
    }

    out = {
        "bundle_stats": {**bundle["stats"], **leak_counts_430},
        "gate_af3_0": gate0,
        "metric_parity": metric_parity,
        "f_clash_abs_max": f_clash_max,
        "qa_ckpt": args.qa_ckpt,
        "fr_ckpt": args.fr_ckpt,
        "elapsed_sec": time.time() - t_all,
        "gamma_counts_dedup_430": {"guard_only": guard_gammas, "gated_002": gated_gammas},
        "subsets": {
            "af3_dedup_430": _run_subset(cpx_430, 2000),
            "af3_dedup_439": _run_subset(cpx_439, 2000),
            "af3_strict_disjoint": _run_subset(cpx_strict, 2000),
            "af3_non_near_dup_90": _run_subset(cpx_nnd, 2000),
            "af3_novel_ag_lt90": _run_subset(cpx_nov, 2000),
            "af3_seen_ag_gt90": _run_subset(cpx_seen, 1000),
            "af3_vhh": _run_subset(cpx_vhh, 1000),
            "af3_vh_vl": _run_subset(cpx_vhvl, 2000),
            "af3_in_test519": _run_subset(cpx_test519, 1000),
        },
        "capri_quality_bins_dedup_430": capri_bins_mean5,
        "capri_bins_by_af3_top1": capri_bins_top1,
    }
    atomic_json(out_json, out)

    for sname in ("af3_dedup_430", "af3_strict_disjoint", "af3_novel_ag_lt90", "af3_vhh"):
        s = out["subsets"][sname]
        print(f"=== {sname} (N={s['n_complexes']}) ===", flush=True)
        for kn in ("raw", "guard_only", "gated_002"):
            kr = s["k1_all5"][kn]
            cm = kr["complex_macro"]
            o, inp = cm["out"], cm["input"]
            dp = kr["paired_out"]["dockq"]
            print(f"  K=1 All5 {kn:10s}: Dq={o['dockq']:.4f}({o['dockq']-inp['dockq']:+.4f}, p={dp.get('p_value_norm',1):.2e}) iR={o['irmsd']:.4f}({o['irmsd']-inp['irmsd']:+.4f}) BB30={o['bb_clash_30']:.3f}({inp['bb_clash_30']:.3f}) g={kr['gates']['n_gates']}/4", flush=True)
        krp = s["k1_af3_platform_top1"]["gated_002"]
        cmp_p = krp["complex_macro"]
        op, ip = cmp_p["out"], cmp_p["input"]
        print(f"  K=1 PlatTop gated : Dq={op['dockq']:.4f}({op['dockq']-ip['dockq']:+.4f}, p={krp['paired_out']['dockq'].get('p_value_norm',1):.2e}) BB30={op['bb_clash_30']:.3f}({ip['bb_clash_30']:.3f})", flush=True)
        k5 = s["k5"]
        m5 = k5["mean_of_5"]
        print(f"  K=5 Mean-5        : Dq={m5['dockq']:.4f} DqF1={m5['dockq_f1']:.4f} iR={m5['irmsd']:.4f} BB30={m5['bb_clash_30']:.3f} | csvDq={k5['mean_of_5_csv_official']['csv_DockQ']:.4f}", flush=True)
        for rname in ("mpnn_ll_cpx_union", "qa_b_top1", "af3_platform_top1", "hybrid_z_af3_plus_qab_posthoc", "unified_qab_fr_gated", "unified_af3plat_fr_gated", "unified_hybrid_fr_gated_posthoc"):
            ro = k5["rankers"][rname]
            rm = ro["metrics"]
            cm_dq = ro["csv_official_metrics"]["csv_DockQ"]
            print(f"  K=5 {rname:31s}: Dq={rm['dockq']:.4f}({rm['dockq']-m5['dockq']:+.4f}) iR={rm['irmsd']:.4f}({rm['irmsd']-m5['irmsd']:+.4f}) BB30={rm['bb_clash_30']:.3f} | csvDq={cm_dq:.4f}", flush=True)
    print(f"Saved AF3 external report in {out['elapsed_sec']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
