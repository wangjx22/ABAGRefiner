#!/usr/bin/env python3
"""Locked single-pass Test evaluation across all 519 complexes (5,190 frames)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dhn_jit.data.abag_dataset import SingleDecoyABAGDataset  # noqa: E402
from dhn_jit.data.pdb_io import match_reference_backbone, parse_backbone_pdb  # noqa: E402
from dhn_jit.geometry.se3 import build_gt_interface_mask  # noqa: E402
from dhn_jit.models.bridge_refiner import DHNJiTRefiner, DualEMA  # noqa: E402
from dhn_jit.training.recovery import atomic_json  # noqa: E402
from prior_cache_utils import PriorFeatureStore  # noqa: E402
from eval_metrics_v2 import (  # noqa: E402
    K_IFACE,
    compute_single_metrics,
    repair_cn_bonds,
    summarize_eval_rows,
)


def sha256_file(path: Path) -> str:
    """Return the hexadecimal SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_test_complex(args: Tuple[str, List[Dict[str, Any]]]) -> Tuple[str, List[Dict[str, Any]], str | None]:
    ck, rows = args
    first = rows[0]
    heavy = list(first["heavy_chains"])
    light = list(first["light_chains"])
    antigen = list(first["antigen_chains"])
    allowed = heavy + light + antigen
    try:
        ds = SingleDecoyABAGDataset.__new__(SingleDecoyABAGDataset)
        ds.anchor_mode = "ab_framework"
        ds.entries = rows
        ds.base_dir = Path("/")
        reference = parse_backbone_pdb(Path(first["gt_pdb"]), allowed_chains=allowed)
        out_items: List[Dict[str, Any]] = []
        base_res_ids = None
        gt = None
        gt_mask = None
        for idx in range(len(rows)):
            comp = parse_backbone_pdb(Path(rows[idx]["decoy_pdb"]), allowed_chains=allowed)
            rec = ds._build_input_record(idx, comp)
            if base_res_ids is None or comp.res_ids != base_res_ids:
                base_res_ids = comp.res_ids
                gt, gt_mask = match_reference_backbone(comp.res_ids, reference)
            out_items.append({
                "id": rows[idx]["id"],
                "complex_key": ck,
                "pdb_id": rows[idx]["pdb_id"],
                "folder": rows[idx]["folder"],
                "decoys": rec["decoys"].numpy(),
                "aatype": rec["aatype"].numpy(),
                "chain_type": rec["chain_type"].numpy(),
                "cdr_mask": rec["cdr_mask"].numpy(),
                "anchor_mask": rec["anchor_mask"].numpy(),
                "peptide_bond_mask": rec["peptide_bond_mask"].numpy(),
                "valid_mask": torch.ones(rec["num_residues"], dtype=torch.bool).numpy(),
                "gt": gt.numpy(),
                "gt_mask": gt_mask.numpy(),
                "chain_ids": rec["template_meta"]["chain_ids"],
                "num_residues": rec["num_residues"],
            })
        return ck, out_items, None
    except Exception as exc:
        return ck, [], f"{type(exc).__name__}: {exc}"


def _collate_eval(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    B = len(items)
    max_n = max(int(it["num_residues"]) for it in items)
    decoys = torch.zeros((B, 1, max_n, 4, 3), dtype=torch.float32)
    gt = torch.zeros((B, max_n, 4, 3), dtype=torch.float32)
    aatype = torch.full((B, max_n), 21, dtype=torch.long)
    chain_type = torch.zeros((B, max_n), dtype=torch.long)
    cdr_mask = torch.zeros((B, max_n), dtype=torch.bool)
    anchor_mask = torch.zeros((B, max_n), dtype=torch.bool)
    peptide_bond_mask = torch.zeros((B, max(max_n - 1, 0)), dtype=torch.bool)
    valid_mask = torch.zeros((B, max_n), dtype=torch.bool)
    gt_mask = torch.zeros((B, max_n), dtype=torch.bool)
    has_plm = "plm_feat" in items[0]
    plm_feat = (
        torch.zeros((B, max_n, int(items[0]["plm_feat"].shape[-1])), dtype=items[0]["plm_feat"].dtype)
        if has_plm
        else None
    )

    def _t(v):
        return torch.from_numpy(v) if not torch.is_tensor(v) else v
    for b, it in enumerate(items):
        n = int(it["num_residues"])
        decoys[b, :, :n] = _t(it["decoys"])
        gt[b, :n] = _t(it["gt"])
        aatype[b, :n] = _t(it["aatype"])
        chain_type[b, :n] = _t(it["chain_type"])
        cdr_mask[b, :n] = _t(it["cdr_mask"])
        anchor_mask[b, :n] = _t(it["anchor_mask"])
        if n > 1:
            peptide_bond_mask[b, : n - 1] = _t(it["peptide_bond_mask"])
        valid_mask[b, :n] = _t(it["valid_mask"])
        gt_mask[b, :n] = _t(it["gt_mask"])
        if plm_feat is not None:
            plm_feat[b, :n] = _t(it["plm_feat"])

    batch = {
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
        "peptide_bond_mask": peptide_bond_mask,
        "valid_mask": valid_mask,
        "gt_mask": gt_mask,
    }
    if plm_feat is not None:
        batch["plm_feat"] = plm_feat
    return batch


def _gpu_eval_worker(gpu_id: int, ckpt_path: str, prep_dir_str: str, items_shard: List[Dict[str, Any]], batch_size: int, out_q: Any) -> None:
    device = torch.device(f"cuda:{gpu_id}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    model = DHNJiTRefiner(cfg).to(device).eval()
    model.load_state_dict(ckpt["model"], strict=True)
    ema = DualEMA(model)
    ema.load_state_dict(ckpt["ema"])
    ema.copy_to(model, which=1)

    ode_steps = int(cfg["bridge"]["ode_steps"])
    ode_method = str(cfg["bridge"]["ode_method"])

    pcfg = cfg.get("plm", {}) or {}
    prior_store = None
    if bool(pcfg.get("enabled", False)):
        sources = list(pcfg.get("feature_sources") or [])
        if not sources:
            layer_val = int(pcfg.get("layer", 29))
            sources = ["esm2_layer_m1" if layer_val == -1 else f"esm2_layer_{layer_val}"]
        prior_store = PriorFeatureStore(Path(prep_dir_str), "test", sources)
        assert prior_store.feature_dim == int(pcfg["feature_dim"])

    items_sorted = sorted(items_shard, key=lambda x: (int(x["num_residues"]), x["id"]))
    if prior_store is not None:
        for it in items_sorted:
            it["plm_feat"] = prior_store.get_feature(it["complex_key"], it["id"], int(it["num_residues"]))
    frame_rows: List[Dict[str, Any]] = []
    with torch.no_grad():
        for start in range(0, len(items_sorted), batch_size):
            batch = _collate_eval(items_sorted[start : start + batch_size])
            bdev = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model.refine_batch(bdev, num_steps=ode_steps, method=ode_method)

            pred_all = out.refined_coords.float()
            fine_all = out.fine_interface_mask.bool()
            gt_all = bdev["gt"].float()
            inp_all = bdev["decoys"][:, 0].float()
            valid_all = bdev["valid_mask"].bool() & bdev["gt_mask"].bool()
            iface_all = build_gt_interface_mask(gt_all, bdev["chain_type"], bdev["gt_mask"], cutoff=K_IFACE).bool() & valid_all
            pb_all = bdev["peptide_bond_mask"].bool()
            ct_all = bdev["chain_type"]

            for b in range(gt_all.shape[0]):
                n_res = int(bdev["valid_mask"][b].sum().item())
                v0 = valid_all[b, :n_res]
                g0 = gt_all[b, :n_res]
                x0 = inp_all[b, :n_res]
                y0 = pred_all[b, :n_res]
                act0 = fine_all[b, :n_res] & v0
                i0 = iface_all[b, :n_res]
                ct0 = ct_all[b, :n_res]
                pb0 = pb_all[b, : max(n_res - 1, 0)]
                cids = bdev["chain_ids"][b]
                yfix0 = repair_cn_bonds(y0, act0, pb0, v0, d0=1.33)
                frame_rows.append({
                    "id": bdev["id"][b],
                    "complex_key": bdev["complex_key"][b],
                    "pdb_id": bdev["pdb_id"][b],
                    "folder": bdev["folder"][b],
                    "n_res": n_res,
                    "input": compute_single_metrics(x0, g0, v0, i0, pb0, ct0, cids, aatype=bdev['aatype'][b, :n_res]),
                    "out": compute_single_metrics(y0, g0, v0, i0, pb0, ct0, cids, aatype=bdev['aatype'][b, :n_res]),
                    "out_fix": compute_single_metrics(yfix0, g0, v0, i0, pb0, ct0, cids, aatype=bdev['aatype'][b, :n_res]),
                })
    out_q.put((gpu_id, frame_rows))


def main() -> None:
    """CLI entry point for locked test-set multi-decoy evaluation."""
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(CODE_ROOT / "runs/arm_c_jit_fape_official_20261203"))
    ap.add_argument("--prep-dir", default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    if args.prep_dir:
        prep_dir = Path(args.prep_dir)
    elif (run_dir / "data_prep").exists():
        prep_dir = run_dir / "data_prep"
    else:
        prep_dir = CODE_ROOT / "runs/arm_c_jit_fape_official_20261203/data_prep"
    ckpt_meta = json.loads((run_dir / "checkpoints.json").read_text())
    best_ckpt = (run_dir / "checkpoints" / ckpt_meta["best_ckpt"]).resolve()
    actual_sha = sha256_file(best_ckpt)
    assert actual_sha == ckpt_meta["best_ckpt_sha256"], f"SHA mismatch: {actual_sha} != {ckpt_meta['best_ckpt_sha256']}"

    man_path = prep_dir / "manifest_test_LOCKED.json"
    man_rows = json.loads(man_path.read_text())
    by_ck: Dict[str, List[Dict[str, Any]]] = {}
    for r in man_rows:
        by_ck.setdefault(r["complex_key"], []).append(r)

    print(f"[Locked Test] Parsing {len(by_ck)} complexes ({len(man_rows)} frames) with 16 workers...", flush=True)
    all_items: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        for ck, items, err in ex.map(_parse_test_complex, sorted(by_ck.items()), chunksize=8):
            if err is not None:
                skipped.append({"complex_key": ck, "error": err})
            else:
                all_items.extend(items)
    print(f"[Locked Test] Parsed {len(all_items)} frames, skipped={len(skipped)}", flush=True)
    if skipped:
        print("  Skipped:", skipped[:5], flush=True)

    # Split evenly across all available GPUs (round-robin stride balances complex lengths)
    n_gpus = torch.cuda.device_count()
    assert n_gpus >= 1
    shards = [all_items[i::n_gpus] for i in range(n_gpus)]

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_gpu_eval_worker, args=(gid, str(best_ckpt), str(prep_dir), shard, args.batch_size, q))
        for gid, shard in enumerate(shards) if shard
    ]
    for p in procs:
        p.start()
    all_frame_rows: List[Dict[str, Any]] = []
    for _ in procs:
        _, part = q.get()
        all_frame_rows.extend(part)
    for p in procs:
        p.join()
        assert p.exitcode == 0, f"Worker exited with {p.exitcode}"

    full_summary = summarize_eval_rows(all_frame_rows, n_boot=2000)

    # Join with leakage_audit.json for sequence-redundancy stratification
    leak = json.loads((prep_dir / "leakage_audit.json").read_text())
    leak_map = {x["complex_key"]: x for x in leak["test_per_complex"]}
    for c in full_summary["per_complex"]:
        lk = leak_map.get(c["complex_key"], {})
        c["max_ab_id_vs_train"] = lk.get("max_ab_id_vs_train", None)
        c["max_ag_id_vs_train"] = lk.get("max_ag_id_vs_train", None)
        c["is_near_dup_90"] = bool(lk.get("is_near_dup_90", False))
        c["is_ag_dup_90"] = bool(lk.get("is_ag_dup_90", False))

    non_near_dup_keys = {c["complex_key"] for c in full_summary["per_complex"] if not c["is_near_dup_90"]}
    novel_ag_keys = {c["complex_key"] for c in full_summary["per_complex"] if not c["is_ag_dup_90"]}

    non_near_dup_summary = summarize_eval_rows(
        [r for r in all_frame_rows if r["complex_key"] in non_near_dup_keys], n_boot=2000
    )
    novel_ag_summary = summarize_eval_rows(
        [r for r in all_frame_rows if r["complex_key"] in novel_ag_keys], n_boot=2000
    )

    test_report = {
        "provenance": {
            "best_update": ckpt_meta["best_update"],
            "best_ckpt": ckpt_meta["best_ckpt"],
            "best_ckpt_sha256": actual_sha,
            "manifest_test_path": str(man_path),
            "manifest_test_sha256": sha256_file(man_path),
            "n_gpus_used": len(procs),
            "skipped_complexes": skipped,
            "elapsed_s": round(time.time() - t0, 2),
        },
        "full_test": {
            "complex_macro": full_summary["complex_macro"],
            "frame_macro": full_summary["frame_macro"],
            "quality_bins": full_summary["quality_bins"],
        },
        "non_near_dup_90": {
            "complex_macro": non_near_dup_summary["complex_macro"],
            "quality_bins": non_near_dup_summary["quality_bins"],
        },
        "novel_antigen_le90": {
            "complex_macro": novel_ag_summary["complex_macro"],
            "quality_bins": novel_ag_summary["quality_bins"],
        },
        "per_complex": full_summary["per_complex"],
    }
    atomic_json(run_dir / "test_eval.json", test_report)

    cm = full_summary["complex_macro"]
    print("=== LOCKED TEST RESULTS (519 ok complexes) ===", flush=True)
    print(f"Input  : DockQ={cm['input']['dockq']:.4f} iRMSD={cm['input']['irmsd']:.3f} LRMSD={cm['input']['lrmsd']:.3f} Fnat={cm['input']['fnat']:.3f} C-N={cm['input']['cn_rmse_gt']:.4f}", flush=True)
    print(f"Out    : DockQ={cm['out']['dockq']:.4f} iRMSD={cm['out']['irmsd']:.3f} LRMSD={cm['out']['lrmsd']:.3f} Fnat={cm['out']['fnat']:.3f} C-N={cm['out']['cn_rmse_gt']:.4f}", flush=True)
    print(f"OutFix : DockQ={cm['out_fix']['dockq']:.4f} iRMSD={cm['out_fix']['irmsd']:.3f} LRMSD={cm['out_fix']['lrmsd']:.3f} Fnat={cm['out_fix']['fnat']:.3f} C-N={cm['out_fix']['cn_rmse_gt']:.4f}", flush=True)
    print(f"Paired ΔDockQ(out): {cm['paired_out']['dockq']['mean']:+.4f} CI95={cm['paired_out']['dockq']['ci95']} win={cm['paired_out']['dockq']['n_pos']}/{cm['n_complexes']} p={cm['paired_out']['dockq']['p_value_norm']:.2e}", flush=True)
    print(f"Done in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
