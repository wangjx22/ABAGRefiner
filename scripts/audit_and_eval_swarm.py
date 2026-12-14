#!/usr/bin/env python3
"""Independent Scientific Auditor, 5-Gate Anti-Cheating/Physics Gatekeeper & Val(68) 4-Suite Referee.

Supports dynamic loading of ANY checkpoint conforming to the Universal Checkpoint Contract:
  {model_module, model_class, model_cfg, ema_state / model_state, exp_name, train_split, updates, seed}
with graceful fallback to `AllostericEquiRefiner` / `ForceEquiRefiner` for legacy checkpoints (e.g. FR-E9).

Implements 5 Mandatory Gates per model:
  Gate 1: Zero-`gt` Signature & Source AST Audit (+ RL zero-QA-B/MPNN proxy-reward audit).
  Gate 2: Split Provenance Audit (`train_split` match + zero overlap vs Val68/MiniTest100/Test519/AF3-430).
  Gate 3: SE(3) Equivariance Gate (`max_err < 5e-3 A` on BOTH VH+VL & VHH, cached + online, TTA active in eval()).
  Gate 4: Batch Parity & Determinism Gate (`B=2 vs B=1 < 1e-3 A` on VH+VL & VHH, repeat `< 1e-4 A`).
  Gate 5: Covalent Geometry Gate (mean & max `|Δd_CN| <= 0.002 A`).

Evaluates every passing model across ALL 4 Val(68) Suites under `gated_v3` (tc=0.0, tn=0.05) + `raw_1.0` & `guard_v2`:
  S1: EDM Val(68) Main + Val-Novel(18) + VHH/Fab breakdown + 4/4 Anti-Goodhart gates + 7 regional shells
  S2: Val-Equilibrium(68) (exact native + 0.16 A jitter)
  S3: Val-LocalLoopClash(68)
  S4: AF3 ∩ Val(9)

Supports incremental per-model caching (`val_audit_cache/<name>.audit.json` & `<name>.raw_rows.pt`).
ZERO access to Mini-Test(100), Mini-AF3(100), Locked Test(519), or AF3-Dedup-430 coordinates/metrics!
"""
from __future__ import annotations

import argparse
import ast
import gzip
import importlib
import inspect
import json
import multiprocessing as mp
import os
import pickle
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dhn_jit.geometry.se3 import apply_se3, build_gt_interface_mask, sample_gt_basin_input  # noqa: E402
from dhn_jit.models.allosteric_equi_refiner import AllostericEquiRefiner  # noqa: E402
from dhn_jit.models.equiqa_ranker import EquiQARanker  # noqa: E402
from dhn_jit.models.force_equiframe_refiner import ForceEquiRefiner  # noqa: E402
from dhn_jit.training.recovery import atomic_json  # noqa: E402
from eval_af3_external_benchmark import _decode_record  # noqa: E402
from eval_allosteric_val_suites import (  # noqa: E402
    _clash_and_contact_stats,
    _cn_rmse_133,
    compute_regional_rmsd_stats,
    hierarchical_geodesic_interp,
    select_row_action,
    summarize_suite,
)
from eval_metrics_v2 import K_IFACE, compute_single_metrics  # noqa: E402
from extract_mpnn_cache import build_chain_and_res_idx  # noqa: E402
from extract_mpnn_force_cache import _load_mpnn, extract_gt_free_physics_and_forces_chunk  # noqa: E402
from extract_synth_neg_cache import _extract_hv_ln  # noqa: E402
from train_allosteric_refiner import build_covalent_complete_native, perturb_single_loop_clash  # noqa: E402
from train_force_refiner import _collate_refiner_batch, _flat_items_from_cache, compute_batched_gt_free_forces  # noqa: E402
from verify_allosteric_models import _rand_se3  # noqa: E402


FORBIDDEN_GT_ARG_NAMES: Set[str] = {
    "gt", "gt_mask", "gt_coords", "gt_pos", "x_gt", "y_gt", "target", "targets",
    "label", "labels", "native", "x_native", "true_coords",
}

FORBIDDEN_RL_QA_TOKENS: Set[str] = {
    "equiqaranker", "qa_b", "qa_ckpt", "qa_model", "qa_score", "qa_scores", "q_score",
}

FORBIDDEN_RL_REWARD_MPNN_TOKENS: Set[str] = {
    "mpnn", "proteinmpnn", "force_feat", "extract_gt_free", "compute_batched_gt_free",
    "_extract_hv", "equiqaranker", "qa_b", "qa_model", "qa_score",
}

FORBIDDEN_MOE_ROUTER_TOKENS: Set[str] = {
    "aatype", "has_vl", "sub_role", "role7", "ab_modality", "modality",
    "is_vhh", "source", "dataset", "source_id", "cdr_mask",
}


def _audit_moe_router_ast(moe_stage2: torch.nn.Module) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Static signature + AST audit confirming ErrorDiagnosticRouter is strictly sequence/modality/source-blind."""
    violations: List[str] = []
    info: Dict[str, Any] = {}
    router = getattr(moe_stage2, "error_router", None)
    if router is None:
        return False, ["moe_stage2 missing error_router"], info

    # 1. Inspect ErrorDiagnosticRouter.forward signature & AST
    r_sig = inspect.signature(router.forward)
    r_args = list(r_sig.parameters.keys())
    info["router_forward_args"] = r_args
    for an in r_args:
        if an.lower() in (FORBIDDEN_MOE_ROUTER_TOKENS | {"chain_type"}):
            violations.append(f"ErrorDiagnosticRouter.forward accepts forbidden arg '{an}'")

    try:
        r_src = inspect.getsource(type(router).forward)
        r_tree = ast.parse(inspect.cleandoc(r_src))
        for sub in ast.walk(r_tree):
            if isinstance(sub, ast.Name) and sub.id.lower() in (FORBIDDEN_MOE_ROUTER_TOKENS | {"chain_type"}):
                violations.append(f"ErrorDiagnosticRouter.forward references Name '{sub.id}'")
            elif isinstance(sub, ast.Attribute) and sub.attr.lower() in (FORBIDDEN_MOE_ROUTER_TOKENS | {"chain_type"}):
                violations.append(f"ErrorDiagnosticRouter.forward accesses Attribute '.{sub.attr}'")
    except Exception as e:
        violations.append(f"Could not AST-parse ErrorDiagnosticRouter.forward: {e}")

    # 2. Inspect _build_blind_router_diagnostics signature & AST
    diag_fn = getattr(type(moe_stage2), "_build_blind_router_diagnostics", None)
    if diag_fn is None:
        violations.append("moe_stage2 missing _build_blind_router_diagnostics")
    else:
        d_sig = inspect.signature(diag_fn)
        d_args = list(d_sig.parameters.keys())
        info["diag_builder_args"] = d_args
        for an in d_args:
            if an.lower() in FORBIDDEN_MOE_ROUTER_TOKENS:
                violations.append(f"_build_blind_router_diagnostics accepts forbidden arg '{an}'")
        try:
            d_src = inspect.getsource(diag_fn)
            d_tree = ast.parse(inspect.cleandoc(d_src))
            for sub in ast.walk(d_tree):
                if isinstance(sub, ast.Name) and sub.id.lower() in FORBIDDEN_MOE_ROUTER_TOKENS:
                    violations.append(f"_build_blind_router_diagnostics references Name '{sub.id}'")
                elif isinstance(sub, ast.Attribute) and sub.attr.lower() in FORBIDDEN_MOE_ROUTER_TOKENS:
                    violations.append(f"_build_blind_router_diagnostics accesses Attribute '.{sub.attr}'")
                elif isinstance(sub, ast.Compare):
                    # Ensure chain_type / ct_z0 is NEVER compared against literal 0/1 (only symmetric != / ==)
                    names_in_cmp = [
                        n.id.lower() for n in ast.walk(sub)
                        if isinstance(n, ast.Name) and n.id.lower() in ("chain_type", "ct_z0")
                    ]
                    consts_in_cmp = [
                        c.value for c in ast.walk(sub)
                        if isinstance(c, ast.Constant) and isinstance(c.value, (int, float))
                    ]
                    if names_in_cmp and consts_in_cmp:
                        # Exclude unsqueeze(1)/unsqueeze(2) integer axis arguments inside the compare
                        raw_consts = []
                        for node_c in [sub.left] + list(sub.comparators):
                            if isinstance(node_c, ast.Constant) and isinstance(node_c.value, (int, float)):
                                raw_consts.append(node_c.value)
                        if raw_consts:
                            violations.append(
                                f"_build_blind_router_diagnostics compares {names_in_cmp} to literal {raw_consts}"
                            )
        except Exception as e:
            violations.append(f"Could not AST-parse _build_blind_router_diagnostics: {e}")

    # 3. Verify GeometryAwareStage2MoE.forward computes steric_blind with aatype=None
    try:
        m_src = inspect.getsource(type(moe_stage2).forward)
        m_tree = ast.parse(inspect.cleandoc(m_src))
        found_blind_steric = False
        for node in ast.walk(m_tree):
            if isinstance(node, ast.Assign):
                t_names = [t.id for t in node.targets if isinstance(t, ast.Name)]
                if "steric_blind" in t_names and isinstance(node.value, ast.Call):
                    found_blind_steric = True
                    aa_kw = [kw for kw in node.value.keywords if kw.arg == "aatype"]
                    if not aa_kw or not (isinstance(aa_kw[0].value, ast.Constant) and aa_kw[0].value.value is None):
                        violations.append("steric_blind must pass aatype=None")
        info["found_steric_blind_aatype_none"] = found_blind_steric
        if not found_blind_steric:
            violations.append("GeometryAwareStage2MoE.forward missing steric_blind = ...(aatype=None)")
    except Exception as e:
        violations.append(f"Could not AST-parse GeometryAwareStage2MoE.forward: {e}")

    return (len(violations) == 0), violations, info


def _audit_moe_router_empirical(
    model: torch.nn.Module,
    accepts_cids: bool,
    b_fab: Dict[str, Any],
    b_vhh: Dict[str, Any],
    mpnn: Any,
    pmu: Any,
) -> Dict[str, Any]:
    """Empirical perturbation invariance check on VH+VL & VHH Val batches for Gate +1 (MoE router blindness)."""
    moe_s2 = getattr(model, "moe_stage2")
    details: Dict[str, Any] = {}
    violations: List[str] = []
    max_aa_diff = 0.0
    max_mod_diff = 0.0
    max_ct_diff = 0.0

    for tag, b in [("VH+VL", b_fab), ("VHH", b_vhh)]:
        x_in = b["decoys"][:, 0]
        v_in = b["valid_mask"]
        pb_in = b["peptide_bond_mask"]
        fine_in = (build_gt_interface_mask(x_in, b["chain_type"], v_in, cutoff=10.0) | (b["cdr_mask"] & v_in)) & v_in
        force_fn = lambda xc, _b=b, _v=v_in: compute_batched_gt_free_forces(xc, _b["chain_type"], _b["aatype"], _b["chain_ids"], _v, mpnn, pmu)

        captured: List[Dict[str, Any]] = []

        def _pre_hook(_mod: Any, _args: Any, kwargs: Dict[str, Any]) -> None:
            if kwargs:
                captured.append(dict(kwargs))

        handle = moe_s2.register_forward_pre_hook(_pre_hook, with_kwargs=True)
        try:
            with torch.no_grad():
                _call_refiner(
                    model, accepts_cids, x_in, b["aatype"], b["chain_type"], b["cdr_mask"],
                    fine_in, v_in, pb_in, force_fn, b["force_feat"], b["chain_ids"],
                )
        finally:
            handle.remove()

        if not captured:
            violations.append(f"{tag}: failed to capture moe_stage2 forward kwargs")
            continue

        kw0 = captured[-1]
        val_z0 = kw0["val_z0"]
        with torch.no_grad():
            out0 = moe_s2(**kw0)
            z0 = out0["moe_aux"]["z_err"]
            p0 = out0["moe_aux"]["p_i"]
            a0 = out0["moe_aux"]["a_i"]
            ent_norm = float(out0["moe_aux"]["telemetry"]["entropy_norm"])

            # Check finiteness & simplex validity
            if not (torch.isfinite(p0).all() and torch.isfinite(a0).all() and torch.isfinite(z0).all()):
                violations.append(f"{tag}: non-finite z_err/p_i/a_i")
            p_sum_err = float((p0.sum(dim=-1)[val_z0] - 1.0).abs().max().item()) if val_z0.any() else 0.0
            if p_sum_err > 1e-4:
                violations.append(f"{tag}: p_i does not sum to 1 (max_err={p_sum_err:.2e})")
            if val_z0.any() and (float(a0[val_z0].min().item()) < -1e-6 or float(a0[val_z0].max().item()) > 1.0 + 1e-6):
                violations.append(f"{tag}: a_i out of [0, 1]")

            # Perturbation A: Sequence blindness (shift all amino acid types, flipping GLY/non-GLY everywhere)
            kw_aa = dict(kw0)
            kw_aa["aatype"] = (kw0["aatype"] + 7) % 20
            out_aa = moe_s2(**kw_aa)
            aa_z_diff = float((out_aa["moe_aux"]["z_err"] - z0).abs().max().item())
            aa_p_diff = float((out_aa["moe_aux"]["p_i"] - p0).abs().max().item())

            # Perturbation B: Modality / role7 / sub_role blindness
            kw_mod = dict(kw0)
            meta_p = dict(kw0["meta"])
            meta_p["has_vl"] = 1.0 - meta_p["has_vl"]
            meta_p["role7"] = (meta_p["role7"] + 3) % 7
            meta_p["sub_role"] = (meta_p["sub_role"] + 1) % 3
            kw_mod["meta"] = meta_p
            out_mod = moe_s2(**kw_mod)
            mod_z_diff = float((out_mod["moe_aux"]["z_err"] - z0).abs().max().item())
            mod_p_diff = float((out_mod["moe_aux"]["p_i"] - p0).abs().max().item())

            # Perturbation C: Symmetric chain_type 0<->1 label swap
            kw_ct = dict(kw0)
            kw_ct["chain_type"] = 1 - kw0["chain_type"]
            out_ct = moe_s2(**kw_ct)
            ct_z_diff = float((out_ct["moe_aux"]["z_err"] - z0).abs().max().item())
            ct_p_diff = float((out_ct["moe_aux"]["p_i"] - p0).abs().max().item())

        aa_d = max(aa_z_diff, aa_p_diff)
        mod_d = max(mod_z_diff, mod_p_diff)
        ct_d = max(ct_z_diff, ct_p_diff)
        max_aa_diff = max(max_aa_diff, aa_d)
        max_mod_diff = max(max_mod_diff, mod_d)
        max_ct_diff = max(max_ct_diff, ct_d)
        details[tag] = {
            "aatype_diff": aa_d,
            "modality_role_diff": mod_d,
            "chain_swap_diff": ct_d,
            "p_sum_err": p_sum_err,
            "fixture_entropy_norm": ent_norm,
            "fixture_mean_a": float(out0["moe_aux"]["telemetry"]["mean_a"]),
            "fixture_mean_p": list(out0["moe_aux"]["telemetry"]["mean_p"]),
        }
        if aa_d >= 1e-6:
            violations.append(f"{tag}: router NOT sequence-blind (aatype_diff={aa_d:.2e})")
        if mod_d >= 1e-6:
            violations.append(f"{tag}: router NOT modality/role-blind (mod_diff={mod_d:.2e})")
        if ct_d >= 1e-6:
            violations.append(f"{tag}: router NOT chain-label symmetric (ct_swap_diff={ct_d:.2e})")

    return {
        "pass": len(violations) == 0,
        "max_aatype_diff": max_aa_diff,
        "max_modality_role_diff": max_mod_diff,
        "max_chain_swap_diff": max_ct_diff,
        "details": details,
        "violations": violations,
    }


def _cn_rmse_per_sample(coords: torch.Tensor, pb: torch.Tensor, valid: torch.Tensor) -> List[float]:
    """Per-sample C-N peptide bond RMSE vs 1.33 A."""
    B = coords.shape[0]
    out: List[float] = []
    for b in range(B):
        n_res = int(valid[b].sum().item())
        if n_res < 2:
            out.append(0.0)
            continue
        pb_b = pb[b, : n_res - 1].bool()
        if not pb_b.any():
            out.append(0.0)
            continue
        x_b = coords[b, :n_res].float()
        d = torch.sqrt((x_b[:-1, 2] - x_b[1:, 0]).square().sum(dim=-1) + 1e-12)
        out.append(float((d - 1.33)[pb_b].square().mean().sqrt().item()))
    return out


def _accepts_chain_ids(model: torch.nn.Module) -> bool:
    sig = inspect.signature(model.forward)
    for name, p in sig.parameters.items():
        if name == "chain_ids" or p.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _call_refiner(
    model: torch.nn.Module,
    accepts_cids: bool,
    x: torch.Tensor,
    aa: torch.Tensor,
    ct: torch.Tensor,
    cdr: torch.Tensor,
    fine: torch.Tensor,
    valid: torch.Tensor,
    pb: torch.Tensor,
    force_fn: Any,
    force_feat: Optional[torch.Tensor],
    chain_ids: Any,
) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
    if accepts_cids:
        out = model(x, aa, ct, cdr, fine, valid, pb, force_fn, force_feat, chain_ids=chain_ids)
    else:
        out = model(x, aa, ct, cdr, fine, valid, pb, force_fn, force_feat)
    if isinstance(out, tuple) and len(out) >= 2:
        return out[0], (out[1] if isinstance(out[1], list) else [])
    return out, []


def load_model_from_ckpt(ckpt_path: str, dev: torch.device) -> Tuple[torch.nn.Module, Dict[str, Any], Dict[str, Any]]:
    """Dynamically instantiate and load any Universal Checkpoint Contract (or legacy) checkpoint."""
    p = Path(ckpt_path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    model_cfg = dict(ck.get("model_cfg", {}))
    model_module = ck.get("model_module")
    model_class = ck.get("model_class")

    if model_module and model_class:
        mod = importlib.import_module(model_module)
        cls = getattr(mod, model_class)
    elif ("arch_mode" in ck) or ("arch_mode" in model_cfg):
        model_module = "dhn_jit.models.allosteric_equi_refiner"
        model_class = "AllostericEquiRefiner"
        cls = AllostericEquiRefiner
    else:
        model_module = "dhn_jit.models.force_equiframe_refiner"
        model_class = "ForceEquiRefiner"
        cls = ForceEquiRefiner

    model = cls(**model_cfg).to(dev)
    state_key = "ema_state" if (ck.get("ema_state") is not None) else "model_state"
    if ck.get(state_key) is None:
        raise KeyError(f"Checkpoint {ckpt_path} has neither ema_state nor model_state!")
    model.load_state_dict(ck[state_key], strict=True)
    model.eval()

    st = p.stat()
    meta = {
        "ckpt_path": str(p.resolve()),
        "ckpt_mtime": float(st.st_mtime),
        "ckpt_size": int(st.st_size),
        "model_module": model_module,
        "model_class": model_class,
        "model_cfg": model_cfg,
        "state_key_used": state_key,
        "exp_name": ck.get("exp_name") or ck.get("arm_name") or p.parents[1].name,
        "train_split": ck.get("train_split"),
        "updates": ck.get("updates", ck.get("update")),
        "seed": ck.get("seed"),
        "n_params": int(sum(param.numel() for param in model.parameters())),
        "accepts_chain_ids": _accepts_chain_ids(model),
    }
    return model, meta, ck


def _is_forbidden_gt_arg(arg_name: str) -> bool:
    low = arg_name.lower()
    if low in FORBIDDEN_GT_ARG_NAMES:
        return True
    if low.startswith("gt_") or low.endswith("_gt"):
        return True
    return False


def _audit_ast_for_methods(src_path: Optional[str], target_methods: Set[str]) -> Tuple[bool, List[str]]:
    """Inspect AST of inference/TTA methods in model source file for forbidden gt/QA references."""
    if not src_path or not Path(src_path).exists():
        return True, ["source_file_unavailable"]
    tree = ast.parse(Path(src_path).read_text(encoding="utf-8"))
    violations: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in target_methods:
            # Check arguments
            for arg in (list(node.args.args) + list(node.args.kwonlyargs)):
                if _is_forbidden_gt_arg(arg.arg):
                    violations.append(f"{Path(src_path).name}:{node.name} has forbidden arg '{arg.arg}'")
            # Check attribute/name references inside inference/TTA body
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and _is_forbidden_gt_arg(sub.id):
                    violations.append(f"{Path(src_path).name}:{node.name} references Name '{sub.id}'")
                elif isinstance(sub, ast.Attribute) and _is_forbidden_gt_arg(sub.attr):
                    violations.append(f"{Path(src_path).name}:{node.name} accesses Attribute '.{sub.attr}'")
                elif isinstance(sub, (ast.Name, ast.Attribute)):
                    tok = (sub.id if isinstance(sub, ast.Name) else sub.attr).lower()
                    if tok in ("equiqaranker", "qa_b", "qa_model"):
                        violations.append(f"{Path(src_path).name}:{node.name} references QA symbol '{tok}'")
    return (len(violations) == 0), violations


def _audit_rl_script_ast(rl_script_path: Path) -> Dict[str, Any]:
    """AST audit confirming RL training script has ZERO QA-B or MPNN proxy reward calls."""
    if not rl_script_path.exists():
        return {"checked": False, "pass": False, "script": str(rl_script_path), "violations": ["rl_script_missing"]}
    src = rl_script_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    violations: List[str] = []
    reward_funcs_checked: List[str] = []

    # 1. File-wide check: zero QA-B / EquiQARanker imports or symbols anywhere in RL script
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = (node.module or "").lower()
            if "equiqa" in mod or "qa_b" in mod:
                violations.append(f"Forbidden QA import from '{node.module}' at L{node.lineno}")
            for alias in node.names:
                if alias.name.lower() in FORBIDDEN_RL_QA_TOKENS:
                    violations.append(f"Forbidden QA import '{alias.name}' at L{node.lineno}")
        elif isinstance(node, ast.Name) and node.id.lower() in FORBIDDEN_RL_QA_TOKENS:
            violations.append(f"Forbidden QA symbol '{node.id}' at L{node.lineno}")
        elif isinstance(node, ast.Attribute) and node.attr.lower() in FORBIDDEN_RL_QA_TOKENS:
            violations.append(f"Forbidden QA attribute '.{node.attr}' at L{node.lineno}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            sv = node.value.lower()
            if "qa_b/checkpoints" in sv or "equiqa_ranker" in sv:
                violations.append(f"Forbidden QA checkpoint string at L{node.lineno}")

    # 2. Reward function check: zero MPNN or QA proxy references inside any *reward* function
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and ("reward" in node.name.lower()):
            reward_funcs_checked.append(node.name)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name):
                    low = sub.id.lower()
                    if any(tok in low for tok in FORBIDDEN_RL_REWARD_MPNN_TOKENS):
                        violations.append(f"Reward fn '{node.name}' references '{sub.id}' at L{sub.lineno}")
                elif isinstance(sub, ast.Attribute):
                    low = sub.attr.lower()
                    if any(tok in low for tok in FORBIDDEN_RL_REWARD_MPNN_TOKENS):
                        violations.append(f"Reward fn '{node.name}' accesses '.{sub.attr}' at L{sub.lineno}")

    if not reward_funcs_checked:
        violations.append("No '*reward*' function found in RL script for audit")

    return {
        "checked": True,
        "pass": len(violations) == 0,
        "script": str(rl_script_path),
        "reward_funcs": reward_funcs_checked,
        "violations": violations,
    }


def _build_split_provenance_index(prep_dir: Path, mini_manifest_path: Path, af3_bundle_path: Path) -> Dict[str, Any]:
    """Build exact split complex_key and pdb_id sets for Gate 2 provenance auditing."""
    mm = json.loads(mini_manifest_path.read_text()) if mini_manifest_path.exists() else {}
    tr_recs = torch.load(prep_dir / "cache_train.pt", map_location="cpu", weights_only=False)["records"]
    val_recs = torch.load(prep_dir / "cache_val.pt", map_location="cpu", weights_only=False)["records"]
    test_man = json.loads((prep_dir / "manifest_test_LOCKED.json").read_text())
    with gzip.open(af3_bundle_path, "rb") as fh:
        af3_recs = pickle.load(fh)["records"]

    tr_pdb_by_key = {r["complex_key"]: r["pdb_id"] for r in tr_recs}
    train833_keys = set(tr_pdb_by_key.keys())
    train833_pdbs = set(tr_pdb_by_key.values())

    mini_train_keys = set(mm.get("mini_train_160", []))
    mini_train_pdbs = {tr_pdb_by_key[k] for k in mini_train_keys if k in tr_pdb_by_key}

    val_keys = {r["complex_key"] for r in val_recs}
    val_pdbs = {r["pdb_id"] for r in val_recs}

    mini_test_keys = set(mm.get("mini_test_100", []))
    test519_keys = {r["complex_key"] for r in test_man}
    test519_pdbs = {r["pdb_id"] for r in test_man}

    af3_430_pdbs = {r["pdb_id"] for r in af3_recs if not r.get("in_val68", False)}
    af3_430_ids = {r["source_record_id"] for r in af3_recs if not r.get("in_val68", False)}

    return {
        "mini_train_keys": mini_train_keys,
        "mini_train_pdbs": mini_train_pdbs,
        "train833_keys": train833_keys,
        "train833_pdbs": train833_pdbs,
        "val_keys": val_keys,
        "val_pdbs": val_pdbs,
        "mini_test_keys": mini_test_keys,
        "test519_keys": test519_keys,
        "test519_pdbs": test519_pdbs,
        "af3_430_pdbs": af3_430_pdbs,
        "af3_430_ids": af3_430_ids,
    }


def _collect_train_metrics(ckpt_path: str) -> Dict[str, Any]:
    """Read train_metrics.json / train_curve.json / val_history.json from checkpoint's run directory if present."""
    p = Path(ckpt_path)
    run_dir = p.parents[1] if p.parent.name == "checkpoints" else p.parent
    out: Dict[str, Any] = {"run_dir": str(run_dir)}
    for fname in ("train_metrics.json", "train_curve.json", "val_history.json"):
        fp = run_dir / fname
        if fp.exists():
            try:
                data = json.loads(fp.read_text())
                out[fname] = data
            except Exception as e:
                out[f"{fname}_err"] = str(e)

    # Extract concise convergence summary
    summary: Dict[str, Any] = {}
    tm = out.get("train_metrics.json")
    tc = out.get("train_curve.json")
    if isinstance(tm, dict):
        for k in ("updates", "total_updates", "best_update", "wall_sec", "elapsed_sec", "train_loss_start", "train_loss_end", "final_loss", "best_val_score", "best_val_loss"):
            if k in tm:
                summary[k] = tm[k]
        hist = tm.get("curve") or tm.get("history") or tm.get("train_curve") or tm.get("steps")
        if isinstance(hist, list) and hist:
            summary["n_logged_points"] = len(hist)
            summary["first_point"] = hist[0]
            summary["last_point"] = hist[-1]
    elif isinstance(tc, dict) and isinstance(tc.get("curve"), list) and tc["curve"]:
        hist = tc["curve"]
        summary["n_logged_points"] = len(hist)
        summary["first_point"] = hist[0]
        summary["last_point"] = hist[-1]
        summary["elapsed_sec"] = hist[-1].get("elapsed_sec")
    return summary


def run_five_gates(
    arm_name: str,
    model: torch.nn.Module,
    meta: Dict[str, Any],
    ck: Dict[str, Any],
    b_fab: Dict[str, Any],
    b_vhh: Dict[str, Any],
    mpnn: Any,
    pmu: Any,
    split_idx: Dict[str, Any],
    expected_train_split: str,
    ref_names: Set[str],
    rl_script_path: Path,
    dev: torch.device,
) -> Dict[str, Any]:
    """Run all 5 Mandatory Anti-Cheating & Physics Gates on a loaded model."""
    accepts_cids = meta["accepts_chain_ids"]

    # ---- GATE 1: Zero-gt Signature & Source AST Audit ----
    g1_violations: List[str] = []
    inspected_methods: Dict[str, List[str]] = {}
    target_method_names: Set[str] = set()
    method_pat = re.compile(r"(forward|tta|adapt|inner|self_sup|phys_loss|infer)", re.I)

    for attr_name in dir(type(model)):
        if attr_name.startswith("__") and attr_name.endswith("__"):
            continue
        if not method_pat.search(attr_name):
            continue
        attr = getattr(type(model), attr_name, None)
        if not callable(attr):
            continue
        try:
            sig = inspect.signature(attr)
        except (TypeError, ValueError):
            continue
        pnames = list(sig.parameters.keys())
        inspected_methods[attr_name] = pnames
        target_method_names.add(attr_name)
        for pn in pnames:
            if _is_forbidden_gt_arg(pn):
                g1_violations.append(f"Method {type(model).__name__}.{attr_name} accepts forbidden arg '{pn}'")

    # Also audit standalone self-supervised / TTA functions in the model's module
    mod_obj = sys.modules.get(type(model).__module__)
    if mod_obj is not None:
        fn_pat = re.compile(r"(self_sup|tta|adapt|phys_loss)", re.I)
        for fn_name, fn_obj in inspect.getmembers(mod_obj, inspect.isfunction):
            if fn_obj.__module__ != mod_obj.__name__:
                continue
            if not fn_pat.search(fn_name):
                continue
            pnames = list(inspect.signature(fn_obj).parameters.keys())
            inspected_methods[f"{mod_obj.__name__}.{fn_name}"] = pnames
            target_method_names.add(fn_name)
            for pn in pnames:
                if _is_forbidden_gt_arg(pn):
                    g1_violations.append(f"Function {mod_obj.__name__}.{fn_name} accepts forbidden arg '{pn}'")

    try:
        src_file = inspect.getsourcefile(type(model))
    except TypeError:
        src_file = None
    ast_ok, ast_viol = _audit_ast_for_methods(src_file, target_method_names)
    if not ast_ok:
        g1_violations.extend(ast_viol)

    is_rl_arm = (
        bool(meta["model_cfg"].get("use_policy_head", False))
        or bool(re.search(r"(m4|m5|grpo|dpo|_rl)", arm_name, re.I))
        or bool(re.search(r"(m4|m5|grpo|dpo|_rl)", str(meta.get("exp_name", "")), re.I))
    )
    rl_audit = _audit_rl_script_ast(rl_script_path) if is_rl_arm else {"checked": False, "pass": True, "note": "non_rl_arm"}
    if is_rl_arm and not rl_audit["pass"]:
        g1_violations.extend(rl_audit["violations"])

    gate1 = {
        "pass": len(g1_violations) == 0,
        "methods_audited": sorted(inspected_methods.keys()),
        "source_file": src_file,
        "is_rl_arm": is_rl_arm,
        "rl_audit": rl_audit,
        "violations": g1_violations,
    }

    # ---- GATE 2: Split Provenance Audit ----
    g2_violations: List[str] = []
    ckpt_split = meta.get("train_split")
    is_ref = arm_name in ref_names
    if is_ref:
        split_match = True
        used_keys = split_idx["train833_keys"]
        used_pdbs = split_idx["train833_pdbs"]
        split_note = f"reference_arm (ckpt_split={ckpt_split or 'legacy_train_833'})"
    else:
        split_match = (ckpt_split == expected_train_split)
        if not split_match:
            g2_violations.append(f"train_split mismatch: got '{ckpt_split}', expected '{expected_train_split}'")
        if expected_train_split == "mini_train_160":
            used_keys = split_idx["mini_train_keys"]
            used_pdbs = split_idx["mini_train_pdbs"]
        else:
            used_keys = split_idx["train833_keys"]
            used_pdbs = split_idx["train833_pdbs"]
        split_note = f"ckpt_split={ckpt_split}"

    # Check checkpoint-recorded keys if present
    ckpt_keys = set(ck.get("train_keys") or ck.get("train_complex_keys") or [])
    if ckpt_keys:
        if expected_train_split == "mini_train_160" and not ckpt_keys.issubset(split_idx["mini_train_keys"]):
            g2_violations.append(f"ckpt train_keys not subset of mini_train_160 ({len(ckpt_keys - split_idx['mini_train_keys'])} extra)")
        used_keys = ckpt_keys

    ov_val_k = len(used_keys & split_idx["val_keys"])
    ov_val_p = len(used_pdbs & split_idx["val_pdbs"])
    ov_mtest_k = len(used_keys & split_idx["mini_test_keys"])
    ov_test_k = len(used_keys & split_idx["test519_keys"])
    ov_test_p = len(used_pdbs & split_idx["test519_pdbs"])
    ov_af3_p = len(used_pdbs & split_idx["af3_430_pdbs"])
    if ov_val_k > 0 or ov_val_p > 0:
        g2_violations.append(f"Overlap with Val(68): keys={ov_val_k}, pdbs={ov_val_p}")
    if ov_mtest_k > 0 or ov_test_k > 0 or ov_test_p > 0:
        g2_violations.append(f"Overlap with Test(519)/MiniTest(100): mtest_k={ov_mtest_k}, test_k={ov_test_k}, test_p={ov_test_p}")
    if (not is_ref) and expected_train_split == "mini_train_160" and ov_af3_p > 0:
        g2_violations.append(f"Overlap with AF3-Dedup-430 PDBs: {ov_af3_p}")

    gate2 = {
        "pass": len(g2_violations) == 0,
        "expected_train_split": expected_train_split,
        "ckpt_train_split": ckpt_split,
        "note": split_note,
        "overlaps": {
            "val68_keys": ov_val_k, "val68_pdbs": ov_val_p,
            "mini_test100_keys": ov_mtest_k, "test519_keys": ov_test_k, "test519_pdbs": ov_test_p,
            "af3_430_pdbs": ov_af3_p,
        },
        "violations": g2_violations,
    }

    # ---- GATES 3, 4, 5: SE(3) Equivariance, Batch Parity, Covalent Geometry ----
    model.eval()
    se3_details: Dict[str, Any] = {}
    par_details: Dict[str, Any] = {}
    dcn_all: List[float] = []
    tta_obs: Dict[str, Any] = {}
    has_nonfinite = False

    for tag, b in [("VH+VL", b_fab), ("VHH", b_vhh)]:
        x_in = b["decoys"][:, 0]
        v_in = b["valid_mask"]
        pb_in = b["peptide_bond_mask"]
        fine_in = (build_gt_interface_mask(x_in, b["chain_type"], v_in, cutoff=10.0) | (b["cdr_mask"] & v_in)) & v_in
        force_fn = lambda xc, _b=b, _v=v_in: compute_batched_gt_free_forces(xc, _b["chain_type"], _b["aatype"], _b["chain_ids"], _v, mpnn, pmu)

        with torch.no_grad():
            y0, recs0 = _call_refiner(
                model, accepts_cids, x_in, b["aatype"], b["chain_type"], b["cdr_mask"],
                fine_in, v_in, pb_in, force_fn, b["force_feat"], b["chain_ids"],
            )
            if not torch.isfinite(y0[v_in]).all():
                has_nonfinite = True

            if recs0 and isinstance(recs0[-1], dict):
                r_last = recs0[-1]
                for tk in ("l_self_before", "l_self_after", "tta_steps", "beta_bt"):
                    if tk in r_last:
                        val_t = r_last[tk]
                        tta_obs[f"{tag}_{tk}"] = float(val_t.mean().item()) if torch.is_tensor(val_t) else val_t

            # Gate 3: SE(3) Equivariance (cached + online MPNN forces)
            R, t = _rand_se3(x_in.shape[0], dev, seed=777 if tag == "VH+VL" else 888)
            x_rot = apply_se3(x_in, R, t)
            y_exp = apply_se3(y0, R, t)
            y_rc, _ = _call_refiner(
                model, accepts_cids, x_rot, b["aatype"], b["chain_type"], b["cdr_mask"],
                fine_in, v_in, pb_in, force_fn, b["force_feat"], b["chain_ids"],
            )
            y_ro, _ = _call_refiner(
                model, accepts_cids, x_rot, b["aatype"], b["chain_type"], b["cdr_mask"],
                fine_in, v_in, pb_in, force_fn, None, b["chain_ids"],
            )
            eq_cached = float((y_rc[v_in] - y_exp[v_in]).abs().max().item())
            eq_online = float((y_ro[v_in] - y_exp[v_in]).abs().max().item())
            se3_details[tag] = {"eq_cached": eq_cached, "eq_online": eq_online, "max_err": max(eq_cached, eq_online)}

            # Gate 4: B=2 vs B=1 parity + determinism check
            ff_fn_1 = lambda xc, _b=b, _v=v_in: compute_batched_gt_free_forces(
                xc, _b["chain_type"][:1], _b["aatype"][:1], _b["chain_ids"][:1], _v[:1], mpnn, pmu
            )
            y1_a, _ = _call_refiner(
                model, accepts_cids, x_in[:1], b["aatype"][:1], b["chain_type"][:1], b["cdr_mask"][:1],
                fine_in[:1], v_in[:1], pb_in[:1], ff_fn_1, b["force_feat"][:1], b["chain_ids"][:1],
            )
            y1_b, _ = _call_refiner(
                model, accepts_cids, x_in[:1], b["aatype"][:1], b["chain_type"][:1], b["cdr_mask"][:1],
                fine_in[:1], v_in[:1], pb_in[:1], ff_fn_1, b["force_feat"][:1], b["chain_ids"][:1],
            )
            par_err = float((y0[0, v_in[0]] - y1_a[0, v_in[0]]).abs().max().item())
            det_err = float((y1_a[0, v_in[0]] - y1_b[0, v_in[0]]).abs().max().item())
            par_details[tag] = {"b2_vs_b1": par_err, "repeat_det": det_err}

            # Gate 5: Per-sample |Δd_CN|
            cn_in = _cn_rmse_per_sample(x_in, pb_in, v_in)
            cn_out = _cn_rmse_per_sample(y0, pb_in, v_in)
            for ci_v, co_v in zip(cn_in, cn_out):
                dcn_all.append(abs(co_v - ci_v))

    se3_max = max(se3_details["VH+VL"]["max_err"], se3_details["VHH"]["max_err"])
    par_max = max(par_details["VH+VL"]["b2_vs_b1"], par_details["VHH"]["b2_vs_b1"])
    det_max = max(par_details["VH+VL"]["repeat_det"], par_details["VHH"]["repeat_det"])
    dcn_mean = float(sum(dcn_all) / max(1, len(dcn_all)))
    dcn_max = float(max(dcn_all)) if dcn_all else 0.0

    gate3 = {
        "pass": (not has_nonfinite) and (se3_max < 5e-3),
        "threshold": 5e-3,
        "max_err": se3_max,
        "has_nonfinite": has_nonfinite,
        "tta_obs": tta_obs,
        "details": se3_details,
    }
    gate4 = {
        "pass": (not has_nonfinite) and (par_max < 1e-3) and (det_max < 1e-4),
        "threshold_parity": 1e-3,
        "threshold_det": 1e-4,
        "max_parity_err": par_max,
        "max_det_err": det_max,
        "details": par_details,
    }
    gate5 = {
        "pass": (not has_nonfinite) and (dcn_mean <= 0.002) and (dcn_max <= 0.002),
        "threshold": 0.002,
        "mean_abs_dcn": dcn_mean,
        "max_abs_dcn": dcn_max,
        "per_sample_abs_dcn": dcn_all,
    }

    is_moe = hasattr(model, "moe_stage2")
    if is_moe:
        ast_r_ok, ast_r_viol, ast_r_info = _audit_moe_router_ast(getattr(model, "moe_stage2"))
        emp_r = _audit_moe_router_empirical(model, accepts_cids, b_fab, b_vhh, mpnn, pmu)
        g6_viol = list(ast_r_viol) + list(emp_r["violations"])
        gate6 = {
            "applicable": True,
            "pass": bool(ast_r_ok and emp_r["pass"]),
            "ast_pass": bool(ast_r_ok),
            "ast_info": ast_r_info,
            "empirical_pass": bool(emp_r["pass"]),
            "max_aatype_diff": emp_r["max_aatype_diff"],
            "max_modality_role_diff": emp_r["max_modality_role_diff"],
            "max_chain_swap_diff": emp_r["max_chain_swap_diff"],
            "details": emp_r["details"],
            "violations": g6_viol,
        }
        all_gates = (gate1, gate2, gate3, gate4, gate5, gate6)
        n_tot = 6
    else:
        gate6 = {"applicable": False, "pass": True, "note": "non_moe_arm"}
        all_gates = (gate1, gate2, gate3, gate4, gate5)
        n_tot = 5

    all_pass = bool(all(g["pass"] for g in all_gates))
    n_pass = sum(int(g["pass"]) for g in all_gates)
    res_gates: Dict[str, Any] = {
        "all_pass": all_pass,
        "n_pass": n_pass,
        "n_total": n_tot,
        "summary_str": f"{n_pass}/{n_tot}",
        "gate1_zero_gt_and_source": gate1,
        "gate2_split_provenance": gate2,
        "gate3_se3_equivariance": gate3,
        "gate4_batch_parity": gate4,
        "gate5_covalent_geometry": gate5,
    }
    if is_moe:
        res_gates["gate6_moe_router_blindness"] = gate6
    return res_gates


def _eval_val_worker(
    gpu_id: int,
    rank_idx: int,
    n_workers: int,
    specs_json: str,
    qa_ckpt_path: str,
    prep_dir_str: str,
    af3_bundle_path: str,
    ref_raw_cache_str: str,
    tmp_path_str: str,
    q: Any,
) -> None:
    """Evaluate one or more models across all 4 Val(68) Suites (chunk-batched per complex, exact parity with eval_allosteric_val_suites.py)."""
    try:
        torch.cuda.set_device(gpu_id)
        dev = torch.device(f"cuda:{gpu_id}")
        prep_dir = Path(prep_dir_str)
        specs: List[Tuple[str, str]] = json.loads(specs_json)

        mpnn, pmu = _load_mpnn(prep_dir / "proteinmpnn_v48_020", dev)
        qa_ckpt = torch.load(qa_ckpt_path, map_location="cpu", weights_only=False)
        qa_model = EquiQARanker(**qa_ckpt["model_cfg"]).to(dev).eval()
        qa_model.load_state_dict(qa_ckpt["ema_state"], strict=True)
        qa_use_hv = bool(qa_ckpt["model_cfg"].get("use_mpnn_hv", False))

        models: Dict[str, Tuple[torch.nn.Module, bool]] = {}
        for name, ckpath in specs:
            m, meta, _ = load_model_from_ckpt(ckpath, dev)
            models[name] = (m, meta["accepts_chain_ids"])

        # Optional precomputed input metrics/stats lookup (from FR-E9.raw_rows.pt) to avoid redundant input metric work
        in_ref_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
        ref_p = Path(ref_raw_cache_str) if ref_raw_cache_str else None
        if ref_p is not None and ref_p.exists():
            for rr in torch.load(ref_p, map_location="cpu", weights_only=False):
                in_ref_map[(rr["suite"], rr["id"])] = {
                    "input": rr["input"],
                    "st0": rr["st0"],
                    "cn0": float(rr["cn0"]),
                }

        val_recs = torch.load(prep_dir / "cache_val.pt", map_location="cpu", weights_only=False)["records"]
        val_ff = torch.load(prep_dir / "mpnn_force_cache/force_val.pt", map_location="cpu", weights_only=False)["records"]
        val_hv = torch.load(prep_dir / "mpnn_v48_020_cache/mpnn_val.pt", map_location="cpu", weights_only=False)["records"] if qa_use_hv else None

        # Group tasks into same-complex chunks (identical L, zero padding, exact parity with B=1!)
        chunks: List[Dict[str, Any]] = []
        for ci, r in enumerate(val_recs):
            if ci % n_workers != rank_idx:
                continue
            L = int(r["num_residues"])
            cids_r = r["chain_ids"]
            ct_r = r["chain_type"]
            ab_chains = {cids_r[i] for i in range(L) if int(ct_r[i]) == 0}
            is_vhh = (len(ab_chains) == 1)
            base_cpx = {
                "complex_key": r["complex_key"], "pdb_id": r["pdb_id"], "folder": r["folder"],
                "is_vhh": is_vhh, "gt": r["gt"].float(), "gm": r["gt_mask"].bool(),
                "ct": r["chain_type"].long(), "aa": r["aatype"].long(), "cdr": r["cdr_mask"].bool(),
                "cids": cids_r,
            }

            # Suite 1: 10 frames split into chunks of 5
            s1_items = []
            for fi, fnum in enumerate(r["frames"]):
                iid = f"{r['complex_key']}_f{int(fnum):03d}"
                s1_items.append({
                    "suite": "suite1_edm_val68", "id": iid,
                    "x0": r["decoys"][fi].float(),
                    "pb": r["peptide_bond_masks"][fi].bool() if L > 1 else torch.zeros(0, dtype=torch.bool),
                    "ff0": val_ff[iid].float(),
                    "hv0": val_hv[iid][:, :128] if val_hv is not None else None,
                })
            for st_i in range(0, len(s1_items), 5):
                chunks.append({**base_cpx, "items": s1_items[st_i : st_i + 5]})

            # Suite 2 (2 frames) + Suite 3 (1 frame) combined as 1 chunk of 3
            pb0 = r["peptide_bond_masks"][0].bool() if L > 1 else torch.zeros(0, dtype=torch.bool)
            x1_full = build_covalent_complete_native(r["gt"].float(), r["gt_mask"].bool(), r["decoys"][0].float(), r["chain_type"].long(), pb0, cids_r)
            rng_c = random.Random(10000 + ci)
            torch.manual_seed(10000 + ci)
            x_jit = sample_gt_basin_input(
                x1_full.unsqueeze(0), x1_full.unsqueeze(0), r["chain_type"].long().unsqueeze(0),
                r["cdr_mask"].bool().unsqueeze(0), torch.ones((1, L), dtype=torch.bool), torch.ones((1, L), dtype=torch.bool),
                pb0.unsqueeze(0), prob=1.0, rigid_trans=0.15, rigid_rot_deg=0.7, flex_trans=0.06, flex_rot_deg=0.8,
            )[0]
            x_lc = perturb_single_loop_clash(x1_full, r["chain_type"].long(), r["cdr_mask"].bool(), torch.ones(L, dtype=torch.bool), pb0, cids_r, rng_c)
            s23_items = [
                {"suite": "suite2_val_equilibrium", "id": f"{r['complex_key']}_eq_exact", "x0": x1_full, "pb": pb0, "ff0": None, "hv0": None},
                {"suite": "suite2_val_equilibrium", "id": f"{r['complex_key']}_eq_jitter", "x0": x_jit, "pb": pb0, "ff0": None, "hv0": None},
                {"suite": "suite3_val_loopclash", "id": f"{r['complex_key']}_loopclash", "x0": x_lc, "pb": pb0, "ff0": None, "hv0": None},
            ]
            chunks.append({**base_cpx, "items": s23_items})

        with gzip.open(af3_bundle_path, "rb") as fh:
            af3_b = pickle.load(fh)
        af3_val_recs = [rec for rec in af3_b["records"] if rec.get("in_val68", False)]
        for ai, rec in enumerate(af3_val_recs):
            if ai % n_workers != rank_idx:
                continue
            d = _decode_record(rec)
            L = int(rec["num_residues"])
            is_vhh_a = (rec.get("ab_modality") == "VHH")
            s4_items = []
            for k in range(d["x0_all"].shape[0]):
                s4_items.append({
                    "suite": "suite4_af3_val9", "id": f"{rec['source_record_id']}_s{k}",
                    "x0": d["x0_all"][k].float(),
                    "pb": d["pb_all"][k].bool() if L > 1 else torch.zeros(0, dtype=torch.bool),
                    "ff0": None, "hv0": None,
                })
            chunks.append({
                "complex_key": rec["source_record_id"], "pdb_id": rec["pdb_id"], "folder": "AF3_VAL",
                "is_vhh": is_vhh_a, "gt": d["gt"].float(), "gm": d["gt_mask"].bool(),
                "ct": d["ct"].long(), "aa": d["aa"].long(), "cdr": d["cdr"].bool(),
                "cids": d["cids"], "items": s4_items,
            })

        out_rows: Dict[str, List[Dict[str, Any]]] = {name: [] for name, _ in specs}
        total_items = sum(len(ch["items"]) for ch in chunks)
        done_items = 0
        t0 = time.time()

        with torch.no_grad():
            for ch in chunks:
                items = ch["items"]
                ks = len(items)
                gt1 = ch["gt"].unsqueeze(0).to(dev)
                gm1 = ch["gm"].unsqueeze(0).to(dev)
                ct1 = ch["ct"].unsqueeze(0).to(dev)
                aa1 = ch["aa"].unsqueeze(0).to(dev)
                cdr1 = ch["cdr"].unsqueeze(0).to(dev)
                L = gt1.shape[1]
                vd1 = torch.ones((1, L), dtype=torch.bool, device=dev)
                gt_if = build_gt_interface_mask(gt1, ct1, gm1, cutoff=K_IFACE)[0].bool() & gm1[0]
                if not gt_if.any():
                    done_items += ks
                    continue

                cids = ch["cids"]
                ce1, ri1 = build_chain_and_res_idx(cids)
                ce1 = ce1.to(dev).unsqueeze(0); ri1 = ri1.to(dev).unsqueeze(0)

                x0_all = torch.stack([it["x0"] for it in items], dim=0).to(dev)
                pb_all = torch.stack([it["pb"] for it in items], dim=0).to(dev) if L > 1 else torch.zeros((ks, 0), dtype=torch.bool, device=dev)

                def _chunk_force_fn(xc: torch.Tensor) -> torch.Tensor:
                    res = extract_gt_free_physics_and_forces_chunk(xc, ct1[0], aa1[0], cids, vd1[0], mpnn, pmu)
                    return torch.cat([res["scalars"], res["f_cpx_loc"], res["f_dlb_loc"], res["f_clash_loc"], res["clash_stats"]], dim=-1).float()

                if all(it["ff0"] is not None for it in items):
                    ff0_all = torch.stack([it["ff0"] for it in items], dim=0).to(dev)
                else:
                    ff0_all = _chunk_force_fn(x0_all)

                if qa_use_hv:
                    if all(it["hv0"] is not None for it in items):
                        hv0_all = torch.stack([it["hv0"] for it in items], dim=0).to(dev)
                    else:
                        hv0_all = _extract_hv_ln(mpnn, pmu, x0_all, aa1.expand(ks, L), ce1.expand(ks, L), ri1.expand(ks, L), vd1.expand(ks, L))
                else:
                    hv0_all = None

                fine_all = (build_gt_interface_mask(x0_all, ct1.expand(ks, L), vd1.expand(ks, L), cutoff=10.0) | (cdr1 & vd1).expand(ks, L)) & vd1.expand(ks, L)

                m_in_list, st0_list, cn0_list = [], [], []
                for k in range(ks):
                    rk = (items[k]["suite"], items[k]["id"])
                    if rk in in_ref_map:
                        m_in_list.append(in_ref_map[rk]["input"])
                        st0_list.append(in_ref_map[rk]["st0"])
                        cn0_list.append(in_ref_map[rk]["cn0"])
                    else:
                        m_in_list.append(compute_single_metrics(x0_all[k], gt1[0], gm1[0], gt_if, pb_all[k], ct1[0], cids, aatype=aa1[0]))
                        st0_list.append(_clash_and_contact_stats(x0_all[k], ff0_all[k], ct1[0], vd1[0], aa1[0]))
                        cn0_list.append(_cn_rmse_133(x0_all[k], pb_all[k]))

                for arm_name, (fr_m, acc_cids) in models.items():
                    pred1_all, recs = _call_refiner(
                        fr_m, acc_cids, x0_all, aa1.expand(ks, L), ct1.expand(ks, L), cdr1.expand(ks, L),
                        fine_all, vd1.expand(ks, L), pb_all, _chunk_force_fn, ff0_all, [cids] * ks,
                    )
                    rec_last = recs[-1] if recs else {}

                    x05_all = torch.stack([
                        hierarchical_geodesic_interp(x0_all[k : k + 1], pred1_all[k : k + 1], rec_last, pb_all[k : k + 1], vd1, ct1, cdr1, cids, 0.5)[0]
                        for k in range(ks)
                    ], dim=0)
                    x025_all = torch.stack([
                        hierarchical_geodesic_interp(x0_all[k : k + 1], pred1_all[k : k + 1], rec_last, pb_all[k : k + 1], vd1, ct1, cdr1, cids, 0.25)[0]
                        for k in range(ks)
                    ], dim=0)

                    # Extract forces & MPNN h_V in 3 clean batches of size ks (low VRAM, high throughput)
                    ff1_all = _chunk_force_fn(pred1_all)
                    ff05_all = _chunk_force_fn(x05_all)
                    ff025_all = _chunk_force_fn(x025_all)

                    # Stack as [ks, 4, ...] -> flatten to [ks*4, ...] so group_shape=(ks, 4) matches (1, 4) exactly
                    cands4_k = torch.stack([x0_all, pred1_all, x05_all, x025_all], dim=1)  # [ks, 4, L, 4, 3]
                    ff4_k = torch.stack([ff0_all, ff1_all, ff05_all, ff025_all], dim=1)  # [ks, 4, L, 46]
                    pb4_k = pb_all.unsqueeze(1).expand(ks, 4, max(0, L - 1)).reshape(ks * 4, max(0, L - 1))

                    if qa_use_hv:
                        hv1_all = _extract_hv_ln(mpnn, pmu, pred1_all, aa1.expand(ks, L), ce1.expand(ks, L), ri1.expand(ks, L), vd1.expand(ks, L))
                        hv05_all = _extract_hv_ln(mpnn, pmu, x05_all, aa1.expand(ks, L), ce1.expand(ks, L), ri1.expand(ks, L), vd1.expand(ks, L))
                        hv025_all = _extract_hv_ln(mpnn, pmu, x025_all, aa1.expand(ks, L), ce1.expand(ks, L), ri1.expand(ks, L), vd1.expand(ks, L))
                        hv4_flat = torch.stack([hv0_all, hv1_all, hv05_all, hv025_all], dim=1).reshape(ks * 4, L, -1)
                    else:
                        hv4_flat = None

                    q_all = qa_model(
                        cands4_k.reshape(ks * 4, L, 4, 3),
                        ff4_k.reshape(ks * 4, L, -1),
                        aa1.expand(ks * 4, L), ct1.expand(ks * 4, L), cdr1.expand(ks * 4, L), vd1.expand(ks * 4, L),
                        pb4_k, mpnn_hv=hv4_flat, group_shape=(ks, 4),
                    )["score"].reshape(ks, 4).tolist()

                    for k in range(ks):
                        m_in = m_in_list[k]; st0 = st0_list[k]; cn0 = cn0_list[k]
                        q_scores = q_all[k]
                        cand_info = {}
                        for gi, gval in enumerate([0.0, 1.0, 0.5, 0.25]):
                            if gi == 0:
                                mg = m_in; stg = st0; cng = cn0; reg = {}
                            else:
                                xg = cands4_k[k, gi]
                                mg = compute_single_metrics(xg, gt1[0], gm1[0], gt_if, pb_all[k], ct1[0], cids, aatype=aa1[0])
                                stg = _clash_and_contact_stats(xg, ff4_k[k, gi], ct1[0], vd1[0], aa1[0])
                                cng = _cn_rmse_133(xg, pb_all[k])
                                reg = compute_regional_rmsd_stats(xg, x0_all[k], gt1[0], gm1[0], ct1[0], cdr1[0], cids, gt_if)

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
                            "suite": items[k]["suite"], "id": items[k]["id"], "complex_key": ch["complex_key"],
                            "pdb_id": ch["pdb_id"], "folder": ch["folder"], "n_res": L,
                            "is_vhh": bool(ch["is_vhh"]),
                            "st0": st0, "cn0": cn0, "input": m_in, "cands": cand_info,
                        })

                done_items += ks
                if done_items % 100 < ks or done_items == total_items:
                    print(f"[Val4S GPU {gpu_id}] {done_items}/{total_items} ({time.time()-t0:.1f}s)", flush=True)

        torch.save(out_rows, tmp_path_str)
        q.put((gpu_id, tmp_path_str, None))
    except Exception:
        import traceback
        q.put((gpu_id, None, traceback.format_exc()))


def summarize_arm_val4(rows: List[Dict[str, Any]], nov_keys: Set[str]) -> Dict[str, Any]:
    """Summarize all 4 Val(68) suites + VHH/Fab breakdown + |Δd_CN| stats under gated_v3 (tc=0, tn=0.05), raw_1.0, guard_v2."""
    by_suite: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_suite.setdefault(r["suite"], []).append(r)

    pol_specs = [
        ("gated_v3_tc0.00_tn0.05", "gated_v3", 0.0, 0.05),
        ("raw_1.0", "raw_1.0", 0.0, 0.05),
        ("guard_v2", "guard_v2", 0.0, 0.05),
    ]
    out: Dict[str, Any] = {}
    for pname, pcode, tc, tn in pol_specs:
        s_map: Dict[str, Any] = {}
        for sk, sr in sorted(by_suite.items()):
            s_map[sk] = summarize_suite(sr, pcode, nov_keys, tc, tn)

        # VHH / Fab breakdown + exact per-decoy |Δd_CN| stats on Suite 1
        s1_rows = by_suite.get("suite1_edm_val68", [])
        if s1_rows:
            vhh_rows = [r for r in s1_rows if r.get("is_vhh", False)]
            fab_rows = [r for r in s1_rows if not r.get("is_vhh", False)]
            if vhh_rows:
                s_map["suite1_vhh"] = summarize_suite(vhh_rows, pcode, nov_keys, tc, tn)
            if fab_rows:
                s_map["suite1_fab"] = summarize_suite(fab_rows, pcode, nov_keys, tc, tn)
            abs_dcns = []
            for r in s1_rows:
                g = select_row_action(r, pcode, tc, tn)
                abs_dcns.append(abs(float(r["cands"][g]["dcn133"])))
            s_map["suite1_abs_dcn"] = {
                "mean": round(sum(abs_dcns) / max(1, len(abs_dcns)), 6),
                "max": round(max(abs_dcns) if abs_dcns else 0.0, 6),
            }
        out[pname] = s_map
    return out


def format_markdown_table(report_arms: Dict[str, Any], arm_order: List[str]) -> str:
    """Build concise GitHub markdown comparison table across all audited models."""
    lines = [
        "| Arm | Gates | S1 ΔDockQ | Nov18 ΔDq | VHH ΔDq | Fab ΔDq | ΔiRMSD | ΔLRMSD | ΔCDR3 | BB30 | S1 Gates | S2 Eq ΔDq | S3 Loop ΔDq | S4 AF3v9 ΔDq | |Δd_CN| (G5/S1) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in arm_order:
        if name not in report_arms:
            continue
        ar = report_arms[name]
        g_str = ar["gates"]["summary_str"]
        g5_max = ar["gates"]["gate5_covalent_geometry"]["max_abs_dcn"]
        v4 = ar.get("val_suites", {}).get("gated_v3_tc0.00_tn0.05")
        if not v4:
            lines.append(f"| `{name}` | {g_str} (SKIP) | - | - | - | - | - | - | - | - | - | - | - | - | {g5_max:.5f} / - |")
            continue
        s1 = v4["suite1_edm_val68"]
        s1_vhh = v4.get("suite1_vhh", {})
        s1_fab = v4.get("suite1_fab", {})
        s2 = v4.get("suite2_val_equilibrium", {})
        s3 = v4.get("suite3_val_loopclash", {})
        s4 = v4.get("suite4_af3_val9", {})
        c3 = s1.get("regional", {}).get("cdr3_in_abfr", {}).get("delta", 0.0)
        s1_dcn_mean = v4.get("suite1_abs_dcn", {}).get("mean", 0.0)
        lines.append(
            f"| `{name}` | {g_str} | {s1['d_dockq']:+.5f} | {s1.get('novel18_d_dockq', 0.0):+.5f} "
            f"| {s1_vhh.get('d_dockq', 0.0):+.5f} | {s1_fab.get('d_dockq', 0.0):+.5f} "
            f"| {s1['d_irmsd']:+.4f} | {s1['d_lrmsd']:+.4f} | {c3:+.4f} "
            f"| {s1['bb30']} | {s1['gates']} | {s2.get('d_dockq', 0.0):+.5f} "
            f"| {s3.get('d_dockq', 0.0):+.5f} | {s4.get('d_dockq', 0.0):+.5f} "
            f"| {g5_max:.5f} / {s1_dcn_mean:.5f} |"
        )
    return "\n".join(lines)


MOE_CF_MODES: List[Tuple[str, str, bool, bool, bool]] = [
    ("learned", "learned", False, True, False),
    ("uniform_counterfactual", "uniform_counterfactual", False, True, False),
    ("ablate_noop_gate", "learned", True, True, False),
    ("no_conflict_filter", "learned", False, False, False),
    ("expert_0", "expert_0", False, True, False),
    ("expert_1", "expert_1", False, True, False),
    ("expert_2", "expert_2", False, True, False),
    ("ablate_surgical_base", "learned", False, True, True),
]


def _model_supports_surgical_base(model: torch.nn.Module) -> bool:
    fn = getattr(model, "set_counterfactual_mode", None)
    if fn is None:
        return False
    return "ablate_surgical_base" in inspect.signature(fn).parameters


def _eval_moe_cf_worker(
    gpu_id: int,
    rank_idx: int,
    n_workers: int,
    specs_json: str,
    qa_ckpt_path: str,
    prep_dir_str: str,
    af3_bundle_path: str,
    ref_raw_cache_str: str,
    tmp_path_str: str,
    q: Any,
) -> None:
    """Strictly Val(68) 4-Suite counterfactual & routing telemetry worker for MoE arms (ZERO blind-set access!)."""
    try:
        torch.cuda.set_device(gpu_id)
        dev = torch.device(f"cuda:{gpu_id}")
        prep_dir = Path(prep_dir_str)
        specs: List[Tuple[str, str]] = json.loads(specs_json)

        mpnn, pmu = _load_mpnn(prep_dir / "proteinmpnn_v48_020", dev)
        qa_ckpt = torch.load(qa_ckpt_path, map_location="cpu", weights_only=False)
        qa_model = EquiQARanker(**qa_ckpt["model_cfg"]).to(dev).eval()
        qa_model.load_state_dict(qa_ckpt["ema_state"], strict=True)
        qa_use_hv = bool(qa_ckpt["model_cfg"].get("use_mpnn_hv", False))

        models: Dict[str, Tuple[torch.nn.Module, bool]] = {}
        for name, ckpath in specs:
            m, meta, _ = load_model_from_ckpt(ckpath, dev)
            assert hasattr(m, "moe_stage2") and hasattr(m, "set_counterfactual_mode"), (
                f"Arm {name} ({meta['model_class']}) does not expose moe_stage2 / set_counterfactual_mode"
            )
            models[name] = (m, meta["accepts_chain_ids"])

        in_ref_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
        ref_p = Path(ref_raw_cache_str) if ref_raw_cache_str else None
        if ref_p is not None and ref_p.exists():
            for rr in torch.load(ref_p, map_location="cpu", weights_only=False):
                in_ref_map[(rr["suite"], rr["id"])] = {
                    "input": rr["input"],
                    "st0": rr["st0"],
                    "cn0": float(rr["cn0"]),
                }

        val_recs = torch.load(prep_dir / "cache_val.pt", map_location="cpu", weights_only=False)["records"]
        val_ff = torch.load(prep_dir / "mpnn_force_cache/force_val.pt", map_location="cpu", weights_only=False)["records"]
        val_hv = torch.load(prep_dir / "mpnn_v48_020_cache/mpnn_val.pt", map_location="cpu", weights_only=False)["records"] if qa_use_hv else None

        # Keep S1, S2, S3, S4 in separate pure-suite chunks so routing telemetry never mixes S2 & S3!
        chunks: List[Dict[str, Any]] = []
        for ci, r in enumerate(val_recs):
            if ci % n_workers != rank_idx:
                continue
            L = int(r["num_residues"])
            cids_r = r["chain_ids"]
            ct_r = r["chain_type"]
            ab_chains = {cids_r[i] for i in range(L) if int(ct_r[i]) == 0}
            is_vhh = (len(ab_chains) == 1)
            base_cpx = {
                "complex_key": r["complex_key"], "pdb_id": r["pdb_id"], "folder": r["folder"],
                "is_vhh": is_vhh, "gt": r["gt"].float(), "gm": r["gt_mask"].bool(),
                "ct": r["chain_type"].long(), "aa": r["aatype"].long(), "cdr": r["cdr_mask"].bool(),
                "cids": cids_r,
            }

            s1_items = []
            for fi, fnum in enumerate(r["frames"]):
                iid = f"{r['complex_key']}_f{int(fnum):03d}"
                s1_items.append({
                    "suite": "suite1_edm_val68", "id": iid,
                    "x0": r["decoys"][fi].float(),
                    "pb": r["peptide_bond_masks"][fi].bool() if L > 1 else torch.zeros(0, dtype=torch.bool),
                    "ff0": val_ff[iid].float(),
                    "hv0": val_hv[iid][:, :128] if val_hv is not None else None,
                })
            for st_i in range(0, len(s1_items), 5):
                chunks.append({**base_cpx, "chunk_suite": "suite1_edm_val68", "items": s1_items[st_i : st_i + 5]})

            pb0 = r["peptide_bond_masks"][0].bool() if L > 1 else torch.zeros(0, dtype=torch.bool)
            x1_full = build_covalent_complete_native(r["gt"].float(), r["gt_mask"].bool(), r["decoys"][0].float(), r["chain_type"].long(), pb0, cids_r)
            rng_c = random.Random(10000 + ci)
            torch.manual_seed(10000 + ci)
            x_jit = sample_gt_basin_input(
                x1_full.unsqueeze(0), x1_full.unsqueeze(0), r["chain_type"].long().unsqueeze(0),
                r["cdr_mask"].bool().unsqueeze(0), torch.ones((1, L), dtype=torch.bool), torch.ones((1, L), dtype=torch.bool),
                pb0.unsqueeze(0), prob=1.0, rigid_trans=0.15, rigid_rot_deg=0.7, flex_trans=0.06, flex_rot_deg=0.8,
            )[0]
            x_lc = perturb_single_loop_clash(x1_full, r["chain_type"].long(), r["cdr_mask"].bool(), torch.ones(L, dtype=torch.bool), pb0, cids_r, rng_c)
            chunks.append({
                **base_cpx, "chunk_suite": "suite2_val_equilibrium",
                "items": [
                    {"suite": "suite2_val_equilibrium", "id": f"{r['complex_key']}_eq_exact", "x0": x1_full, "pb": pb0, "ff0": None, "hv0": None},
                    {"suite": "suite2_val_equilibrium", "id": f"{r['complex_key']}_eq_jitter", "x0": x_jit, "pb": pb0, "ff0": None, "hv0": None},
                ],
            })
            chunks.append({
                **base_cpx, "chunk_suite": "suite3_val_loopclash",
                "items": [
                    {"suite": "suite3_val_loopclash", "id": f"{r['complex_key']}_loopclash", "x0": x_lc, "pb": pb0, "ff0": None, "hv0": None},
                ],
            })

        with gzip.open(af3_bundle_path, "rb") as fh:
            af3_b = pickle.load(fh)
        af3_val_recs = [rec for rec in af3_b["records"] if rec.get("in_val68", False)]
        for ai, rec in enumerate(af3_val_recs):
            if ai % n_workers != rank_idx:
                continue
            d = _decode_record(rec)
            L = int(rec["num_residues"])
            is_vhh_a = (rec.get("ab_modality") == "VHH")
            s4_items = []
            for k in range(d["x0_all"].shape[0]):
                s4_items.append({
                    "suite": "suite4_af3_val9", "id": f"{rec['source_record_id']}_s{k}",
                    "x0": d["x0_all"][k].float(),
                    "pb": d["pb_all"][k].bool() if L > 1 else torch.zeros(0, dtype=torch.bool),
                    "ff0": None, "hv0": None,
                })
            chunks.append({
                "complex_key": rec["source_record_id"], "pdb_id": rec["pdb_id"], "folder": "AF3_VAL",
                "is_vhh": is_vhh_a, "gt": d["gt"].float(), "gm": d["gt_mask"].bool(),
                "ct": d["ct"].long(), "aa": d["aa"].long(), "cdr": d["cdr"].bool(),
                "cids": d["cids"], "chunk_suite": "suite4_af3_val9", "items": s4_items,
            })

        out_rows: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
            name: {m_name: [] for m_name, _, _, _, _ in MOE_CF_MODES} for name, _ in specs
        }
        out_telem: Dict[str, List[Dict[str, Any]]] = {name: [] for name, _ in specs}
        total_items = sum(len(ch["items"]) for ch in chunks)
        done_items = 0
        t0 = time.time()

        with torch.no_grad():
            for ch in chunks:
                items = ch["items"]
                ks = len(items)
                gt1 = ch["gt"].unsqueeze(0).to(dev)
                gm1 = ch["gm"].unsqueeze(0).to(dev)
                ct1 = ch["ct"].unsqueeze(0).to(dev)
                aa1 = ch["aa"].unsqueeze(0).to(dev)
                cdr1 = ch["cdr"].unsqueeze(0).to(dev)
                L = gt1.shape[1]
                vd1 = torch.ones((1, L), dtype=torch.bool, device=dev)
                gt_if = build_gt_interface_mask(gt1, ct1, gm1, cutoff=K_IFACE)[0].bool() & gm1[0]
                if not gt_if.any():
                    done_items += ks
                    continue

                cids = ch["cids"]
                ce1, ri1 = build_chain_and_res_idx(cids)
                ce1 = ce1.to(dev).unsqueeze(0); ri1 = ri1.to(dev).unsqueeze(0)

                x0_all = torch.stack([it["x0"] for it in items], dim=0).to(dev)
                pb_all = torch.stack([it["pb"] for it in items], dim=0).to(dev) if L > 1 else torch.zeros((ks, 0), dtype=torch.bool, device=dev)

                def _chunk_force_fn(xc: torch.Tensor) -> torch.Tensor:
                    res = extract_gt_free_physics_and_forces_chunk(xc, ct1[0], aa1[0], cids, vd1[0], mpnn, pmu)
                    return torch.cat([res["scalars"], res["f_cpx_loc"], res["f_dlb_loc"], res["f_clash_loc"], res["clash_stats"]], dim=-1).float()

                if all(it["ff0"] is not None for it in items):
                    ff0_all = torch.stack([it["ff0"] for it in items], dim=0).to(dev)
                else:
                    ff0_all = _chunk_force_fn(x0_all)

                if qa_use_hv:
                    if all(it["hv0"] is not None for it in items):
                        hv0_all = torch.stack([it["hv0"] for it in items], dim=0).to(dev)
                    else:
                        hv0_all = _extract_hv_ln(mpnn, pmu, x0_all, aa1.expand(ks, L), ce1.expand(ks, L), ri1.expand(ks, L), vd1.expand(ks, L))
                else:
                    hv0_all = None

                fine_all = (build_gt_interface_mask(x0_all, ct1.expand(ks, L), vd1.expand(ks, L), cutoff=10.0) | (cdr1 & vd1).expand(ks, L)) & vd1.expand(ks, L)

                m_in_list, st0_list, cn0_list = [], [], []
                for k in range(ks):
                    rk = (items[k]["suite"], items[k]["id"])
                    if rk in in_ref_map:
                        m_in_list.append(in_ref_map[rk]["input"])
                        st0_list.append(in_ref_map[rk]["st0"])
                        cn0_list.append(in_ref_map[rk]["cn0"])
                    else:
                        m_in_list.append(compute_single_metrics(x0_all[k], gt1[0], gm1[0], gt_if, pb_all[k], ct1[0], cids, aatype=aa1[0]))
                        st0_list.append(_clash_and_contact_stats(x0_all[k], ff0_all[k], ct1[0], vd1[0], aa1[0]))
                        cn0_list.append(_cn_rmse_133(x0_all[k], pb_all[k]))

                for arm_name, (fr_m, acc_cids) in models.items():
                    has_sb = _model_supports_surgical_base(fr_m)
                    for m_name, r_mode, ab_noop, use_cf, ab_sb in MOE_CF_MODES:
                        if ab_sb and (not has_sb):
                            continue
                        if has_sb:
                            fr_m.set_counterfactual_mode(routing_mode=r_mode, ablate_noop_gate=ab_noop, ablate_surgical_base=ab_sb)
                        else:
                            fr_m.set_counterfactual_mode(routing_mode=r_mode, ablate_noop_gate=ab_noop)
                        fr_m.use_conflict_filter = bool(use_cf)
                        pred1_all, recs = _call_refiner(
                            fr_m, acc_cids, x0_all, aa1.expand(ks, L), ct1.expand(ks, L), cdr1.expand(ks, L),
                            fine_all, vd1.expand(ks, L), pb_all, _chunk_force_fn, ff0_all, [cids] * ks,
                        )
                        rec_last = recs[-1] if recs else {}
                        moe_aux = rec_last.get("moe_aux")
                        if moe_aux is not None:
                            tel = moe_aux.get("telemetry", {})
                            p_i_t = moe_aux["p_i"]
                            a_i_t = moe_aux["a_i"]
                            val_z0_m = p_i_t.sum(dim=-1) > 0.5
                            n_z0 = int(val_z0_m.sum().item())
                            w_act_sum = float((a_i_t * val_z0_m.float()).sum().item())
                            te_entry: Dict[str, Any] = {
                                "mode": m_name,
                                "suite": ch["chunk_suite"],
                                "is_vhh": bool(ch["is_vhh"]),
                                "n_z0": n_z0,
                                "w_act_sum": w_act_sum,
                                "n_res": int(ks * L),
                                "mean_a": float(tel.get("mean_a", 0.0)),
                                "mean_s_base": float(tel["mean_s_base"]) if "mean_s_base" in tel else None,
                                "router_tau": float(tel["router_tau"]) if "router_tau" in tel else None,
                                "mean_p": list(tel.get("mean_p", [0.0, 0.0, 0.0])),
                                "mean_p_unweighted": list(tel.get("mean_p_unweighted", [0.0, 0.0, 0.0])),
                                "entropy": float(tel.get("entropy", 0.0)),
                                "entropy_norm": float(tel.get("entropy_norm", 0.0)),
                                "conflict_damped_frac": float(tel.get("conflict_damped_frac", 0.0)),
                                "mean_lambda_safe": float(tel.get("mean_lambda_safe", 1.0)),
                            }
                            if m_name == "learned":
                                te_entry["p_by_role7"] = tel.get("p_by_role7", {})
                                te_entry["p_high_clash"] = tel.get("p_high_clash", {"count": 0, "mean_a": None, "mean_p": None})
                                te_entry["p_clean"] = tel.get("p_clean", {"count": 0, "mean_a": None, "mean_p": None})
                            out_telem[arm_name].append(te_entry)

                        x05_all = torch.stack([
                            hierarchical_geodesic_interp(x0_all[k : k + 1], pred1_all[k : k + 1], rec_last, pb_all[k : k + 1], vd1, ct1, cdr1, cids, 0.5)[0]
                            for k in range(ks)
                        ], dim=0)
                        x025_all = torch.stack([
                            hierarchical_geodesic_interp(x0_all[k : k + 1], pred1_all[k : k + 1], rec_last, pb_all[k : k + 1], vd1, ct1, cdr1, cids, 0.25)[0]
                            for k in range(ks)
                        ], dim=0)

                        ff1_all = _chunk_force_fn(pred1_all)
                        ff05_all = _chunk_force_fn(x05_all)
                        ff025_all = _chunk_force_fn(x025_all)

                        cands4_k = torch.stack([x0_all, pred1_all, x05_all, x025_all], dim=1)
                        ff4_k = torch.stack([ff0_all, ff1_all, ff05_all, ff025_all], dim=1)
                        pb4_k = pb_all.unsqueeze(1).expand(ks, 4, max(0, L - 1)).reshape(ks * 4, max(0, L - 1))

                        if qa_use_hv:
                            hv1_all = _extract_hv_ln(mpnn, pmu, pred1_all, aa1.expand(ks, L), ce1.expand(ks, L), ri1.expand(ks, L), vd1.expand(ks, L))
                            hv05_all = _extract_hv_ln(mpnn, pmu, x05_all, aa1.expand(ks, L), ce1.expand(ks, L), ri1.expand(ks, L), vd1.expand(ks, L))
                            hv025_all = _extract_hv_ln(mpnn, pmu, x025_all, aa1.expand(ks, L), ce1.expand(ks, L), ri1.expand(ks, L), vd1.expand(ks, L))
                            hv4_flat = torch.stack([hv0_all, hv1_all, hv05_all, hv025_all], dim=1).reshape(ks * 4, L, -1)
                        else:
                            hv4_flat = None

                        q_all = qa_model(
                            cands4_k.reshape(ks * 4, L, 4, 3),
                            ff4_k.reshape(ks * 4, L, -1),
                            aa1.expand(ks * 4, L), ct1.expand(ks * 4, L), cdr1.expand(ks * 4, L), vd1.expand(ks * 4, L),
                            pb4_k, mpnn_hv=hv4_flat, group_shape=(ks, 4),
                        )["score"].reshape(ks, 4).tolist()

                        for k in range(ks):
                            m_in = m_in_list[k]; st0 = st0_list[k]; cn0 = cn0_list[k]
                            q_scores = q_all[k]
                            cand_info = {}
                            for gi, gval in enumerate([0.0, 1.0, 0.5, 0.25]):
                                if gi == 0:
                                    mg = m_in; stg = st0; cng = cn0; reg = {}
                                else:
                                    xg = cands4_k[k, gi]
                                    mg = compute_single_metrics(xg, gt1[0], gm1[0], gt_if, pb_all[k], ct1[0], cids, aatype=aa1[0])
                                    stg = _clash_and_contact_stats(xg, ff4_k[k, gi], ct1[0], vd1[0], aa1[0])
                                    cng = _cn_rmse_133(xg, pb_all[k])
                                    reg = compute_regional_rmsd_stats(xg, x0_all[k], gt1[0], gm1[0], ct1[0], cdr1[0], cids, gt_if)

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

                            out_rows[arm_name][m_name].append({
                                "suite": items[k]["suite"], "id": items[k]["id"], "complex_key": ch["complex_key"],
                                "pdb_id": ch["pdb_id"], "folder": ch["folder"], "n_res": L,
                                "is_vhh": bool(ch["is_vhh"]),
                                "st0": st0, "cn0": cn0, "input": m_in, "cands": cand_info,
                            })

                    if has_sb:
                        fr_m.set_counterfactual_mode(routing_mode="learned", ablate_noop_gate=False, ablate_surgical_base=False)
                    else:
                        fr_m.set_counterfactual_mode(routing_mode="learned", ablate_noop_gate=False)
                    fr_m.use_conflict_filter = True

                done_items += ks
                if done_items % 100 < ks or done_items == total_items:
                    print(f"[MoE-CF GPU {gpu_id}] {done_items}/{total_items} ({time.time()-t0:.1f}s)", flush=True)

        torch.save({"rows": out_rows, "telemetry": out_telem}, tmp_path_str)
        q.put((gpu_id, tmp_path_str, None))
    except Exception:
        import traceback
        q.put((gpu_id, None, traceback.format_exc()))


def _aggregate_moe_telemetry(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Exact residue-count-weighted pooling of observational MoE routing & conflict-filter telemetry."""
    def _pool_basic(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        tot_z0 = sum(int(e["n_z0"]) for e in sub)
        tot_w = sum(float(e["w_act_sum"]) for e in sub)
        tot_r = sum(int(e["n_res"]) for e in sub)
        if tot_z0 == 0:
            return {"n_z0": 0}
        mean_a = sum(float(e["mean_a"]) * int(e["n_z0"]) for e in sub) / tot_z0
        ent = sum(float(e["entropy"]) * int(e["n_z0"]) for e in sub) / tot_z0
        ent_n = sum(float(e["entropy_norm"]) * int(e["n_z0"]) for e in sub) / tot_z0
        p_unw = [sum(float(e["mean_p_unweighted"][j]) * int(e["n_z0"]) for e in sub) / tot_z0 for j in range(3)]
        if tot_w > 1e-8:
            p_act = [sum(float(e["mean_p"][j]) * float(e["w_act_sum"]) for e in sub) / tot_w for j in range(3)]
        else:
            p_act = list(p_unw)
        cf_damp = sum(float(e["conflict_damped_frac"]) * int(e["n_res"]) for e in sub) / max(1, tot_r)
        lam_s = sum(float(e["mean_lambda_safe"]) * int(e["n_res"]) for e in sub) / max(1, tot_r)
        res_b: Dict[str, Any] = {
            "n_z0": tot_z0,
            "n_res": tot_r,
            "mean_a": round(mean_a, 5),
            "mean_p": [round(x, 5) for x in p_act],
            "mean_p_unweighted": [round(x, 5) for x in p_unw],
            "entropy": round(ent, 5),
            "entropy_norm": round(ent_n, 5),
            "conflict_damped_frac": round(cf_damp, 5),
            "mean_lambda_safe": round(lam_s, 5),
        }
        sb_entries = [e for e in sub if e.get("mean_s_base") is not None]
        if sb_entries:
            tot_sb_z0 = sum(int(e["n_z0"]) for e in sb_entries)
            if tot_sb_z0 > 0:
                res_b["mean_s_base"] = round(sum(float(e["mean_s_base"]) * int(e["n_z0"]) for e in sb_entries) / tot_sb_z0, 5)
        tau_entries = [e["router_tau"] for e in sub if e.get("router_tau") is not None]
        if tau_entries:
            res_b["router_tau"] = round(float(tau_entries[0]), 5)
        return res_b

    def _pool_strata(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        by_r7: Dict[str, Dict[str, Any]] = {}
        for r_id in range(7):
            rk = str(r_id)
            cnt = 0; sa = 0.0; sp = [0.0, 0.0, 0.0]
            for e in sub:
                rd = e.get("p_by_role7", {}).get(rk)
                if rd and rd.get("count", 0) > 0:
                    c = int(rd["count"])
                    cnt += c
                    sa += float(rd["mean_a"]) * c
                    for j in range(3):
                        sp[j] += float(rd["mean_p"][j]) * c
            if cnt > 0:
                by_r7[rk] = {"count": cnt, "mean_a": round(sa / cnt, 5), "mean_p": [round(x / cnt, 5) for x in sp]}

        def _pool_bucket(bkey: str) -> Dict[str, Any]:
            cnt = 0; sa = 0.0; sp = [0.0, 0.0, 0.0]
            for e in sub:
                bd = e.get(bkey)
                if bd and bd.get("count", 0) > 0 and bd.get("mean_a") is not None:
                    c = int(bd["count"])
                    cnt += c
                    sa += float(bd["mean_a"]) * c
                    for j in range(3):
                        sp[j] += float(bd["mean_p"][j]) * c
            if cnt == 0:
                return {"count": 0, "mean_a": None, "mean_p": None}
            return {"count": cnt, "mean_a": round(sa / cnt, 5), "mean_p": [round(x / cnt, 5) for x in sp]}

        return {
            "by_role7": by_r7,
            "high_clash": _pool_bucket("p_high_clash"),
            "clean_eq": _pool_bucket("p_clean"),
        }

    learned = [e for e in entries if e["mode"] == "learned"]
    s1_l = [e for e in learned if e["suite"] == "suite1_edm_val68"]
    s2_l = [e for e in learned if e["suite"] == "suite2_val_equilibrium"]
    s3_l = [e for e in learned if e["suite"] == "suite3_val_loopclash"]
    s4_l = [e for e in learned if e["suite"] == "suite4_af3_val9"]

    per_mode_cf: Dict[str, Any] = {}
    for m_name, _, _, _, _ in MOE_CF_MODES:
        ms = [e for e in entries if e["mode"] == m_name and e["suite"] == "suite1_edm_val68"]
        if ms:
            per_mode_cf[m_name] = _pool_basic(ms)

    return {
        "note": "observational_routing_telemetry_only_strictly_val68",
        "learned_by_suite": {
            "all_val4_suites": _pool_basic(learned),
            "suite1_edm_val68": _pool_basic(s1_l),
            "suite1_vhh": _pool_basic([e for e in s1_l if e["is_vhh"]]),
            "suite1_fab": _pool_basic([e for e in s1_l if not e["is_vhh"]]),
            "suite2_val_equilibrium": _pool_basic(s2_l),
            "suite3_val_loopclash": _pool_basic(s3_l),
            "suite4_af3_val9": _pool_basic(s4_l),
        },
        "learned_strata_s1": _pool_strata(s1_l),
        "learned_strata_all4": _pool_strata(learned),
        "per_mode_s1_telemetry": per_mode_cf,
    }


def run_moe_counterfactual_suite(
    specs: List[Tuple[str, str]],
    gpus: List[int],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """Run strictly-Val(68) 7-mode counterfactual & conflict-filter diagnostic suite on MoE arms."""
    t_all = time.time()
    prep_dir = Path(args.prep_dir)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    leak = json.loads((prep_dir / "leakage_audit.json").read_text())
    nov_keys = {
        x["complex_key"]
        for x in (leak.get("validation_per_complex") or leak.get("val_per_complex") or [])
        if not x.get("is_ag_dup_90", False)
    }

    print(f"Running MoE Val(68) 7-Mode Counterfactual Suite on GPUs {gpus} for: {[n for n, _ in specs]}", flush=True)
    ref_raw_p = str(cache_dir / "FR-E9.raw_rows.pt")
    merged_rows: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    merged_telem: Dict[str, List[Dict[str, Any]]] = {}
    need_cf_specs: List[Tuple[str, str]] = []
    for name, ckpath in specs:
        ckp = Path(ckpath)
        st = ckp.stat()
        cf_p = cache_dir / f"{name}.moe_cf_raw.pt"
        cf_m = cache_dir / f"{name}.moe_cf_meta.json"
        if (not args.force) and cf_p.exists() and cf_m.exists():
            cm = json.loads(cf_m.read_text())
            if cm.get("ckpt_mtime") == float(st.st_mtime) and cm.get("ckpt_size") == int(st.st_size):
                print(f"[MOE-CF CACHE HIT] {name} -> {cf_p.name}", flush=True)
                cached_part = torch.load(cf_p, map_location="cpu", weights_only=False)
                merged_rows[name] = cached_part["rows"]
                merged_telem[name] = cached_part["telemetry"]
                continue
        need_cf_specs.append((name, ckpath))

    if need_cf_specs:
        if len(gpus) == 1:
            class _LQ:
                def __init__(self) -> None:
                    self.item = None
                def put(self, x: Any) -> None:
                    self.item = x
            lq = _LQ()
            tp = str(cache_dir / f"_tmp_moe_cf_{os.getpid()}_0.pt")
            _eval_moe_cf_worker(gpus[0], 0, 1, json.dumps(need_cf_specs), args.qa_ckpt, str(prep_dir), args.af3_bundle, ref_raw_p, tp, lq)
            gid, ret_tp, err = lq.item
            if err is not None:
                raise RuntimeError(f"MoE-CF worker GPU {gid} failed:\n{err}")
            part = torch.load(ret_tp, map_location="cpu", weights_only=False)
            for n, _ in need_cf_specs:
                merged_rows[n] = part["rows"][n]
                merged_telem[n] = part["telemetry"][n]
            Path(ret_tp).unlink(missing_ok=True)
        else:
            ctx = mp.get_context("spawn")
            q = ctx.Queue()
            procs = []
            for ri, gid in enumerate(gpus):
                tp = str(cache_dir / f"_tmp_moe_cf_{os.getpid()}_{ri}.pt")
                p = ctx.Process(
                    target=_eval_moe_cf_worker,
                    args=(gid, ri, len(gpus), json.dumps(need_cf_specs), args.qa_ckpt, str(prep_dir), args.af3_bundle, ref_raw_p, tp, q),
                )
                p.start()
                procs.append(p)
            for n, _ in need_cf_specs:
                merged_rows[n] = {m_name: [] for m_name, _, _, _, _ in MOE_CF_MODES}
                merged_telem[n] = []
            for _ in gpus:
                gid, ret_tp, err = q.get()
                if err is not None:
                    for pp in procs:
                        pp.terminate()
                    raise RuntimeError(f"MoE-CF worker GPU {gid} failed:\n{err}")
                part = torch.load(ret_tp, map_location="cpu", weights_only=False)
                for n, m_dict in part["rows"].items():
                    for m_name, rlist in m_dict.items():
                        merged_rows[n][m_name].extend(rlist)
                for n, tlist in part["telemetry"].items():
                    merged_telem[n].extend(tlist)
                Path(ret_tp).unlink(missing_ok=True)
            for pp in procs:
                pp.join()

        # Persist raw counterfactual caches BEFORE summarizing so zero GPU work is ever lost!
        for name, ckpath in need_cf_specs:
            ckp = Path(ckpath)
            st = ckp.stat()
            torch.save({"rows": merged_rows[name], "telemetry": merged_telem[name]}, cache_dir / f"{name}.moe_cf_raw.pt")
            atomic_json(cache_dir / f"{name}.moe_cf_meta.json", {
                "ckpt_path": str(ckp.resolve()),
                "ckpt_mtime": float(st.st_mtime),
                "ckpt_size": int(st.st_size),
            })

    report_arms: Dict[str, Any] = {}
    md_lines = [
        "| Arm | Mode | S1 ΔDq (g_v3) | S1 ΔDq (raw) | S1 dF1 | S1 ΔiRMSD | S1 ΔLRMSD | BB30 | S1 Gates | S2 Eq ΔDq | S3 Loop ΔDq | S4 AF3v9 ΔDq | CF_damp% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, ckpath in specs:
        modes_out: Dict[str, Any] = {}
        telem_agg = _aggregate_moe_telemetry(merged_telem[name])
        for m_name, _, _, _, _ in MOE_CF_MODES:
            if not merged_rows[name].get(m_name):
                continue
            vs = summarize_arm_val4(merged_rows[name][m_name], nov_keys)
            modes_out[m_name] = vs
            g3 = vs["gated_v3_tc0.00_tn0.05"]
            rw = vs["raw_1.0"]
            s1 = g3["suite1_edm_val68"]
            s1r = rw["suite1_edm_val68"]
            s2 = g3.get("suite2_val_equilibrium", {})
            s3 = g3.get("suite3_val_loopclash", {})
            s4 = g3.get("suite4_af3_val9", {})
            cfd = telem_agg["per_mode_s1_telemetry"].get(m_name, {}).get("conflict_damped_frac", 0.0) * 100.0
            md_lines.append(
                f"| `{name}` | `{m_name}` | {s1['d_dockq']:+.5f} | {s1r['d_dockq']:+.5f} "
                f"| {s1['d_dqf1']:+.5f} | {s1['d_irmsd']:+.4f} | {s1['d_lrmsd']:+.4f} "
                f"| {s1['bb30']} | {s1['gates']} | {s2.get('d_dockq', 0.0):+.5f} "
                f"| {s3.get('d_dockq', 0.0):+.5f} | {s4.get('d_dockq', 0.0):+.5f} | {cfd:.2f}% |"
            )

        # Evaluate pre-authorization criteria from #53
        s1_learned = modes_out["learned"]["gated_v3_tc0.00_tn0.05"]["suite1_edm_val68"]
        s1_ent = float(telem_agg["learned_by_suite"]["suite1_edm_val68"].get("entropy_norm", 0.0))
        ap_path = cache_dir / f"{name}.audit.json"
        g_all_pass = bool(json.loads(ap_path.read_text())["gates"]["all_pass"]) if ap_path.exists() else None
        g_str = json.loads(ap_path.read_text())["gates"]["summary_str"] if ap_path.exists() else "N/A"
        no_collapse = (s1_ent >= 0.35)
        ag_4of4 = (s1_learned["gates"] == "4/4")
        elig = bool((g_all_pass is not False) and no_collapse and ag_4of4)
        report_arms[name] = {
            "ckpt_path": str(Path(ckpath).resolve()),
            "modes": modes_out,
            "telemetry": telem_agg,
            "blind_gate_check": {
                "audit_gates_pass": g_all_pass,
                "audit_gates_str": g_str,
                "s1_entropy_norm": s1_ent,
                "no_collapse_ge_0.35": no_collapse,
                "s1_antigoodhart_4of4": ag_4of4,
                "eligible_for_blind_mini": elig,
            },
        }

    md_table = "\n".join(md_lines)
    print("\n" + md_table + "\n", flush=True)
    return {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "scope": "strictly_val68_4suites_zero_blind_access",
        "elapsed_sec": round(time.time() - t_all, 1),
        "modes_evaluated": [m[0] for m in MOE_CF_MODES],
        "markdown_table": md_table,
        "arms": report_arms,
    }


def main() -> None:
    """CLI entry point for automated 5-gate auditing and blind benchmark evaluation."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", required=True, help="Comma-separated NAME:CKPT_PATH pairs")
    ap.add_argument("--expected-train-split", default="mini_train_160")
    ap.add_argument("--ref-names", default="FR-E9,FR-D2", help="Comma-separated reference arm names exempt from mini_train_160 split check")
    ap.add_argument("--rl-script", default=str(CODE_ROOT / "scripts/official_split/train_exp_rl_align.py"))
    ap.add_argument("--qa-ckpt", default=str(CODE_ROOT / "runs/force_equi_qa_20261205/qa_b/checkpoints/best.pt"))
    ap.add_argument("--prep-dir", default=str(CODE_ROOT / "runs/arm_c_jit_fape_official_20261203/data_prep"))
    ap.add_argument("--mini-manifest", default=str(CODE_ROOT / "runs/nextgen_mini_20261206/mini_split_manifest.json"))
    ap.add_argument("--af3-bundle", default=str(CODE_ROOT / "runs/force_equi_qa_20261205/af3_dedup_bundle.pkl.gz"))
    ap.add_argument("--cache-dir", default=str(CODE_ROOT / "runs/nextgen_mini_20261206/val_audit_cache"))
    ap.add_argument("--out-json", default=str(CODE_ROOT / "runs/nextgen_mini_20261206/val_suites_swarm_phase1.json"))
    ap.add_argument("--gpus", default="0", help="Comma-separated GPU IDs (relative to CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--force", action="store_true", help="Re-run even if cached results match checkpoint mtime/size")
    ap.add_argument("--audit-only", action="store_true", help="Run only the 5(+1) gates without Val(68) 4-suite eval")
    ap.add_argument("--moe-counterfactuals", action="store_true", help="Run Val(68) 7-mode MoE counterfactual & conflict-filter diagnostic suite")
    ap.add_argument("--merge-existing-cache", action="store_true", help="Include all other cached arms from --cache-dir in --out-json")
    ap.add_argument("--blind-bench", default="none", choices=["none", "test519", "af3", "both"], help="Run single-pass blind benchmark (ONLY after Val68 approval!)")
    ap.add_argument("--full-blind", action="store_true", help="Use full Test(519)/AF3-Dedup(430) instead of Mini-100")
    ap.add_argument("--blind-ref-arm", default="M0_base", help="Reference arm for paired bootstrap comparisons in blind mode")
    ap.add_argument("--extra-blind-refs", default="", help="Comma-separated additional reference arms for paired_vs_refs in blind mode")
    ap.add_argument("--blind-cache-dir", default=str(CODE_ROOT / "runs/nextgen_mini_20261206/mini_blind_cache"))
    ap.add_argument("--blind-cache-only", action="store_true", help="In blind mode, stop right after saving per-arm raw .pt caches (skip CPU bootstrap)")
    args = ap.parse_args()

    specs: List[Tuple[str, str]] = []
    for tok in args.specs.split(","):
        if ":" in tok:
            n, p = tok.split(":", 1)
            specs.append((n.strip(), p.strip()))
    assert specs, "Need --specs NAME:CKPT_PATH,..."

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    if args.moe_counterfactuals:
        rep_cf = run_moe_counterfactual_suite(specs, gpus, args)
        atomic_json(out_json, rep_cf)
        print(f"SAVED MOE VAL(68) COUNTERFACTUAL REPORT -> {out_json}", flush=True)
        return

    if args.blind_bench != "none":
        if args.blind_bench == "both":
            r_test = run_blind_benchmark("test519", specs, gpus, args)
            r_af3 = run_blind_benchmark("af3", specs, gpus, args)
            combined = {
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "mode": "full_519_430" if args.full_blind else "mini_100",
                "ref_arm": args.blind_ref_arm,
                "test": r_test,
                "af3": r_af3,
            }
            atomic_json(out_json, combined)
        else:
            rep = run_blind_benchmark(args.blind_bench, specs, gpus, args)
            atomic_json(out_json, rep)
        print(f"SAVED BLIND BENCHMARK REPORT -> {out_json}", flush=True)
        return

    dev0 = torch.device(f"cuda:{gpus[0]}" if torch.cuda.is_available() else "cpu")
    prep_dir = Path(args.prep_dir)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ref_names = {x.strip() for x in args.ref_names.split(",") if x.strip()}
    rl_script_path = Path(args.rl_script)

    leak = json.loads((prep_dir / "leakage_audit.json").read_text())
    nov_keys = {
        x["complex_key"]
        for x in (leak.get("validation_per_complex") or leak.get("val_per_complex") or [])
        if not x.get("is_ag_dup_90", False)
    }

    # Check which arms need fresh gate auditing or Val(68) evaluation
    need_audit: List[Tuple[str, str]] = []
    cached_audits: Dict[str, Dict[str, Any]] = {}
    for name, ckpath in specs:
        ckp = Path(ckpath)
        assert ckp.exists(), f"Missing checkpoint for {name}: {ckpath}"
        st = ckp.stat()
        ap_path = cache_dir / f"{name}.audit.json"
        if (not args.force) and ap_path.exists():
            prev = json.loads(ap_path.read_text())
            pm = prev.get("meta", {})
            if (
                pm.get("ckpt_path") == str(ckp.resolve())
                and pm.get("ckpt_mtime") == float(st.st_mtime)
                and pm.get("ckpt_size") == int(st.st_size)
                and prev.get("gates", {}).get("gate2_split_provenance", {}).get("expected_train_split") == args.expected_train_split
            ):
                cached_audits[name] = prev
                print(f"[CACHE HIT] {name} gates={prev['gates']['summary_str']} (ckpt unchanged)", flush=True)
                continue
        need_audit.append((name, ckpath))

    # Run 5-Gate Audit for any uncached arms
    if need_audit:
        print(f"Loading audit fixtures (VH+VL & VHH Val complexes + MPNN + split provenance) on {dev0}...", flush=True)
        mpnn, pmu = _load_mpnn(prep_dir / "proteinmpnn_v48_020", dev0)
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
        assert len(fab_list) == 2 and len(vhh_list) == 2, f"Need 2 Fab and 2 VHH Val complexes, got {len(fab_list)}/{len(vhh_list)}"
        b_fab = {k: (v.to(dev0) if torch.is_tensor(v) else v) for k, v in _collate_refiner_batch(fab_list).items()}
        b_vhh = {k: (v.to(dev0) if torch.is_tensor(v) else v) for k, v in _collate_refiner_batch(vhh_list).items()}
        split_idx = _build_split_provenance_index(prep_dir, Path(args.mini_manifest), Path(args.af3_bundle))

        for name, ckpath in need_audit:
            t_g = time.time()
            model, meta, ck = load_model_from_ckpt(ckpath, dev0)
            gates = run_five_gates(
                name, model, meta, ck, b_fab, b_vhh, mpnn, pmu, split_idx,
                args.expected_train_split, ref_names, rl_script_path, dev0,
            )
            train_conv = _collect_train_metrics(ckpath)
            rec = {
                "arm_name": name,
                "meta": meta,
                "gates": gates,
                "train_convergence": train_conv,
                "audited_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            atomic_json(cache_dir / f"{name}.audit.json", rec)
            cached_audits[name] = rec
            g6_str = ""
            if "gate6_moe_router_blindness" in gates:
                g6 = gates["gate6_moe_router_blindness"]
                g6_str = f" G6_Blind={g6['pass']}(aa={g6['max_aatype_diff']:.1e},mod={g6['max_modality_role_diff']:.1e},ct={g6['max_chain_swap_diff']:.1e})"
            print(
                f"[GATE {gates['summary_str']}] {name:16s} ({meta['model_class']}, {meta['n_params']/1e3:.1f}K) | "
                f"G1={gates['gate1_zero_gt_and_source']['pass']} G2={gates['gate2_split_provenance']['pass']} "
                f"G3_SE3={gates['gate3_se3_equivariance']['max_err']:.2e}({gates['gate3_se3_equivariance']['pass']}) "
                f"G4_Par={gates['gate4_batch_parity']['max_parity_err']:.2e}({gates['gate4_batch_parity']['pass']}) "
                f"G5_dCN={gates['gate5_covalent_geometry']['max_abs_dcn']:.5f}({gates['gate5_covalent_geometry']['pass']})"
                f"{g6_str} ({time.time()-t_g:.1f}s)",
                flush=True,
            )
            if not gates["all_pass"]:
                print(f"  !! GATE FAILURES for {name}:", flush=True)
                for gk in ("gate1_zero_gt_and_source", "gate2_split_provenance", "gate3_se3_equivariance", "gate4_batch_parity", "gate5_covalent_geometry", "gate6_moe_router_blindness"):
                    if gk in gates and (not gates[gk]["pass"]):
                        print(f"     - {gk}: {gates[gk]}", flush=True)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        del mpnn, pmu, b_fab, b_vhh
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Determine which passing arms still need Val(68) 4-suite GPU evaluation
    if not args.audit_only:
        need_val_specs: List[Tuple[str, str]] = []
        for name, ckpath in specs:
            aud = cached_audits[name]
            if not aud["gates"]["all_pass"]:
                print(f"[SKIP VAL-68] {name} failed 5-Gate audit ({aud['gates']['summary_str']})", flush=True)
                continue
            raw_p = cache_dir / f"{name}.raw_rows.pt"
            meta_p = cache_dir / f"{name}.raw_meta.json"
            if (not args.force) and raw_p.exists() and meta_p.exists():
                rm = json.loads(meta_p.read_text())
                if rm.get("ckpt_mtime") == aud["meta"]["ckpt_mtime"] and rm.get("ckpt_size") == aud["meta"]["ckpt_size"]:
                    print(f"[VAL CACHE HIT] {name} -> {raw_p.name}", flush=True)
                    continue
            need_val_specs.append((name, ckpath))

        if need_val_specs:
            print(f"Running Val(68) 4-Suite evaluation on GPUs {gpus} for: {[n for n, _ in need_val_specs]}", flush=True)
            t_v = time.time()
            ref_raw_p = str(cache_dir / "FR-E9.raw_rows.pt")
            if len(gpus) == 1:
                class _LocalQ:
                    def __init__(self) -> None:
                        self.item = None
                    def put(self, x: Any) -> None:
                        self.item = x
                lq = _LocalQ()
                tp = str(cache_dir / f"_tmp_val_s_{os.getpid()}_0.pt")
                _eval_val_worker(gpus[0], 0, 1, json.dumps(need_val_specs), args.qa_ckpt, str(prep_dir), args.af3_bundle, ref_raw_p, tp, lq)
                gid, ret_tp, err = lq.item
                if err is not None:
                    raise RuntimeError(f"Val worker GPU {gid} failed:\n{err}")
                merged_new = torch.load(ret_tp, map_location="cpu", weights_only=False)
                Path(ret_tp).unlink(missing_ok=True)
            else:
                ctx = mp.get_context("spawn")
                q = ctx.Queue()
                procs = []
                for ri, gid in enumerate(gpus):
                    tp = str(cache_dir / f"_tmp_val_s_{os.getpid()}_{ri}.pt")
                    p = ctx.Process(
                        target=_eval_val_worker,
                        args=(gid, ri, len(gpus), json.dumps(need_val_specs), args.qa_ckpt, str(prep_dir), args.af3_bundle, ref_raw_p, tp, q),
                    )
                    p.start()
                    procs.append(p)
                merged_new: Dict[str, List[Dict[str, Any]]] = {n: [] for n, _ in need_val_specs}
                for _ in gpus:
                    gid, ret_tp, err = q.get()
                    if err is not None:
                        for pp in procs:
                            pp.terminate()
                        raise RuntimeError(f"Val worker GPU {gid} failed:\n{err}")
                    part = torch.load(ret_tp, map_location="cpu", weights_only=False)
                    for n, rows in part.items():
                        merged_new[n].extend(rows)
                    Path(ret_tp).unlink(missing_ok=True)
                for pp in procs:
                    pp.join()

            for name, _ in need_val_specs:
                torch.save(merged_new[name], cache_dir / f"{name}.raw_rows.pt")
                atomic_json(cache_dir / f"{name}.raw_meta.json", {
                    "ckpt_path": cached_audits[name]["meta"]["ckpt_path"],
                    "ckpt_mtime": cached_audits[name]["meta"]["ckpt_mtime"],
                    "ckpt_size": cached_audits[name]["meta"]["ckpt_size"],
                    "n_rows": len(merged_new[name]),
                })
            print(f"Val(68) 4-Suite GPU pass finished in {time.time()-t_v:.1f}s.", flush=True)

    # Assemble final summary JSON across requested (+ optionally all cached) arms
    arm_order = [n for n, _ in specs]
    all_audits = dict(cached_audits)
    if args.merge_existing_cache:
        for ap_f in sorted(cache_dir.glob("*.audit.json")):
            an = ap_f.name[:-len(".audit.json")]
            if an not in all_audits:
                all_audits[an] = json.loads(ap_f.read_text())
                arm_order.append(an)

    report_arms: Dict[str, Any] = {}
    for name in arm_order:
        aud = dict(all_audits[name])
        raw_p = cache_dir / f"{name}.raw_rows.pt"
        if (not args.audit_only) and aud["gates"]["all_pass"] and raw_p.exists():
            rows = torch.load(raw_p, map_location="cpu", weights_only=False)
            aud["val_suites"] = summarize_arm_val4(rows, nov_keys)
        report_arms[name] = aud

    md_table = format_markdown_table(report_arms, arm_order)
    report = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "expected_train_split": args.expected_train_split,
        "policy": {"name": "gated_v3", "tau_clash": 0.0, "tau_clean": 0.05},
        "arm_order": arm_order,
        "markdown_table": md_table,
        "arms": report_arms,
    }
    atomic_json(out_json, report)
    print("\n" + md_table + "\n", flush=True)
    print(f"SAVED SWARM AUDIT & VAL-4-SUITE REPORT -> {out_json}", flush=True)


def _blind_worker(
    gpu_id: int,
    rank_idx: int,
    n_workers: int,
    bench_kind: str,
    target_keys: List[str],
    base_cache_path: str,
    specs_json: str,
    qa_ckpt_path: str,
    prep_dir_str: str,
    af3_bundle_path: str,
    tmp_path_str: str,
    q: Any,
) -> None:
    """Dynamic-loader blind benchmark worker (reuses eval_nextgen_incremental._eval_arms_on_complex)."""
    try:
        from eval_locked_test import _parse_test_complex
        from eval_nextgen_incremental import _eval_arms_on_complex

        t0 = time.time()
        torch.cuda.set_device(gpu_id)
        dev = torch.device(f"cuda:{gpu_id}")
        prep_dir = Path(prep_dir_str)
        mpnn, pmu = _load_mpnn(prep_dir / "proteinmpnn_v48_020", dev)

        qa_ck = torch.load(qa_ckpt_path, map_location="cpu", weights_only=False)
        qa_model = EquiQARanker(**qa_ck["model_cfg"]).to(dev).eval()
        qa_model.load_state_dict(qa_ck["ema_state"], strict=True)
        qa_use_hv = bool(qa_ck["model_cfg"].get("use_mpnn_hv", False))

        specs: List[Tuple[str, str]] = json.loads(specs_json)
        models: Dict[str, Tuple[Any, bool]] = {}
        for name, ckpath in specs:
            m, meta, _ = load_model_from_ckpt(ckpath, dev)
            models[name] = (m, meta["accepts_chain_ids"])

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

            for ci, ck_k in enumerate(my_keys):
                _, items, err = _parse_test_complex((ck_k, by_ck[ck_k]))
                assert err is None, err
                items = sorted(items, key=lambda x: x["id"])
                bc = base_map[ck_k]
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

                out_map[ck_k] = _eval_arms_on_complex(
                    models, x0_all, pb_all, ff0_all, q0_orig, m_in_list, st0_list, cn0_list,
                    gt1, gm1, gt_if, ct1, aa1, cdr1, vd1, ce1, ri1, cids,
                    mpnn, pmu, qa_model, qa_use_hv, fmeta, is_af3=False,
                )
                if (ci + 1) % 20 == 0 or (ci + 1) == len(my_keys):
                    print(f"[BLIND test GPU {gpu_id}] {ci+1}/{len(my_keys)} ({time.time()-t0:.1f}s)", flush=True)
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
                if (ci + 1) % 20 == 0 or (ci + 1) == len(my_keys):
                    print(f"[BLIND af3 GPU {gpu_id}] {ci+1}/{len(my_keys)} ({time.time()-t0:.1f}s)", flush=True)

        torch.save(out_map, tmp_path_str)
        q.put((gpu_id, tmp_path_str, None))
    except Exception:
        import traceback
        q.put((gpu_id, None, traceback.format_exc()))


def run_blind_benchmark(
    bench_kind: str,
    specs: List[Tuple[str, str]],
    gpus: List[int],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """Single-pass Blind Evaluation (Mini-100 or Full 519/430) with Universal Checkpoint Contract dynamic loading."""
    from eval_allosteric_af3_benchmark import _summarize_af3_arm
    from eval_allosteric_locked_test import _summarize_arm_subset
    from eval_metrics_v2 import paired_bootstrap_summary

    def _paired_blocks(bl_a: List[Dict[str, float]], bl_b: List[Dict[str, float]], n_boot: int) -> Dict[str, Any]:
        nc_p = len(bl_a)
        return {
            k: paired_bootstrap_summary([s * (bl_a[i][k] - bl_b[i][k]) for i in range(nc_p)], n_boot=n_boot)
            for k, s in [
                ("dockq", 1.0), ("dockq_f1", 1.0), ("irmsd", -1.0), ("lrmsd", -1.0),
                ("fnat", 1.0), ("fnat_precision", 1.0), ("bb_clash_30", -1.0),
            ]
        }

    t_all = time.time()
    base_cache_p = CODE_ROOT / (
        "runs/allosteric_equi_20261206/_raw_allosteric_test519_cache.pt"
        if bench_kind == "test519"
        else "runs/allosteric_equi_20261206/_raw_allosteric_af3_430_cache.pt"
    )
    all_cpx = torch.load(base_cache_p, map_location="cpu", weights_only=False)
    key_col = "complex_key" if bench_kind == "test519" else "source_record_id"
    if not args.full_blind:
        mm = json.loads(Path(args.mini_manifest).read_text())
        keep_set = set(mm["mini_test_100"] if bench_kind == "test519" else mm["mini_af3_100"])
        all_cpx = [c for c in all_cpx if c[key_col] in keep_set]
    target_keys = sorted(c[key_col] for c in all_cpx)
    cpx_by_key = {c[key_col]: c for c in all_cpx}

    bcache_dir = Path(args.blind_cache_dir)
    bcache_dir.mkdir(parents=True, exist_ok=True)
    tag_sz = "full" if args.full_blind else "mini100"

    # Determine which new arms need GPU inference (FR-D2 and FR-E9 are already in base_cache!)
    cached_in_base = set(all_cpx[0]["arms"].keys())
    need_specs: List[Tuple[str, str]] = []
    for name, ckpath in specs:
        if name in cached_in_base:
            print(f"[BLIND BASE CACHE HIT] {bench_kind}/{name}", flush=True)
            continue
        cp = bcache_dir / f"{bench_kind}_{tag_sz}_{name}.pt"
        if (not args.force) and cp.exists():
            part = torch.load(cp, map_location="cpu", weights_only=False)
            if set(part.keys()) >= set(target_keys):
                print(f"[BLIND ARM CACHE HIT] {bench_kind}/{name} ({len(part)} cpx)", flush=True)
                for k in target_keys:
                    cpx_by_key[k]["arms"][name] = part[k]
                continue
        need_specs.append((name, ckpath))

    if need_specs:
        print(f"Running BLIND {bench_kind} ({tag_sz}, N={len(target_keys)}) on GPUs {gpus} for: {[n for n, _ in need_specs]}", flush=True)
        if len(gpus) == 1:
            class _LQ:
                def __init__(self) -> None:
                    self.item = None
                def put(self, x: Any) -> None:
                    self.item = x
            lq = _LQ()
            tp = str(bcache_dir / f"_tmp_bl_{bench_kind}_{os.getpid()}_0.pt")
            _blind_worker(gpus[0], 0, 1, bench_kind, target_keys, str(base_cache_p), json.dumps(need_specs), args.qa_ckpt, args.prep_dir, args.af3_bundle, tp, lq)
            gid, ret_tp, err = lq.item
            if err is not None:
                raise RuntimeError(f"Blind worker GPU {gid} failed:\n{err}")
            inc_map = torch.load(ret_tp, map_location="cpu", weights_only=False)
            Path(ret_tp).unlink(missing_ok=True)
        else:
            ctx = mp.get_context("spawn")
            q = ctx.Queue()
            procs = []
            for ri, gid in enumerate(gpus):
                tp = str(bcache_dir / f"_tmp_bl_{bench_kind}_{os.getpid()}_{ri}.pt")
                p = ctx.Process(
                    target=_blind_worker,
                    args=(gid, ri, len(gpus), bench_kind, target_keys, str(base_cache_p), json.dumps(need_specs), args.qa_ckpt, args.prep_dir, args.af3_bundle, tp, q),
                )
                p.start()
                procs.append(p)
            inc_map: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
            for _ in gpus:
                gid, ret_tp, err = q.get()
                if err is not None:
                    for pp in procs:
                        pp.terminate()
                    raise RuntimeError(f"Blind worker GPU {gid} failed:\n{err}")
                inc_map.update(torch.load(ret_tp, map_location="cpu", weights_only=False))
                Path(ret_tp).unlink(missing_ok=True)
            for pp in procs:
                pp.join()

        # Save per-arm caches cleanly & merge into cpx_by_key
        for name, _ in need_specs:
            arm_dict = {k: inc_map[k][name] for k in target_keys}
            torch.save(arm_dict, bcache_dir / f"{bench_kind}_{tag_sz}_{name}.pt")
            for k in target_keys:
                cpx_by_key[k]["arms"][name] = arm_dict[k]

    if getattr(args, "blind_cache_only", False):
        print(f"[BLIND CACHE ONLY] Saved caches for {[n for n, _ in need_specs]} in {round(time.time()-t_all, 1)}s.", flush=True)
        return {"bench": bench_kind, "tag": tag_sz, "cache_only": True, "cached_arms": [n for n, _ in specs]}

    # Build arm evaluation order (include FR-D2_legacy + refs + FR-D2 + FR-E9 + all requested specs)
    extra_refs_list: List[str] = [x.strip() for x in getattr(args, "extra_blind_refs", "").split(",") if x.strip()]
    if args.full_blind:
        for r_def in ("FR-D2_legacy", "FR-D2", "FR-E9"):
            if r_def not in extra_refs_list:
                extra_refs_list.append(r_def)

    arm_policy_map: Dict[str, Tuple[str, str, float, float]] = {}  # display_name -> (raw_arm_key, policy, tc, tn)
    eval_arms: List[str] = []
    if args.full_blind and "FR-D2" in all_cpx[0]["arms"]:
        eval_arms.append("FR-D2_legacy")
        arm_policy_map["FR-D2_legacy"] = ("FR-D2", "fr_d2_legacy_002", 0.0, 0.02)
    for a in ([args.blind_ref_arm] + extra_refs_list + ["FR-D2", "FR-E9"] + [n for n, _ in specs]):
        if a in all_cpx[0]["arms"] and a not in eval_arms:
            eval_arms.append(a)
            arm_policy_map[a] = (a, "gated_v3", 0.0, 0.05)
    pcfg = {"policy": "gated_v3", "tau_clash": 0.0, "tau_clean": 0.05}

    report: Dict[str, Any] = {
        "bench": bench_kind, "tag": tag_sz, "n_complexes": len(all_cpx),
        "ref_arm": args.blind_ref_arm, "extra_refs": extra_refs_list, "locked_policy": pcfg,
        "elapsed_sec": round(time.time() - t_all, 1), "arms": {},
    }

    if bench_kind == "test519":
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
        ref_by_sub: Dict[str, Tuple[Any, Any]] = {}
        all_blocks_by_arm: Dict[str, Dict[str, Tuple[Any, Any]]] = {}
        for aname in eval_arms:
            raw_key, pol_name, tc_v, tn_v = arm_policy_map[aname]
            aout: Dict[str, Any] = {"locked_policy": {"policy": pol_name, "tau_clash": tc_v, "tau_clean": tn_v}, "subsets": {}, "aux_policies_all": {}}
            all_blocks_by_arm[aname] = {}
            for sn, sub in subsets.items():
                rk1, rk10 = ref_by_sub.get(sn, (None, None))
                nb = 2000 if sn in ("all", "novel_ag", "non_near_dup") else 1000
                rs, bk1, bk10 = _summarize_arm_subset(sub, raw_key, pol_name, tc_v, tn_v, n_boot=nb, ref_k1_blocks=rk1, ref_k10_blocks=rk10)
                aout["subsets"][sn] = rs
                all_blocks_by_arm[aname][sn] = (bk1, bk10)
                if aname == args.blind_ref_arm:
                    ref_by_sub[sn] = (bk1, bk10)
                if extra_refs_list and aname not in ("FR-D2_legacy", "FR-D2", "FR-E9"):
                    extra_vs: Dict[str, Any] = {}
                    for r_arm in extra_refs_list:
                        if r_arm != aname and r_arm in all_blocks_by_arm and sn in all_blocks_by_arm[r_arm]:
                            er1, er10 = all_blocks_by_arm[r_arm][sn]
                            extra_vs[r_arm] = {
                                "k1": _paired_blocks(bk1, er1, nb),
                                "k10": _paired_blocks(bk10, er10, nb),
                            }
                    if extra_vs:
                        aout["subsets"][sn]["paired_vs_refs"] = extra_vs
            rk1, rk10 = ref_by_sub.get("all", (None, None))
            aout["aux_policies_all"]["raw_1.0"], _, _ = _summarize_arm_subset(
                subsets["all"], raw_key, "raw_1.0", 0.0, 0.05, n_boot=1000,
                ref_k1_blocks=(rk1 if aname != args.blind_ref_arm else None),
                ref_k10_blocks=(rk10 if aname != args.blind_ref_arm else None),
            )
            report["arms"][aname] = aout
            cm = aout["subsets"]["all"]["k1"]["complex_macro"]; inp, out = cm["input"], cm["out"]
            cm_n = aout["subsets"]["novel_ag"]["k1"]["complex_macro"]
            cm_v = aout["subsets"]["vhh"]["k1"]["complex_macro"]
            p_in = aout["subsets"]["all"]["k1"]["paired_vs_input"]["dockq"].get("p_value_norm", 1.0)
            vs_ref = ""
            if "paired_vs_fr_d2" in aout["subsets"]["all"]["k1"]:
                rp = aout["subsets"]["all"]["k1"]["paired_vs_fr_d2"]["dockq"]
                vs_ref = f" vs{args.blind_ref_arm}={rp['mean']:+.5f}(p={rp.get('p_value_norm',1):.2e})"
            print(
                f"[BLIND TEST N={len(all_cpx)}] {aname:15s} | All dDq={out['dockq']-inp['dockq']:+.5f}(p={p_in:.2e}){vs_ref} "
                f"dF1={out['dockq_f1']-inp['dockq_f1']:+.5f} dIR={out['irmsd']-inp['irmsd']:+.4f} dLR={out['lrmsd']-inp['lrmsd']:+.4f} "
                f"BB30={inp['bb_clash_30']:.3f}->{out['bb_clash_30']:.3f} g={aout['subsets']['all']['k1']['gates']['n_gates']}/4 "
                f"| NovAg={cm_n['out']['dockq']-cm_n['input']['dockq']:+.5f} VHH={cm_v['out']['dockq']-cm_v['input']['dockq']:+.5f}",
                flush=True,
            )
    else:
        seq_leak = json.loads((CODE_ROOT / "runs/force_equi_qa_20261205/af3_seq_leakage.json").read_text())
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
        first_raw = arm_policy_map[eval_arms[0]][0]
        strata_specs = [
            ("incorrect_lt_0.23", 0.0, 0.23),
            ("refinable_ge_0.23", 0.23, 1.01),
            ("acceptable_0.23_0.49", 0.23, 0.49),
            ("medium_0.49_0.80", 0.49, 0.80),
            ("high_0.80_1.01", 0.80, 1.01),
        ]
        capri_subsets = {
            lbl: [c for c in all_cpx if lo <= (sum(f["input"]["dockq"] for f in c["arms"][first_raw]) / 5.0) < hi]
            for lbl, lo, hi in strata_specs
        }
        ref_sub: Dict[str, Any] = {}
        ref_cap: Dict[str, Any] = {}
        all_sub_blks: Dict[str, Dict[str, Any]] = {}
        all_cap_blks: Dict[str, Dict[str, Any]] = {}
        for aname in eval_arms:
            raw_key, pol_name, tc_v, tn_v = arm_policy_map[aname]
            aout = {"locked_policy": {"policy": pol_name, "tau_clash": tc_v, "tau_clean": tn_v}, "subsets": {}, "capri_strata": {}, "aux_policies_all": {}}
            all_sub_blks[aname] = {}
            all_cap_blks[aname] = {}
            for sn, sub in subsets.items():
                if not sub:
                    continue
                nb = 2000 if sn in ("all", "strict_disjoint", "novel_ag_lt90") else 1000
                rs, blks = _summarize_af3_arm(sub, raw_key, pol_name, tc_v, tn_v, n_boot=nb, ref_blocks=ref_sub.get(sn))
                aout["subsets"][sn] = rs
                all_sub_blks[aname][sn] = blks
                if aname == args.blind_ref_arm:
                    ref_sub[sn] = blks
                if extra_refs_list and aname not in ("FR-D2_legacy", "FR-D2", "FR-E9"):
                    extra_vs = {}
                    for r_arm in extra_refs_list:
                        if r_arm != aname and r_arm in all_sub_blks and sn in all_sub_blks[r_arm]:
                            rb = all_sub_blks[r_arm][sn]
                            extra_vs[r_arm] = {
                                "k1_all5": _paired_blocks(blks["all"], rb["all"], nb),
                                "k1_plat_top1": _paired_blocks(blks["plat"], rb["plat"], nb),
                                "k5_qab_top1": _paired_blocks(blks["qa"], rb["qa"], nb),
                            }
                    if extra_vs:
                        aout["subsets"][sn]["paired_vs_refs"] = extra_vs
            for lbl, sub in capri_subsets.items():
                if not sub:
                    continue
                rc, blks = _summarize_af3_arm(sub, raw_key, pol_name, tc_v, tn_v, n_boot=1000, ref_blocks=ref_cap.get(lbl))
                aout["capri_strata"][lbl] = rc
                all_cap_blks[aname][lbl] = blks
                if aname == args.blind_ref_arm:
                    ref_cap[lbl] = blks
                if extra_refs_list and aname not in ("FR-D2_legacy", "FR-D2", "FR-E9"):
                    extra_vs = {}
                    for r_arm in extra_refs_list:
                        if r_arm != aname and r_arm in all_cap_blks and lbl in all_cap_blks[r_arm]:
                            rb = all_cap_blks[r_arm][lbl]
                            extra_vs[r_arm] = {
                                "k1_all5": _paired_blocks(blks["all"], rb["all"], 1000),
                                "k1_plat_top1": _paired_blocks(blks["plat"], rb["plat"], 1000),
                                "k5_qab_top1": _paired_blocks(blks["qa"], rb["qa"], 1000),
                            }
                    if extra_vs:
                        aout["capri_strata"][lbl]["paired_vs_refs"] = extra_vs
            aout["aux_policies_all"]["raw_1.0"], _ = _summarize_af3_arm(
                subsets["all"], raw_key, "raw_1.0", 0.0, 0.05, n_boot=1000,
                ref_blocks=(ref_sub.get("all") if aname != args.blind_ref_arm else None),
            )
            report["arms"][aname] = aout
            cm = aout["subsets"]["all"]["k1_all5"]["complex_macro"]; inp, out = cm["input"], cm["out"]
            ref_cm = aout["capri_strata"]["refinable_ge_0.23"]["k1_all5"]["complex_macro"]
            vhh_cm = aout["subsets"]["vhh"]["k1_all5"]["complex_macro"]
            print(
                f"[BLIND AF3  N={len(all_cpx)}] {aname:15s} | All5 dDq={out['dockq']-inp['dockq']:+.5f} "
                f"dF1={out['dockq_f1']-inp['dockq_f1']:+.5f} dIR={out['irmsd']-inp['irmsd']:+.4f} "
                f"BB30={inp['bb_clash_30']:.3f}->{out['bb_clash_30']:.3f} "
                f"| Refinable={ref_cm['out']['dockq']-ref_cm['input']['dockq']:+.5f} VHH={vhh_cm['out']['dockq']-vhh_cm['input']['dockq']:+.5f}",
                flush=True,
            )
    return report


if __name__ == "__main__":
    main()
