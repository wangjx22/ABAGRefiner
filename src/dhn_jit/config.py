"""Strict schema validation for DHN-JiT configuration dictionaries."""

from __future__ import annotations

import difflib
from typing import Any, Dict, FrozenSet, Iterable, Mapping, Optional

CANONICAL_CONFIG_SCHEMA: Dict[str, FrozenSet[str]] = {
    "model": frozenset(
        {
            "hidden_size",
            "depth",
            "num_heads",
            "mlp_ratio",
            "bottleneck_dim",
            "in_context_len",
            "in_context_start",
            "pair_rbf_bins",
            "pair_cutoff",
            "backbone_parameterization",
            "supernode_patch_size",
            "interface_cutoff",
            "enable_dhn",
            "hamiltonian_dim",
            "hamiltonian_layers",
            "hamiltonian_heads",
            "latent_z_dim",
            "dhn_block_steps",
            "dhn_dt",
            "dhn_noise_max",
            "use_zt_minus_mean",
            "enable_antigen_rigid",
            "chain_aware_rope",
            "arch_type",
            "edge_dim",
            "num_recycles",
            "k_intra",
            "k_inter",
            "pocket_cutoff",
            "pocket_max_nodes",
            "aa_dropout",
            "attn_drop",
            "drop",
            "drop_path",
            "use_sparse_ipa",
            "ipa_num_points",
            "rigid_only",
            "rigid_first_recycle",
            "rigid_max_trans",
            "rigid_max_rot_deg",
            "flex_max_trans",
            "flex_max_rot_deg",
        }
    ),
    "bridge": frozenset(
        {
            "p_mean",
            "p_std",
            "t_eps",
            "source_noise_std",
            "cfg_dropout_prob",
            "cfg_scale",
            "ode_steps",
            "ode_method",
            "hamiltonian_guidance",
            "peptide_guidance",
            "ema_decay1",
            "ema_decay2",
            "t_zero_prob",
        }
    ),
    "loss": frozenset(
        {
            "weight_jit_v",
            "weight_fape",
            "weight_geom",
            "weight_peptide_bond",
            "weight_dhn_eom",
            "weight_dhn_denoise",
            "weight_dhn_rank",
            "rank_margin",
            "geom_time_weight",
            "geom_ref_mode",
            "geom_interior_only",
            "huber_beta_v",
            "huber_beta_geom",
            "weight_rigid_v",
            "weight_contact",
            "fape_inter_chain_weight",
            "rigid_target_mode",
            "rigid_target_cutoff",
            "fape_all5",
            "weight_clash5",
            "contact_fp_weight",
            "weight_flex_tether",
            "weight_rot_reg",
            "outlier_downweight_irmsd",
            "recycle_loss_weights",
        }
    ),
    # Frozen protein-LM features are a data-side input, not a trainable module.
    # The PLM never enters the optimizer state; only a zero-initialized adapter does.
    "plm": frozenset(
        {
            "enabled",
            "model_id",
            "revision",
            "layer",
            "feature_dim",
            "adapter_hidden",
            "cache_dir",
            "split_tag",
            "local_files_only",
            "build_missing",
            "strict_model",
            "device",
            "adapter_dropout",
            "adapter_weight_decay",
            "feature_sources",
        }
    ),
    "data": frozenset(
        {
            "num_decoys_per_step",
            "anchor_mode",
            "burnin_decoys",
            "cache_dir",
            "se3_aug_enabled",
            "se3_aug_prob",
            "se3_aug_rad_min",
            "se3_aug_rad_max",
            "se3_aug_tan_std",
            "se3_aug_rot_deg",
            "se3_aug_iface_cutoff",
            "gt_basin_prob",
            "gt_basin_rigid_trans",
            "gt_basin_rigid_rot_deg",
            "gt_basin_flex_trans",
            "gt_basin_flex_rot_deg",
        }
    ),
    "train": frozenset(
        {
            "lr",
            "weight_decay",
            "grad_clip",
            "epochs",
            "batch_size",
            "grad_accum_steps",
            "amp_dtype",
            "tf32",
            "compile_jit",
            "compile_mode",
            "num_workers",
            "prefetch_factor",
            "bucket_batching",
            "val_every",
            "log_interval",
            "checkpoint_every_steps",
            "checkpoint_every_seconds",
            "keep_last_epochs",
            "seed",
        }
    ),
    "schedule": frozenset(
        {
            "ema_decay1",
            "ema_decay2",
        }
    ),
}


def validate_config_schema(
    cfg: Mapping[str, Any],
    sections: Optional[Iterable[str]] = None,
) -> None:
    """Validate configuration sections and keys against the canonical DHN-JiT schema.

    Raises ValueError immediately if an unknown section or drifted/legacy key is present,
    preventing silent `.get(...)` fallback bugs across YAML configs and experiments.
    """
    if not isinstance(cfg, Mapping):
        raise ValueError(f"Expected mapping config, got {type(cfg).__name__}")

    if sections is None:
        unknown_sections = sorted(set(cfg.keys()) - set(CANONICAL_CONFIG_SCHEMA.keys()))
        if unknown_sections:
            raise ValueError(
                f"Unknown top-level config section(s): {unknown_sections}. "
                f"Allowed sections: {sorted(CANONICAL_CONFIG_SCHEMA.keys())}"
            )
        target_sections = list(cfg.keys())
    else:
        target_sections = [s for s in sections if s in cfg]

    errors = []
    for sec in target_sections:
        allowed = CANONICAL_CONFIG_SCHEMA.get(sec)
        if allowed is None:
            errors.append(f"Unknown section {sec!r}")
            continue
        sub = cfg.get(sec)
        if sub is None:
            continue
        if not isinstance(sub, Mapping):
            errors.append(f"Section {sec!r} must be a mapping, got {type(sub).__name__}")
            continue
        for key in sub.keys():
            if key not in allowed:
                hint = difflib.get_close_matches(str(key), sorted(allowed), n=2, cutoff=0.45)
                hint_msg = f" (did you mean {hint}?)" if hint else f" (allowed: {sorted(allowed)})"
                errors.append(f"{sec}.{key}{hint_msg}")

    if errors:
        raise ValueError("Invalid DHN-JiT config key(s): " + "; ".join(errors))
