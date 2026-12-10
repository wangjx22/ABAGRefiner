"""Synergy Champion Refiner (`SynergyEquiRefiner`, `M6_synergy` / `FR-F`).

Combines ONLY the four strictly `Val(68)`-verified orthogonal architectural winners from Phase 1:
  1. `K1` (`KaimingEquiRefiner`): DiT `AdaLN-Zero` observable modality/energy/recycle conditioning
     (zero-init output projections) + `SparseInterfacePairTriangle` top-K<=32 interface pair-triangle.
  2. `B1` (`OpenDDE-v2`): 4-factor outward surface-normal shape complementarity & anchor compliance.
  3. `M2` (`Meta-LineSearch`): Recycle-to-recycle SE(3) geodesic backtracking & curvature damping.
  4. `M3` (`MetaOptEquiRefiner`): 36D RMS-preconditioned label-free First-Order Meta-SGD test-time
     physical adaptation (`tta_steps=2`, strictly label-free physical energy funnel, `torch.no_grad()`
     safe in `eval()`, zero persistent state mutation).

Also overrides `forward_rl_group(...)` so Stage-2 `RLOO-GRPO` alignment (`M4`, `rl-align`) operates
with exact consistency across `c_emb`, `df_tri_w`, `Meta-LineSearch`, and `Meta-SGD TTA` (so step-0
deterministic `eval()` output equals the `g=0` mean rollout identically with `KL == 0.0`).

Zero-leakage guarantee:
  - ZERO `gt` / `gt_mask` arguments in `forward`, `_run_label_free_meta_tta`, or `forward_rl_group`.
  - Strictly $SE(3)$-equivariant (`< 5e-3 A` on VH+VL & VHH with `tta_steps=2` active in `eval()`).
  - Exact `B=2 vs B=1` deterministic batch parity (`< 1e-3 A`) & covalent `|Δd_CN| <= 0.002 A`.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from dhn_jit.models.kaiming_equi_blocks import KaimingEquiRefiner
from dhn_jit.models.meta_optimizer_se3 import (
    MetaSGDFastModulatorBank,
    compute_label_free_phys_funnel_per_sample,
)


class SynergyEquiRefiner(KaimingEquiRefiner):
    """Unified SE(3)-Equivariant Synergy Champion combining K1 + B1 + M2 + M3 (+ M4 RL policy support)."""

    def __init__(
        self,
        arch_mode: str = "senm_hinge",
        hidden_size: int = 128,
        depth: int = 3,
        num_heads: int = 4,
        edge_dim: int = 48,
        mlp_ratio: float = 2.0,
        num_recycles: int = 2,
        k_intra: int = 20,
        k_inter: int = 24,
        pocket_cutoff: float = 12.0,
        pocket_max_nodes: int = 224,
        attn_drop: float = 0.10,
        drop: float = 0.15,
        drop_path: float = 0.05,
        ag_max_trans: float = 1.15,
        ag_max_rot_deg: float = 4.5,
        vl_max_trans: float = 0.25,
        vl_max_rot_deg: float = 2.0,
        ag_net_gate_bias: Optional[float] = None,
        decouple_stage1: bool = True,
        use_eq_gate: bool = True,
        # B1 + M2
        use_opendde_sc: bool = True,
        use_meta_linesearch: bool = True,
        # M4 RL Policy head (enabled in Stage-2)
        use_policy_head: bool = False,
        # K1 AdaLN-Zero + Sparse Zone-0 Pair-Triangle
        use_adaln_zero: bool = True,
        adaln_cond_dim: int = 64,
        use_pair_tri: bool = True,
        tri_top_k: int = 32,
        tri_pair_dim: int = 32,
        tri_num_heads: int = 4,
        # M3 36D RMS-Preconditioned Label-Free Meta-SGD TTA
        tta_steps: int = 2,
        tta_init_lr_logit: float = -2.0,
        tta_lr_min: float = 1e-4,
        tta_lr_max: float = 0.40,
        tta_trust_l2: float = 0.002,
        tta_grad_eps: float = 0.005,
        tta_grad_clip_elem: float = 2.5,
        tta_all_recycles: bool = True,
        tta_use_opendde_sc: bool = True,
        tta_w_clash: float = 2.0,
        tta_w_disp: float = 0.30,
        tta_w_contact: float = 0.60,
        tta_w_cn: float = 25.0,
        tta_w_strain: float = 0.30,
        tta_w_sc: float = 0.35,
        # Optional Class-B clean engineering fixes (default False for 100% backward compatibility)
        clean_b_fixes: bool = False,
    ) -> None:
        self.clean_b_fixes = bool(clean_b_fixes)
        # Disable base single-step `fast_mod`; manage 36D Meta-SGD `meta_fast_mod` directly
        super().__init__(
            arch_mode=arch_mode,
            hidden_size=hidden_size,
            depth=depth,
            num_heads=num_heads,
            edge_dim=edge_dim,
            mlp_ratio=mlp_ratio,
            num_recycles=num_recycles,
            k_intra=k_intra,
            k_inter=k_inter,
            pocket_cutoff=pocket_cutoff,
            pocket_max_nodes=pocket_max_nodes,
            attn_drop=attn_drop,
            drop=drop,
            drop_path=drop_path,
            ag_max_trans=ag_max_trans,
            ag_max_rot_deg=ag_max_rot_deg,
            vl_max_trans=vl_max_trans,
            vl_max_rot_deg=vl_max_rot_deg,
            ag_net_gate_bias=ag_net_gate_bias,
            decouple_stage1=decouple_stage1,
            use_eq_gate=use_eq_gate,
            use_opendde_sc=use_opendde_sc,
            use_meta_linesearch=use_meta_linesearch,
            use_fast_modulators=False,
            tta_steps=0,
            use_policy_head=use_policy_head,
            use_adaln_zero=use_adaln_zero,
            adaln_cond_dim=adaln_cond_dim,
            use_pair_tri=use_pair_tri,
            tri_top_k=tri_top_k,
            tri_pair_dim=tri_pair_dim,
            tri_num_heads=tri_num_heads,
            ipa_rel_agg=self.clean_b_fixes,
            smooth_z0_cap=self.clean_b_fixes,
            strict_zero_init_b1_m2=self.clean_b_fixes,
            sym_tri_force=self.clean_b_fixes,
            recompute_ff_after_bt=self.clean_b_fixes,
        )
        self.meta_tta_steps = int(tta_steps)
        self.tta_trust_l2 = float(tta_trust_l2)
        self.tta_grad_eps = float(tta_grad_eps)
        self.tta_grad_clip_elem = float(tta_grad_clip_elem)
        self.tta_all_recycles = bool(tta_all_recycles)
        self.tta_use_opendde_sc = bool(tta_use_opendde_sc)
        self.tta_w_clash = float(tta_w_clash)
        self.tta_w_disp = float(tta_w_disp)
        self.tta_w_contact = float(tta_w_contact)
        self.tta_w_cn = float(tta_w_cn)
        self.tta_w_strain = float(tta_w_strain)
        self.tta_w_sc = float(tta_w_sc)
        self.meta_fast_mod = MetaSGDFastModulatorBank(
            init_inner_lr_logit=tta_init_lr_logit,
            lr_min=tta_lr_min,
            lr_max=tta_lr_max,
        )

    def _run_label_free_meta_tta(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        x_work: torch.Tensor,
        ff_cur: torch.Tensor,
        tr: Dict[str, Any],
        aatype: torch.Tensor,
        chain_type: torch.Tensor,
        cdr_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        peptide_bond_mask: Optional[torch.Tensor],
        chain_ids: Optional[Sequence[Sequence[str]]],
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Multi-step First-Order Meta-SGD inner adaptation strictly without labels (torch.no_grad() safe)."""
        B = x_work.shape[0]
        meta = tr["meta"]
        phi0_b = self.meta_fast_mod.phi0.unsqueeze(0).expand(B, -1)
        alpha_b = self.meta_fast_mod.get_inner_lr().unsqueeze(0)

        if self.meta_tta_steps <= 0:
            return phi0_b, {"l_self_before": None, "l_self_steps": [], "phi_delta_norm": 0.0}

        g_accum = torch.zeros_like(phi0_b)
        l_steps: List[float] = []
        ls_ctrl_det = None if tr["ls_ctrl"] is None else {k: v.detach() for k, v in tr["ls_ctrl"].items()}
        c_emb_det = None if tr["c_emb"] is None else tr["c_emb"].detach()
        df_tri_det = None if tr["df_tri_w"] is None else tr["df_tri_w"].detach()

        with torch.enable_grad():
            phi0_det = phi0_b.detach()
            alpha_det = alpha_b.detach()
            phi_leaf = phi0_det.clone().requires_grad_(True)

            for tstep in range(self.meta_tta_steps):
                md_try = self.meta_fast_mod.unpack(phi_leaf)
                dec_try = self._decode_stage1_stage2(
                    h=h.detach(),
                    e=e.detach(),
                    x_cur=x_work.detach(),
                    ff_cur=ff_cur.detach(),
                    ff_z0=tr["ff_z0"].detach(),
                    aatype=aatype,
                    chain_type=chain_type,
                    cdr_mask=cdr_mask,
                    valid_mask=valid_mask,
                    peptide_bond_mask=peptide_bond_mask,
                    meta=meta,
                    idx_z0=tr["idx_z0"],
                    val_z0=tr["val_z0"],
                    nbr_idx=tr["nbr_idx"],
                    nbr_valid=tr["nbr_valid"],
                    nbr_inter=tr["nbr_inter"],
                    ct_pkt=tr["ct_pkt"],
                    sr_pkt=tr["sr_pkt"],
                    R_pkt=tr["R_pkt"],
                    t_pkt=tr["t_pkt"],
                    chain_ids=chain_ids,
                    ls_ctrl=ls_ctrl_det,
                    mod_dict=md_try,
                    keep_s1_grad=True,
                    c_emb=c_emb_det,
                    df_tri_w=df_tri_det,
                )
                ls_per_b = compute_label_free_phys_funnel_per_sample(
                    coords=dec_try["x_next"],
                    x0_ref=x_work.detach(),
                    chain_type=chain_type,
                    cdr_mask=cdr_mask,
                    d_locus=meta["d_locus"],
                    aatype=aatype,
                    valid_mask=valid_mask,
                    peptide_bond_mask=peptide_bond_mask,
                    use_opendde_sc=self.tta_use_opendde_sc,
                    w_clash=self.tta_w_clash,
                    w_disp=self.tta_w_disp,
                    w_contact=self.tta_w_contact,
                    w_cn=self.tta_w_cn,
                    w_strain=self.tta_w_strain,
                    w_sc=self.tta_w_sc,
                )
                tr_pen = 0.5 * self.tta_trust_l2 * (phi_leaf - phi0_det).square().sum(dim=-1)
                e_inner = ls_per_b + tr_pen
                l_steps.append(float(ls_per_b.detach().mean().item()))

                g_phi = torch.autograd.grad(e_inner.sum(), phi_leaf, create_graph=False)[0]
                g_phi = torch.nan_to_num(g_phi, nan=0.0, posinf=0.0, neginf=0.0)
                g_rms = torch.sqrt(g_phi.square().mean(dim=-1, keepdim=True) + self.tta_grad_eps ** 2)
                g_step = (g_phi / g_rms).clamp(-self.tta_grad_clip_elem, self.tta_grad_clip_elem)

                g_det = g_step.detach()
                g_accum = g_accum + g_det
                if tstep < self.meta_tta_steps - 1:
                    phi_leaf = (phi_leaf.detach() - alpha_det * g_det).requires_grad_(True)

        phi_adapted = phi0_b - alpha_b * g_accum
        delta_norm = float((phi_adapted.detach() - phi0_b.detach()).norm(dim=-1).mean().item())
        tta_info = {
            "l_self_before": l_steps[0] if l_steps else None,
            "l_self_steps": l_steps,
            "phi_delta_norm": delta_norm,
        }
        return phi_adapted, tta_info

    def forward(
        self,
        x0: torch.Tensor,
        aatype: torch.Tensor,
        chain_type: torch.Tensor,
        cdr_mask: torch.Tensor,
        fine_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        peptide_bond_mask: Optional[torch.Tensor],
        force_fn: Callable[[torch.Tensor], torch.Tensor],
        init_force_feat: Optional[torch.Tensor] = None,
        chain_ids: Optional[Sequence[Sequence[str]]] = None,
    ) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
        """Run K-recycle full-structure refinement with K1 + B1 + M2 + M3 (exact AllostericEquiRefiner API)."""
        B, N, _, _ = x0.shape
        dev = x0.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            x_cur = x0.float()
            vf = valid_mask.float().unsqueeze(-1)
            center = (x_cur[:, :, 1, :] * vf).sum(dim=1, keepdim=True) / vf.sum(dim=1, keepdim=True).clamp_min(1.0)
            x_cur = torch.where(valid_mask[:, :, None, None], x_cur - center.unsqueeze(2), x_cur.new_zeros(()))

        h_prev_full = x_cur.new_zeros((B, N, self.hidden_size))
        x_prev: Optional[torch.Tensor] = None
        ff_prev: Optional[torch.Tensor] = None
        recycle_outputs: List[Dict[str, Any]] = []
        b_idx = torch.arange(B, device=dev).unsqueeze(1)

        for rec in range(self.num_recycles):
            if rec > 0:
                x_cur = x_cur.detach()
                h_prev_full = h_prev_full.detach()
            ff_cur = init_force_feat if (rec == 0 and init_force_feat is not None) else force_fn(x_cur.detach())

            tr = self._run_trunk_recycle(
                rec=rec, x_cur=x_cur, ff_cur=ff_cur, h_prev_full=h_prev_full,
                x_prev=x_prev, ff_prev=ff_prev, aatype=aatype, chain_type=chain_type,
                cdr_mask=cdr_mask, valid_mask=valid_mask, peptide_bond_mask=peptide_bond_mask,
                chain_ids=chain_ids, force_fn=force_fn,
            )
            x_work = tr["x_cur"]
            ff_work = tr["ff_cur"]
            meta = tr["meta"]
            h, e = tr["h"], tr["e"]

            mod_dict = None
            tta_info: Dict[str, Any] = {}
            if self.tta_all_recycles or (rec == self.num_recycles - 1):
                phi_adapted, tta_info = self._run_label_free_meta_tta(
                    h=h, e=e, x_work=x_work, ff_cur=ff_work, tr=tr,
                    aatype=aatype, chain_type=chain_type, cdr_mask=cdr_mask,
                    valid_mask=valid_mask, peptide_bond_mask=peptide_bond_mask,
                    chain_ids=chain_ids,
                )
                mod_dict = self.meta_fast_mod.unpack(phi_adapted)

            dec = self._decode_stage1_stage2(
                h=h, e=e, x_cur=x_work, ff_cur=ff_work, ff_z0=tr["ff_z0"],
                aatype=aatype, chain_type=chain_type, cdr_mask=cdr_mask, valid_mask=valid_mask,
                peptide_bond_mask=peptide_bond_mask, meta=meta, idx_z0=tr["idx_z0"], val_z0=tr["val_z0"],
                nbr_idx=tr["nbr_idx"], nbr_valid=tr["nbr_valid"], nbr_inter=tr["nbr_inter"],
                ct_pkt=tr["ct_pkt"], sr_pkt=tr["sr_pkt"], R_pkt=tr["R_pkt"], t_pkt=tr["t_pkt"],
                chain_ids=chain_ids, ls_ctrl=tr["ls_ctrl"], mod_dict=mod_dict,
                c_emb=tr["c_emb"], df_tri_w=tr["df_tri_w"],
            )
            x_next = dec["x_next"]
            x_macro = dec["x_macro"]
            x_macro_s2 = dec["x_macro_s2"]
            piv_info = dec["piv_info"]

            l_self_after: Optional[float] = None
            if tta_info.get("l_self_before") is not None:
                with torch.no_grad():
                    l_self_after = float(
                        compute_label_free_phys_funnel_per_sample(
                            coords=x_next.detach(), x0_ref=x_work.detach(),
                            chain_type=chain_type, cdr_mask=cdr_mask, d_locus=meta["d_locus"],
                            aatype=aatype, valid_mask=valid_mask, peptide_bond_mask=peptide_bond_mask,
                            use_opendde_sc=self.tta_use_opendde_sc, w_clash=self.tta_w_clash,
                            w_disp=self.tta_w_disp, w_contact=self.tta_w_contact,
                            w_cn=self.tta_w_cn, w_strain=self.tta_w_strain, w_sc=self.tta_w_sc,
                        ).mean().item()
                    )

            with torch.amp.autocast(device_type=dev.type, enabled=False):
                x_next_w = x_next.float() + center.unsqueeze(2)
                x_macro_w = x_macro.float() + center.unsqueeze(2)
                p_ag_w = piv_info["p_ag"] + center.squeeze(1)
                p_vl_w = piv_info["p_vl"] + center.squeeze(1)

            rec_dict: Dict[str, Any] = {
                "coords": x_next_w,
                "x_rigid": x_macro_w,
                "delta_t": dec["dt_ag"],
                "omega": dec["om_ag"],
                "delta_t_vl": dec["dt_vl"],
                "omega_vl": dec["om_vl"],
                "g_eq_rig": dec["g_eq_rig"],
                "g_eq_flex": dec["g_eq_flex"],
                "p_ag": p_ag_w,
                "p_vl": p_vl_w,
                "sub_role": meta["sub_role"],
                "role7": meta["role7"],
                "d_locus": meta["d_locus"],
                "gamma0": meta["gamma0"],
                "has_vl": meta["has_vl"],
                "df": (x_next.float() - x_macro_s2.float()),
            }
            if tr["ls_ctrl"] is not None:
                rec_dict["beta_bt"] = tr["ls_ctrl"]["beta_bt"]
            if tta_info.get("l_self_before") is not None:
                rec_dict["l_self_before"] = tta_info["l_self_before"]
                rec_dict["l_self_after"] = l_self_after
                rec_dict["l_self_steps"] = list(tta_info["l_self_steps"]) + [l_self_after]
                rec_dict["phi_delta_norm"] = tta_info["phi_delta_norm"]
            recycle_outputs.append(rec_dict)

            x_prev = x_cur.detach()
            ff_prev = ff_work.detach()
            h_prev_full = x_cur.new_zeros((B, N, self.hidden_size))
            h_prev_full[b_idx, tr["idx_z0"]] = h
            x_cur = x_next

        return recycle_outputs[-1]["coords"], recycle_outputs

    def forward_rl_group(
        self,
        x0: torch.Tensor,
        aatype: torch.Tensor,
        chain_type: torch.Tensor,
        cdr_mask: torch.Tensor,
        fine_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        peptide_bond_mask: Optional[torch.Tensor],
        force_fn: Callable[[torch.Tensor], torch.Tensor],
        init_force_feat: Optional[torch.Tensor] = None,
        chain_ids: Optional[Sequence[Sequence[str]]] = None,
        group_size: int = 6,
        ref_model: Optional["SynergyEquiRefiner"] = None,
    ) -> Dict[str, Any]:
        """Stage-2 RL group rollout with full K1 + B1 + M2 + M3 consistency (exact g=0 == deterministic forward)."""
        assert self.use_policy_head and self.policy_head is not None, "forward_rl_group requires use_policy_head=True"
        B, N, _, _ = x0.shape
        G = int(group_size)
        dev = x0.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            x_cur = x0.float()
            vf = valid_mask.float().unsqueeze(-1)
            center = (x_cur[:, :, 1, :] * vf).sum(dim=1, keepdim=True) / vf.sum(dim=1, keepdim=True).clamp_min(1.0)
            x_cur = torch.where(valid_mask[:, :, None, None], x_cur - center.unsqueeze(2), x_cur.new_zeros(()))

        h_prev_full = x_cur.new_zeros((B, N, self.hidden_size))
        x_prev: Optional[torch.Tensor] = None
        ff_prev: Optional[torch.Tensor] = None
        b_idx = torch.arange(B, device=dev).unsqueeze(1)

        # Early recycles: exact match to eval() (including K1 c_emb/df_tri_w, M2 linesearch, M3 TTA)
        for rec in range(self.num_recycles - 1):
            with torch.no_grad():
                ff_cur = init_force_feat if (rec == 0 and init_force_feat is not None) else force_fn(x_cur.detach())
                tr = self._run_trunk_recycle(
                    rec=rec, x_cur=x_cur, ff_cur=ff_cur, h_prev_full=h_prev_full,
                    x_prev=x_prev, ff_prev=ff_prev, aatype=aatype, chain_type=chain_type,
                    cdr_mask=cdr_mask, valid_mask=valid_mask, peptide_bond_mask=peptide_bond_mask,
                    chain_ids=chain_ids, force_fn=force_fn,
                )
                ff_w0 = tr["ff_cur"]
                md0 = None
                if self.tta_all_recycles:
                    phi0_ad, _ = self._run_label_free_meta_tta(
                        h=tr["h"], e=tr["e"], x_work=tr["x_cur"], ff_cur=ff_w0, tr=tr,
                        aatype=aatype, chain_type=chain_type, cdr_mask=cdr_mask,
                        valid_mask=valid_mask, peptide_bond_mask=peptide_bond_mask,
                        chain_ids=chain_ids,
                    )
                    md0 = self.meta_fast_mod.unpack(phi0_ad)
                dec0 = self._decode_stage1_stage2(
                    h=tr["h"], e=tr["e"], x_cur=tr["x_cur"], ff_cur=ff_w0, ff_z0=tr["ff_z0"],
                    aatype=aatype, chain_type=chain_type, cdr_mask=cdr_mask, valid_mask=valid_mask,
                    peptide_bond_mask=peptide_bond_mask, meta=tr["meta"], idx_z0=tr["idx_z0"], val_z0=tr["val_z0"],
                    nbr_idx=tr["nbr_idx"], nbr_valid=tr["nbr_valid"], nbr_inter=tr["nbr_inter"],
                    ct_pkt=tr["ct_pkt"], sr_pkt=tr["sr_pkt"], R_pkt=tr["R_pkt"], t_pkt=tr["t_pkt"],
                    chain_ids=chain_ids, ls_ctrl=tr["ls_ctrl"], mod_dict=md0,
                    c_emb=tr["c_emb"], df_tri_w=tr["df_tri_w"],
                )
                x_prev = x_cur.detach()
                ff_prev = ff_w0.detach()
                h_prev_full = x_cur.new_zeros((B, N, self.hidden_size))
                h_prev_full[b_idx, tr["idx_z0"]] = tr["h"]
                x_cur = dec0["x_next"].detach()

        # Final recycle: trunk + M3 TTA ONCE, then deterministic mean + G stochastic rollouts
        rec_f = self.num_recycles - 1
        ff_cur = init_force_feat if (rec_f == 0 and init_force_feat is not None) else force_fn(x_cur.detach())
        tr = self._run_trunk_recycle(
            rec=rec_f, x_cur=x_cur, ff_cur=ff_cur, h_prev_full=h_prev_full,
            x_prev=x_prev, ff_prev=ff_prev, aatype=aatype, chain_type=chain_type,
            cdr_mask=cdr_mask, valid_mask=valid_mask, peptide_bond_mask=peptide_bond_mask,
            chain_ids=chain_ids, force_fn=force_fn,
        )
        x_work = tr["x_cur"]
        ff_work = tr["ff_cur"]
        meta = tr["meta"]
        h, e = tr["h"], tr["e"]

        phi_ad, _ = self._run_label_free_meta_tta(
            h=h, e=e, x_work=x_work, ff_cur=ff_work, tr=tr,
            aatype=aatype, chain_type=chain_type, cdr_mask=cdr_mask,
            valid_mask=valid_mask, peptide_bond_mask=peptide_bond_mask,
            chain_ids=chain_ids,
        )
        mod_dict = self.meta_fast_mod.unpack(phi_ad)
        mod_dict_det = {k: v.detach() for k, v in mod_dict.items()}
        ls_ctrl_det = None if tr["ls_ctrl"] is None else {k: v.detach() for k, v in tr["ls_ctrl"].items()}
        c_emb_det = None if tr["c_emb"] is None else tr["c_emb"].detach()
        df_tri_det = None if tr["df_tri_w"] is None else tr["df_tri_w"].detach()

        dec_mu = self._decode_stage1_stage2(
            h=h, e=e, x_cur=x_work, ff_cur=ff_work, ff_z0=tr["ff_z0"],
            aatype=aatype, chain_type=chain_type, cdr_mask=cdr_mask, valid_mask=valid_mask,
            peptide_bond_mask=peptide_bond_mask, meta=meta, idx_z0=tr["idx_z0"], val_z0=tr["val_z0"],
            nbr_idx=tr["nbr_idx"], nbr_valid=tr["nbr_valid"], nbr_inter=tr["nbr_inter"],
            ct_pkt=tr["ct_pkt"], sr_pkt=tr["sr_pkt"], R_pkt=tr["R_pkt"], t_pkt=tr["t_pkt"],
            chain_ids=chain_ids, ls_ctrl=tr["ls_ctrl"], mod_dict=mod_dict,
            c_emb=tr["c_emb"], df_tri_w=tr["df_tri_w"],
        )

        mu_ag = torch.cat([dec_mu["dt_ag_mu"], dec_mu["om_ag_mu"]], dim=-1)
        mu_z0 = dec_mu["u_loc_z0"]
        role_p = meta["role7"][b_idx, tr["idx_z0"]]
        std_ag = self.policy_head.get_ag_std().unsqueeze(0).expand(B, -1)
        std_z0 = self.policy_head.get_z0_std(role_p)
        val_z0_m = tr["val_z0"].unsqueeze(-1).expand(-1, -1, 6)

        if ref_model is not None:
            with torch.no_grad():
                tr_r = ref_model._run_trunk_recycle(
                    rec=rec_f, x_cur=x_cur, ff_cur=ff_cur, h_prev_full=h_prev_full,
                    x_prev=x_prev, ff_prev=ff_prev, aatype=aatype, chain_type=chain_type,
                    cdr_mask=cdr_mask, valid_mask=valid_mask, peptide_bond_mask=peptide_bond_mask,
                    chain_ids=chain_ids, force_fn=force_fn,
                )
                ff_wr = tr_r["ff_cur"]
                phi_r, _ = ref_model._run_label_free_meta_tta(
                    h=tr_r["h"], e=tr_r["e"], x_work=tr_r["x_cur"], ff_cur=ff_wr, tr=tr_r,
                    aatype=aatype, chain_type=chain_type, cdr_mask=cdr_mask,
                    valid_mask=valid_mask, peptide_bond_mask=peptide_bond_mask,
                    chain_ids=chain_ids,
                )
                md_r = ref_model.meta_fast_mod.unpack(phi_r)
                dec_r = ref_model._decode_stage1_stage2(
                    h=tr_r["h"], e=tr_r["e"], x_cur=tr_r["x_cur"], ff_cur=ff_wr, ff_z0=tr_r["ff_z0"],
                    aatype=aatype, chain_type=chain_type, cdr_mask=cdr_mask, valid_mask=valid_mask,
                    peptide_bond_mask=peptide_bond_mask, meta=tr_r["meta"], idx_z0=tr_r["idx_z0"], val_z0=tr_r["val_z0"],
                    nbr_idx=tr_r["nbr_idx"], nbr_valid=tr_r["nbr_valid"], nbr_inter=tr_r["nbr_inter"],
                    ct_pkt=tr_r["ct_pkt"], sr_pkt=tr_r["sr_pkt"], R_pkt=tr_r["R_pkt"], t_pkt=tr_r["t_pkt"],
                    chain_ids=chain_ids, ls_ctrl=tr_r["ls_ctrl"], mod_dict=md_r,
                    c_emb=tr_r["c_emb"], df_tri_w=tr_r["df_tri_w"],
                )
                mu_ag_ref = torch.cat([dec_r["dt_ag_mu"], dec_r["om_ag_mu"]], dim=-1)
                mu_z0_ref = dec_r["u_loc_z0"]
                std_ag_ref = ref_model.policy_head.get_ag_std().unsqueeze(0).expand(B, -1)
                std_z0_ref = ref_model.policy_head.get_z0_std(role_p)
            kl_b = (
                self.policy_head.gaussian_kl(mu_ag, std_ag, mu_ag_ref, std_ag_ref)
                + self.policy_head.gaussian_kl(mu_z0, std_z0, mu_z0_ref, std_z0_ref, mask=val_z0_m) / tr["val_z0"].float().sum(dim=1).clamp_min(1.0)
            )
        else:
            mu_ag_ref, mu_z0_ref = mu_ag.detach(), mu_z0.detach()
            std_ag_ref, std_z0_ref = std_ag.detach(), std_z0.detach()
            kl_b = x0.new_zeros((B,))

        coords_g_list = []
        logp_g_list = []
        logp_ref_list = []
        for g_i in range(G):
            with torch.no_grad():
                if g_i == 0:
                    act_ag = mu_ag.detach()
                    act_z0 = mu_z0.detach()
                    coords_g_list.append(dec_mu["x_next"].detach().float() + center.unsqueeze(2))
                else:
                    eps_ag = torch.randn_like(mu_ag) * std_ag.detach()
                    eps_z0 = torch.randn_like(mu_z0) * std_z0.detach() * tr["val_z0"].float().unsqueeze(-1)
                    act_ag = mu_ag.detach() + eps_ag
                    act_z0 = mu_z0.detach() + eps_z0
                    dec_g = self._decode_stage1_stage2(
                        h=h.detach(), e=e.detach(), x_cur=x_work.detach(), ff_cur=ff_work.detach(),
                        ff_z0=tr["ff_z0"].detach(), aatype=aatype, chain_type=chain_type,
                        cdr_mask=cdr_mask, valid_mask=valid_mask, peptide_bond_mask=peptide_bond_mask,
                        meta=meta, idx_z0=tr["idx_z0"], val_z0=tr["val_z0"],
                        nbr_idx=tr["nbr_idx"], nbr_valid=tr["nbr_valid"], nbr_inter=tr["nbr_inter"],
                        ct_pkt=tr["ct_pkt"], sr_pkt=tr["sr_pkt"], R_pkt=tr["R_pkt"], t_pkt=tr["t_pkt"],
                        chain_ids=chain_ids, ls_ctrl=ls_ctrl_det, mod_dict=mod_dict_det,
                        ag_noise_6=eps_ag, z0_noise_6=eps_z0,
                        c_emb=c_emb_det, df_tri_w=df_tri_det,
                    )
                    coords_g_list.append(dec_g["x_next"].float() + center.unsqueeze(2))

            lp_cur = (
                self.policy_head.gaussian_log_prob(act_ag, mu_ag, std_ag)
                + self.policy_head.gaussian_log_prob(act_z0, mu_z0, std_z0, mask=val_z0_m) / tr["val_z0"].float().sum(dim=1).clamp_min(1.0)
            )
            with torch.no_grad():
                lp_ref = (
                    self.policy_head.gaussian_log_prob(act_ag, mu_ag_ref, std_ag_ref)
                    + self.policy_head.gaussian_log_prob(act_z0, mu_z0_ref, std_z0_ref, mask=val_z0_m) / tr["val_z0"].float().sum(dim=1).clamp_min(1.0)
                )
            logp_g_list.append(lp_cur)
            logp_ref_list.append(lp_ref)

        return {
            "coords_bg": torch.stack(coords_g_list, dim=1),
            "logp_bg": torch.stack(logp_g_list, dim=1),
            "logp_ref_bg": torch.stack(logp_ref_list, dim=1),
            "kl_b": kl_b,
            "mu_coords": dec_mu["x_next"].float() + center.unsqueeze(2),
            "mu_x_rigid": dec_mu["x_macro"].float() + center.unsqueeze(2),
            "mu_rec": {
                "coords": dec_mu["x_next"].float() + center.unsqueeze(2),
                "x_rigid": dec_mu["x_macro"].float() + center.unsqueeze(2),
                "delta_t": dec_mu["dt_ag"],
                "omega": dec_mu["om_ag"],
                "delta_t_vl": dec_mu["dt_vl"],
                "omega_vl": dec_mu["om_vl"],
                "g_eq_rig": dec_mu["g_eq_rig"],
                "g_eq_flex": dec_mu["g_eq_flex"],
                "df": (dec_mu["x_next"].float() - dec_mu["x_macro_s2"].float()),
            },
        }
