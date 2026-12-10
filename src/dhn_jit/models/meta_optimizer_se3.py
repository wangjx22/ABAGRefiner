"""SE(3)-Equivariant Meta-Optimization & Label-Free Test-Time Physical Adaptation (`M3`: Phys-FOMAML / Meta-SGD).

Provides:
  - `MetaSGDFastModulatorBank`: 36D bounded physical modulator bank (`phi0`) + learned per-parameter
    positive inner learning rates (`alpha_fast > 0`) for First-Order Meta-SGD / FOMAML.
  - `compute_label_free_phys_funnel_per_sample`: Strictly label-free, strictly SE(3)-invariant
    differentiable physical energy funnel per complex `[B]` (ZERO `gt`/`gt_mask` arguments):
      1. Soft-core cross-chain steric clash repulsion (`< 3.2 A` + CrysA 5-atom matrix + non-worsening)
      2. Smooth attractive cross-chain dispersion / packing well (`3.5-6.0 A`, clash-gated)
      3. Contact-conservation hinge (`CB@5.5` with clash-relief allowance)
      4. Covalent peptide-bond `C-N` & intra-chain `CA` elastic integrity
      5. Lightweight OpenDDE outward-normal surface complementarity energy
  - `MetaOptEquiRefiner`: Subclass of `AllostericEquiRefiner` preserving the exact `forward(...)`
    signature and output dictionary keys while executing exact multi-step (`tta_steps=2`)
    First-Order Meta-SGD inner adaptation at both train and `eval()` time (even under `torch.no_grad()`),
    with per-sample bounded inner gradients, L2 trust-region anchoring, zero persistent state mutation,
    exact `B=2 vs B=1` parity, and strict `SE(3)` equivariance.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from dhn_jit.geometry.se3 import build_virtual_cb
from dhn_jit.models.allosteric_equi_refiner import AllostericEquiRefiner
from dhn_jit.models.nextgen_equi_modules import compute_opendde_shape_comp_fields


class MetaSGDFastModulatorBank(nn.Module):
    """36-dimensional Meta-SGD fast physical modulator bank (`phi0`, `alpha_fast > 0`).

    At `phi == 0`, every multiplicative gain is identically `exp(0) == 1.0` and every logit shift is `0.0`,
    giving an exact identity warm-start over `FR-E9`.

    Layout (`[B, 36]`):
      [0:6]   : Ag rigid force/torque channel log-gains
      [6:8]   : EqGate (rig, flex) logit shifts
      [8:14]  : Zone-0 force/torque channel log-gains
      [14:21] : Per-role7 compliance log-multipliers (0..6)
      [21:24] : CDR3 arch-hinge scale, Zone-0 cap scale, SENM u_cap scale
      [24:30] : SENM stiffness log-scales (k_cn, k_ang, k_3d, k_hb, k_rot, mu0)
      [30:32] : VL rigid (t, w) log-gains
      [32:36] : Global rigid (t, w) & global flexible (f, tau) trust damping
    """

    def __init__(
        self,
        init_inner_lr_logit: float = -2.6,
        lr_min: float = 1e-4,
        lr_max: float = 0.25,
    ) -> None:
        super().__init__()
        self.lr_min = float(lr_min)
        self.lr_max = float(lr_max)
        self.phi0 = nn.Parameter(torch.zeros(36, dtype=torch.float32))
        self.log_inner_lr = nn.Parameter(torch.full((36,), float(init_inner_lr_logit), dtype=torch.float32))

    def get_inner_lr(self) -> torch.Tensor:
        """Strictly positive per-parameter Meta-SGD inner learning rates `alpha_fast` in `[lr_min, lr_max]`."""
        return F.softplus(self.log_inner_lr).clamp(self.lr_min, self.lr_max)

    @staticmethod
    def unpack(phi_b: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Unpack `[B, 36]` modulators into smooth, bounded physical gains/offsets."""
        p = 0.8 * torch.tanh(phi_b.float() / 0.8)  # smooth bounded range (-0.8, +0.8)
        return {
            "ag_rig_gain": torch.exp(p[:, 0:6]),              # [B, 6]
            "eq_rig_shift": p[:, 6:7],                        # [B, 1]
            "eq_flex_shift": p[:, 7:8],                       # [B, 1]
            "z0_phys_gain": torch.exp(p[:, 8:14]),            # [B, 6]
            "role7_comp_gain": torch.exp(p[:, 14:21]),        # [B, 7]
            "hinge_gain": torch.exp(p[:, 21:22]),             # [B, 1]
            "z0_cap_gain": torch.exp(0.5 * p[:, 22:23]),      # [B, 1]
            "senm_cap_gain": torch.exp(0.5 * p[:, 23:24]),    # [B, 1]
            "senm_k_gain": torch.exp(p[:, 24:30]),            # [B, 6]
            "vl_rig_gain": torch.exp(p[:, 30:32]),            # [B, 2]
            "glob_rig_gain": torch.exp(0.6 * p[:, 32:34]),    # [B, 2]
            "glob_flex_gain": torch.exp(0.6 * p[:, 34:36]),   # [B, 2]
        }


def compute_label_free_phys_funnel_per_sample(
    coords: torch.Tensor,                       # [B, N, 4, 3]
    x0_ref: torch.Tensor,                       # [B, N, 4, 3]
    chain_type: torch.Tensor,                   # [B, N]
    cdr_mask: torch.Tensor,                     # [B, N]
    d_locus: torch.Tensor,                      # [B, N]
    aatype: torch.Tensor,                       # [B, N]
    valid_mask: torch.Tensor,                   # [B, N]
    peptide_bond_mask: Optional[torch.Tensor],
    use_opendde_sc: bool = True,
    w_clash: float = 2.0,
    w_disp: float = 0.20,
    w_contact: float = 0.60,
    w_cn: float = 25.0,
    w_strain: float = 0.30,
    w_sc: float = 0.25,
) -> torch.Tensor:
    """Strictly label-free, strictly SE(3)-invariant physical energy funnel per complex `[B]`.

    By design, accepts ZERO ground-truth coordinates or masks (`gt`/`gt_mask` strictly absent).
    Evaluated identically during training inner-loop and blind test-time `eval()` adaptation.
    Every per-sample computation is completely independent across batch elements (`B=2 vs B=1` exact parity).
    """
    with torch.amp.autocast(device_type=coords.device.type, enabled=False):
        c = coords.float()
        c0 = x0_ref.float().detach()
        B, N, _, _ = c.shape
        dev = c.device
        vm = valid_mask.bool()
        cb = build_virtual_cb(c)
        cb0 = build_virtual_cb(c0).detach()
        a5 = torch.cat([c, cb.unsqueeze(-2)], dim=-2)       # [B, N, 5, 3]
        a5_0 = torch.cat([c0, cb0.unsqueeze(-2)], dim=-2)

        # CrysA 5-atom steric threshold matrix [N, CA, C, O, CB]
        T5 = c.new_tensor([
            [3.06, 3.06, 3.06, 2.66, 2.80],
            [3.06, 3.61, 3.06, 3.06, 2.80],
            [3.06, 3.06, 3.06, 3.06, 2.80],
            [2.66, 3.06, 3.06, 3.06, 2.80],
            [2.80, 2.80, 2.80, 2.80, 3.15],
        ])
        # Soft-core < 3.2 A early steric braking threshold (preserving N-O H-bond clearance 2.70 A)
        T_sc32 = c.new_tensor([
            [3.20, 3.20, 3.20, 2.70, 3.15],
            [3.20, 3.65, 3.20, 3.20, 3.15],
            [3.20, 3.20, 3.20, 3.20, 3.15],
            [2.70, 3.20, 3.20, 3.20, 3.15],
            [3.15, 3.15, 3.15, 3.15, 3.25],
        ])
        has_cb = vm & (aatype != 5) & (aatype < 20)

        # 5. Optional lightweight OpenDDE outward-normal surface complementarity (100% label-free)
        if use_opendde_sc and w_sc > 0.0:
            sc = compute_opendde_shape_comp_fields(c, chain_type, vm, return_pair_map=False)
            sc_g = sc["sc_global"]  # [B]
        else:
            sc_g = c.new_zeros((B,))

        # 4a. Covalent peptide-bond C_i - N_{i+1} integrity relative to input reference
        if N > 1 and peptide_bond_mask is not None and peptide_bond_mask.any():
            pb_m = peptide_bond_mask.bool() & vm[:, :-1] & vm[:, 1:]
            d_cn = torch.sqrt((c[:, :-1, 2] - c[:, 1:, 0]).square().sum(dim=-1) + 1e-12)
            d_cn0 = torch.sqrt((c0[:, :-1, 2] - c0[:, 1:, 0]).square().sum(dim=-1) + 1e-12).detach()
            e_cn = (((d_cn - d_cn0).square()) * pb_m.float()).sum(dim=1) / pb_m.float().sum(dim=1).clamp_min(1.0)
        else:
            e_cn = c.new_zeros((B,))

        losses: List[torch.Tensor] = []
        for b in range(B):
            ab = (chain_type[b] == 0) & vm[b]
            ag = (chain_type[b] == 1) & vm[b]
            e_cl = c.new_zeros(())
            e_disp = c.new_zeros(())
            e_con = c.new_zeros(())
            if ab.any() and ag.any():
                # Interface selection strictly frozen to x0_ref (SE(3)-invariant & fixed across inner steps)
                d_ca0 = torch.cdist(c0[b, ab, 1], c0[b, ag, 1], compute_mode="donot_use_mm_for_euclid_dist")
                ab_n = (d_ca0 < 14.0).any(dim=1)
                ag_n = (d_ca0 < 14.0).any(dim=0)
                if ab_n.any() and ag_n.any():
                    pa = a5[b, ab][ab_n]       # [na, 5, 3]
                    pg = a5[b, ag][ag_n]       # [ng, 5, 3]
                    pa0 = a5_0[b, ab][ab_n]
                    pg0 = a5_0[b, ag][ag_n]
                    na, ng = pa.shape[0], pg.shape[0]
                    ma = torch.ones((na, 5), dtype=torch.bool, device=dev)
                    ma[:, 4] = has_cb[b, ab][ab_n]
                    mg = torch.ones((ng, 5), dtype=torch.bool, device=dev)
                    mg[:, 4] = has_cb[b, ag][ag_n]
                    pm = (ma[:, :, None, None] & mg[None, None, :, :]).float()

                    diff = pa[:, :, None, None, :] - pg[None, None, :, :, :]
                    d_cur = torch.sqrt(diff.square().sum(dim=-1) + 1e-12)
                    d_ref = torch.sqrt(
                        (pa0[:, :, None, None, :] - pg0[None, None, :, :, :]).square().sum(dim=-1) + 1e-12
                    ).detach()

                    # 1. Soft-core cross-chain steric clash repulsion (< 3.2 A + CrysA + strict non-worsening)
                    t_mat = T5.view(1, 5, 1, 5)
                    t_sc = T_sc32.view(1, 5, 1, 5)
                    t_eff = torch.minimum(t_mat, d_ref - 0.02)
                    v_abs = (F.relu(t_mat - 0.04 - d_cur).square() * pm).sum() / 10.0
                    v_exc = (F.relu(t_eff - d_cur).square() * pm).sum() / 10.0
                    v_sc32 = (F.relu(t_sc - d_cur).square() * pm).sum() / 10.0
                    e_cl = v_abs + 2.0 * v_exc + 0.25 * v_sc32

                    # 2. Smooth attractive cross-chain dispersion / packing well (3.5-6.0 A)
                    # Smoothly gated off below 3.55 A so attraction NEVER fights clash relief!
                    d_bb_cur = d_cur[:, :4, :, :4]
                    d_bb_ref = d_ref[:, :4, :, :4]
                    bb_gate = torch.sigmoid((d_bb_cur - 3.60) / 0.18)
                    bb_well = bb_gate * torch.exp(-((d_bb_cur - 4.40) / 0.85).square())
                    iface_scale = float(max(1, na + ng)) * 0.5
                    disp_bb = bb_well.sum() / iface_scale

                    ab_cb = has_cb[b, ab][ab_n]
                    ag_cb = has_cb[b, ag][ag_n]
                    if ab_cb.any() and ag_cb.any():
                        dcb_c = d_cur[ab_cb, 4][:, ag_cb, 4]
                        dcb_0 = d_ref[ab_cb, 4][:, ag_cb, 4]
                        cb_gate = torch.sigmoid((dcb_c - 3.65) / 0.20)
                        cb_well = cb_gate * torch.exp(-((dcb_c - 4.80) / 1.15).square())
                        cb_scale = float(max(1, int(ab_cb.sum().item()) + int(ag_cb.sum().item()))) * 0.5
                        disp_cb = cb_well.sum() / cb_scale

                        # 3. Contact-conservation hinge (preventing interface separation / drift)
                        bb30_cur = torch.sigmoid((3.00 - d_bb_cur) / 0.12).sum()
                        bb30_ref = torch.sigmoid((3.00 - d_bb_ref) / 0.12).sum().detach()
                        relieved_bb = F.relu(bb30_ref - bb30_cur)
                        ncb_c = torch.sigmoid((5.5 - dcb_c) / 0.35).sum()
                        ncb_0 = torch.sigmoid((5.5 - dcb_0) / 0.35).sum().detach()
                        e_con = F.relu((ncb_0 - ncb_c) - (0.12 + 0.25 * relieved_bb)).square()
                    else:
                        disp_cb = c.new_zeros(())

                    # Negative energy = favorable packing well
                    e_disp = -(disp_cb + 0.15 * disp_bb)

            # 4b. Intra-partner CA elastic strain conservation (k=8 nearest same-partner CA pairs)
            e_str = c.new_zeros(())
            if int(vm[b].sum().item()) > 8:
                ca_b = c[b, vm[b], 1]
                ca0_b = c0[b, vm[b], 1]
                ct_b = chain_type[b, vm[b]]
                dl_b = d_locus[b, vm[b]]
                d0_m = torch.cdist(ca0_b, ca0_b, compute_mode="donot_use_mm_for_euclid_dist")
                same_m = (ct_b.unsqueeze(1) == ct_b.unsqueeze(0)) & (
                    ~torch.eye(ca0_b.shape[0], dtype=torch.bool, device=dev)
                )
                k_loc = min(8, ca0_b.shape[0] - 1)
                nv, ni = torch.topk(-d0_m.masked_fill(~same_m, 1e6), k=k_loc, dim=-1)
                ok = (-nv) < 12.0
                ni = torch.where(ok, ni, 0)
                d_cur_k = torch.sqrt((ca_b.unsqueeze(1) - ca_b[ni]).square().sum(dim=-1) + 1e-12)
                d_ref_k = (-nv).clamp_max(12.0).detach()
                w_sh = (1.0 + 2.0 * (dl_b > 8.0).float()).unsqueeze(-1) * ok.float()
                e_str = (((d_cur_k - d_ref_k).square()) * w_sh).sum() / w_sh.sum().clamp_min(1.0)

            e_b = (
                float(w_clash) * e_cl
                + float(w_disp) * e_disp
                + float(w_contact) * e_con
                + float(w_cn) * e_cn[b]
                + float(w_strain) * e_str
                - float(w_sc) * sc_g[b]
            )
            losses.append(e_b)
        return torch.stack(losses)


class MetaOptEquiRefiner(AllostericEquiRefiner):
    """Upgraded `Phys-FOMAML` / Meta-SGD SE(3)-Equivariant Refiner with Label-Free Test-Time Physical Adaptation.

    Subclasses `AllostericEquiRefiner`, preserving the exact `forward(...)` signature and output keys,
    while replacing single-step `fast_mod` with exact multi-step (`tta_steps=2`) First-Order Meta-SGD
    over a 36D physical modulator bank minimizing the purely physical, label-free energy funnel
    `compute_label_free_phys_funnel_per_sample` + L2 trust-region anchor.
    """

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
        ag_max_trans: float = 1.0,
        ag_max_rot_deg: float = 4.0,
        vl_max_trans: float = 0.25,
        vl_max_rot_deg: float = 2.0,
        ag_net_gate_bias: Optional[float] = None,
        decouple_stage1: bool = True,
        use_eq_gate: bool = True,
        use_opendde_sc: bool = False,
        use_meta_linesearch: bool = False,
        use_policy_head: bool = False,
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
        tta_w_disp: float = 0.35,
        tta_w_contact: float = 0.60,
        tta_w_cn: float = 25.0,
        tta_w_strain: float = 0.30,
        tta_w_sc: float = 0.35,
    ) -> None:
        # Disable base class's single-step `fast_mod` so zero unused params exist; we manage `meta_fast_mod` directly.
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
        """Execute exact multi-step (`tta_steps`) First-Order Meta-SGD inner adaptation strictly without labels.

        Safe under `torch.no_grad()` in `eval()` mode: locally enables autograd ONLY for the tiny `[B, 36]`
        fast-modulator tensor, never writes `.grad` on model parameters, and mutates zero persistent state.
        """
        B = x_work.shape[0]
        meta = tr["meta"]
        phi0_b = self.meta_fast_mod.phi0.unsqueeze(0).expand(B, -1)       # [B, 36]
        alpha_b = self.meta_fast_mod.get_inner_lr().unsqueeze(0)          # [1, 36]

        if self.meta_tta_steps <= 0:
            return phi0_b, {"l_self_before": None, "l_self_steps": [], "phi_delta_norm": 0.0}

        g_accum = torch.zeros_like(phi0_b)
        l_steps: List[float] = []
        ls_ctrl_det = None if tr["ls_ctrl"] is None else {k: v.detach() for k, v in tr["ls_ctrl"].items()}

        # Local autograd context strictly for the 36D inner-loop leaf tensor `phi_leaf`.
        # Restores caller's `grad_enabled` state cleanly upon exit!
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
                # Per-sample L2 trust-region anchor around `phi0` (keeps clean decoys stable!)
                tr_pen = 0.5 * self.tta_trust_l2 * (phi_leaf - phi0_det).square().sum(dim=-1)
                e_inner = ls_per_b + tr_pen
                l_steps.append(float(ls_per_b.detach().mean().item()))

                # Differentiate ONLY w.r.t. `phi_leaf` -> zero parameter `.grad` pollution!
                g_phi = torch.autograd.grad(e_inner.sum(), phi_leaf, create_graph=False)[0]
                g_phi = torch.nan_to_num(g_phi, nan=0.0, posinf=0.0, neginf=0.0)
                # Strictly per-sample smooth RMS gradient preconditioning:
                #   - Vanishes smoothly on equilibrium natives (||g||_rms << tta_grad_eps)
                #   - Provides consistent O(1) descent scale across typical & clashing decoys
                #   - Exact SE(3)-invariant & B=2 vs B=1 parity-exact!
                g_rms = torch.sqrt(g_phi.square().mean(dim=-1, keepdim=True) + self.tta_grad_eps ** 2)
                g_step = (g_phi / g_rms).clamp(-self.tta_grad_clip_elem, self.tta_grad_clip_elem)

                g_det = g_step.detach()
                g_accum = g_accum + g_det
                if tstep < self.meta_tta_steps - 1:
                    phi_leaf = (phi_leaf.detach() - alpha_det * g_det).requires_grad_(True)

        # Outside `torch.enable_grad()`:
        # - During training: differentiable w.r.t. BOTH `phi0` and `alpha_fast` (exact K-step First-Order Meta-SGD!)
        # - During `eval()` under `torch.no_grad()`: cleanly non-requiring-grad with exact K-step adapted value!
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
        """Run K-recycle full-structure refinement with label-free Meta-SGD TTA on the final recycle."""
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
                rec=rec,
                x_cur=x_cur,
                ff_cur=ff_cur,
                h_prev_full=h_prev_full,
                x_prev=x_prev,
                ff_prev=ff_prev,
                aatype=aatype,
                chain_type=chain_type,
                cdr_mask=cdr_mask,
                valid_mask=valid_mask,
                peptide_bond_mask=peptide_bond_mask,
                chain_ids=chain_ids,
            )
            x_work = tr["x_cur"]
            meta = tr["meta"]
            h, e = tr["h"], tr["e"]

            mod_dict = None
            tta_info: Dict[str, Any] = {}
            if self.tta_all_recycles or (rec == self.num_recycles - 1):
                phi_adapted, tta_info = self._run_label_free_meta_tta(
                    h=h,
                    e=e,
                    x_work=x_work,
                    ff_cur=ff_cur,
                    tr=tr,
                    aatype=aatype,
                    chain_type=chain_type,
                    cdr_mask=cdr_mask,
                    valid_mask=valid_mask,
                    peptide_bond_mask=peptide_bond_mask,
                    chain_ids=chain_ids,
                )
                mod_dict = self.meta_fast_mod.unpack(phi_adapted)

            dec = self._decode_stage1_stage2(
                h=h,
                e=e,
                x_cur=x_work,
                ff_cur=ff_cur,
                ff_z0=tr["ff_z0"],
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
                ls_ctrl=tr["ls_ctrl"],
                mod_dict=mod_dict,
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
                            coords=x_next.detach(),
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
            ff_prev = ff_cur.detach()
            h_prev_full = x_cur.new_zeros((B, N, self.hidden_size))
            h_prev_full[b_idx, tr["idx_z0"]] = h
            x_cur = x_next

        return recycle_outputs[-1]["coords"], recycle_outputs
