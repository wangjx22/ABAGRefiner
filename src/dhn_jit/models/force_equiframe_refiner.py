"""ForceEquiRefiner: Physics-Force-Guided & Trust-Region-Gated SE(3)-Equivariant K=1 Refiner.

Combines:
  - Exact SE(3)-invariant local-frame ProteinMPNN & CrysA steric clash forces (f_cpx_loc, f_dlb_loc, f_clash_loc)
    plus equilibrium scalars & local backbone invariants.
  - Preconditioned Rigid-Antigen Force/Torque Head: analytically aggregates exact world forces/torques
    on the antigen with learned non-negative step gates + norm-capped equivariant neural residual.
  - Preconditioned Local-Residue-Frame Force Head: projects local forces & atom torques into each active
    interface residue frame with learned trust-region step gates + norm-capped neural residual, decoded via
    exact residue-frame reconstruction (`decode_residue_frame_update`).
  - Weight-shared iterative recycling (`K_recycles`), recomputing exact physics forces on updated coordinates.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from dhn_jit.geometry.residue_frame import decode_residue_frame_update
from dhn_jit.geometry.se3 import (
    _so3_exp_batch,
    backbone_frames,
    build_gt_interface_mask,
    build_virtual_cb,
)
from dhn_jit.models.equiframe_refiner import (
    EquiFrameBlock,
    FlexFrameEquiHead,
    RMSNorm,
    RigidAgEquiHead,
    _dihedral_cos_sin,
    _rbf,
    _safe_norm_vec,
)


def _norm_vec_tanh(v: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Smooth bounded-norm SO(3)-equivariant direction/magnitude encoding."""
    n = torch.sqrt(v.square().sum(dim=-1, keepdim=True) + 1e-12)
    return v * (torch.tanh(n / scale) / n)


class RigidPhysicsAgHead(nn.Module):
    """Physics-force-preconditioned SE(3)-equivariant rigid antigen displacement & torque head."""

    def __init__(
        self,
        dim: int,
        edge_dim: int,
        max_trans: float = 1.0,
        max_rot_deg: float = 4.0,
    ) -> None:
        super().__init__()
        self.max_trans = float(max_trans)
        self.max_rot = float(max_rot_deg * math.pi / 180.0)

        self.neural_head = RigidAgEquiHead(
            dim=dim,
            edge_dim=edge_dim,
            max_trans=max_trans * 0.8,
            max_rot_deg=max_rot_deg * 0.8,
        )
        self.norm_h = RMSNorm(dim)
        self.pivot_attn = nn.Linear(dim, 1)

        # Learned global gate from pooled pocket state -> (3 trans weights, 3 rot weights, 1 neural residual gate)
        # Initialized small so step-0 is near-identity (`|ΔiRMSD| < 0.01 A`)
        self.raw_step_bias = nn.Parameter(torch.tensor([-3.8, -4.0, -3.5, -5.0, -5.2, -4.8], dtype=torch.float32))
        self.gate_mlp = nn.Sequential(
            nn.Linear(dim + 4, dim // 2),
            nn.SiLU(),
            nn.Linear(dim // 2, 7),
        )
        nn.init.normal_(self.gate_mlp[-1].weight, std=0.001)
        nn.init.zeros_(self.gate_mlp[-1].bias)

    def forward(
        self,
        h: torch.Tensor,            # [B, M, D]
        e: torch.Tensor,            # [B, M, K, D_e]
        coords: torch.Tensor,       # [B, N, 4, 3]
        force_feat: torch.Tensor,   # [B, N, 46]
        chain_type: torch.Tensor,   # [B, N]
        valid_mask: torch.Tensor,   # [B, N]
        idx_pkt: torch.Tensor,      # [B, M]
        nbr_idx: torch.Tensor,      # [B, M, K]
        nbr_valid: torch.Tensor,    # [B, M, K]
        nbr_inter: torch.Tensor,    # [B, M, K]
        ct_pkt: torch.Tensor,       # [B, M]
        val_pkt: torch.Tensor,      # [B, M]
        R_pkt: torch.Tensor,        # [B, M, 3, 3]
        t_pkt: torch.Tensor,        # [B, M, 3]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict antigen SE(3) rigid update via physics force/torque preconditioning + bounded neural residual.

        Mechanism:
          1. Compute attention-pooled antigen epitope pivot p_ag.
          2. Rotate local-frame forces (`f_cpx_loc, f_dlb_loc, f_clash_loc`) into the world frame via R_full
             and aggregate net antigen force + RMS-lever-arm-normalized torque around p_ag.
          3. Modulate the 6 physical step sizes (3 trans + 3 rot) with near-identity softplus*sigmoid gates,
             combine with bounded neural residual, clamp to trust region (max_trans, max_rot), and apply exp(omega_x).
        """
        B = coords.shape[0]
        # 1. Equivariant neural rigid delta + torque around neural pivot
        _, dt_net, om_net = self.neural_head(
            h=h, e=e, coords=coords, chain_type=chain_type, valid_mask=valid_mask,
            nbr_idx=nbr_idx, nbr_valid=nbr_valid, nbr_inter=nbr_inter,
            ct_pkt=ct_pkt, val_pkt=val_pkt, R_pkt=R_pkt, t_pkt=t_pkt,
        )

        # 2. Analytical world-frame forces & epitope-pivoted torques on antigen residues
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            ff32 = force_feat.float()
            R_full, t_full = backbone_frames(coords.float())
            ag_full = (chain_type == 1) & valid_mask
            ag_pkt = (ct_pkt == 1) & val_pkt
            hn32 = self.norm_h(h).float()

            w_logits = self.pivot_attn(hn32).squeeze(-1).masked_fill(~ag_pkt, -1e9)
            has_ag = ag_pkt.any(dim=-1, keepdim=True)
            w_piv = torch.softmax(w_logits, dim=-1) * has_ag.float()
            p_ag = (w_piv.unsqueeze(-1) * t_pkt).sum(dim=1)  # [B, 3]

            # Reconstruct exact world forces on all residues [B, N, 4, 3]
            f_cpx_w = torch.einsum("bnac,bnxc->bnax", ff32[..., 6:18].reshape(B, -1, 4, 3), R_full)
            f_dlb_w = torch.einsum("bnac,bnxc->bnax", ff32[..., 18:30].reshape(B, -1, 4, 3), R_full)
            f_cl_w = torch.einsum("bnac,bnxc->bnax", ff32[..., 30:42].reshape(B, -1, 4, 3), R_full)

            b_idx = torch.arange(B, device=h.device).unsqueeze(1)
            f_cpx_p = f_cpx_w[b_idx, idx_pkt]
            f_dlb_p = f_dlb_w[b_idx, idx_pkt]
            f_cl_p = f_cl_w[b_idx, idx_pkt]

            # Aggregate net forces on Ag pocket & whole Ag
            ag_m = ag_full.float().unsqueeze(-1)
            net_f_cpx = (f_cpx_w.sum(dim=2) * ag_m).sum(dim=1)
            net_f_dlb = (f_dlb_w.sum(dim=2) * ag_m).sum(dim=1)
            net_f_cl = (f_cl_w.sum(dim=2) * ag_m).sum(dim=1)

            u_cpx = _norm_vec_tanh(net_f_cpx, scale=10.0)
            u_dlb = _norm_vec_tanh(net_f_dlb, scale=5.0)
            u_cl = _norm_vec_tanh(net_f_cl, scale=5.0)

            r_i = t_pkt - p_ag.unsqueeze(1)
            r_rms = torch.sqrt((w_piv * r_i.square().sum(dim=-1)).sum(dim=1, keepdim=True) + 1.0)
            ag_p_f = ag_pkt.float().unsqueeze(-1)

            def _torque(fp: torch.Tensor) -> torch.Tensor:
                f_res = fp.sum(dim=2) * ag_p_f
                return (torch.linalg.cross(r_i, f_res, dim=-1) / r_rms.unsqueeze(-1)).sum(dim=1)

            tau_cpx = _norm_vec_tanh(_torque(f_cpx_p), scale=10.0)
            tau_dlb = _norm_vec_tanh(_torque(f_dlb_p), scale=5.0)
            tau_cl = _norm_vec_tanh(_torque(f_cl_p), scale=5.0)

            # Global invariant summary + pooled pocket state -> non-negative step gates
            v_pkt_f = val_pkt.float().unsqueeze(-1)
            h_pool = (hn32 * v_pkt_f).sum(dim=1) / v_pkt_f.sum(dim=1).clamp_min(1.0)
            cl_tot = ff32[..., 42].sum(dim=1, keepdim=True) * 0.5
            g_in = torch.cat([
                h_pool,
                torch.log1p(net_f_cpx.norm(dim=-1, keepdim=True)),
                torch.log1p(net_f_dlb.norm(dim=-1, keepdim=True)),
                torch.log1p(net_f_cl.norm(dim=-1, keepdim=True)),
                torch.log1p(cl_tot.clamp_min(0.0)),
            ], dim=-1)
            g_raw = self.gate_mlp(g_in)
            alpha_phys = F.softplus(self.raw_step_bias.unsqueeze(0) + g_raw[:, :6]) * torch.sigmoid(g_raw[:, :6])
            gamma_net = torch.sigmoid(g_raw[:, 6:7] - 1.0)  # starts ~0.27 * small neural output (~0.001)

            dt_phys = alpha_phys[:, 0:1] * u_dlb + alpha_phys[:, 1:2] * u_cpx + alpha_phys[:, 2:3] * u_cl
            om_phys = (alpha_phys[:, 3:4] * tau_dlb + alpha_phys[:, 4:5] * tau_cpx + alpha_phys[:, 5:6] * tau_cl) * 0.1

            delta_t = _safe_norm_vec(dt_phys + gamma_net * dt_net, self.max_trans)
            omega = _safe_norm_vec(om_phys + gamma_net * om_net, self.max_rot)

            R_rig = _so3_exp_batch(omega)
            x_ag = coords.float() - p_ag[:, None, None, :]
            x_rot = torch.matmul(x_ag.reshape(B, -1, 3), R_rig.transpose(-2, -1)).reshape_as(coords)
            x_moved = x_rot + (p_ag + delta_t)[:, None, None, :]
            out_coords = torch.where(ag_full[:, :, None, None], x_moved, coords.float())
        return out_coords, delta_t, omega


class FlexPhysicsFrameHead(nn.Module):
    """Physics-force-preconditioned SE(3)-equivariant local residue-frame update head."""

    def __init__(self, dim: int, max_trans: float = 0.5, max_rot_deg: float = 8.0) -> None:
        super().__init__()
        self.max_trans = float(max_trans)
        self.max_rot = float(max_rot_deg * math.pi / 180.0)
        self.norm = RMSNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, 13),  # dt_net(3), dw_net(3), alpha_phys(6), trust_gate(1)
        )
        nn.init.normal_(self.mlp[-1].weight, std=0.001)
        nn.init.zeros_(self.mlp[-1].bias)
        self.raw_step_bias = nn.Parameter(torch.tensor([-4.2, -4.5, -4.0, -5.2, -5.5, -5.0], dtype=torch.float32))

    def forward(
        self,
        h: torch.Tensor,            # [B, M, D]
        force_feat: torch.Tensor,   # [B, N, 46]
        idx_pkt: torch.Tensor,      # [B, M]
        val_pkt: torch.Tensor,      # [B, M]
        coords: torch.Tensor,       # [B, N, 4, 3]
        ref_coords: torch.Tensor,   # [B, N, 4, 3]
        fine_mask: torch.Tensor,    # [B, N]
        valid_mask: torch.Tensor,   # [B, N]
        peptide_bond_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply physics-force-preconditioned local residue-frame updates on active fine residues."""
        B, N, _, _ = coords.shape
        dev = coords.device
        b_idx = torch.arange(B, device=dev).unsqueeze(1)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            c32 = coords.float()
            R_full, t_full = backbone_frames(c32)
            # Local atom offsets around CA inside each residue frame
            r_loc = torch.einsum("bnax,bnxc->bnac", c32 - t_full.unsqueeze(2), R_full)  # [B, N, 4, 3]
            ff_p = force_feat.float()[b_idx, idx_pkt]
            r_p = r_loc[b_idx, idx_pkt]

            def _local_force_torque(fl_12: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                fl4 = fl_12.reshape(B, -1, 4, 3)
                f_sum = _norm_vec_tanh(fl4.sum(dim=2), scale=5.0)
                tau = _norm_vec_tanh(torch.linalg.cross(r_p, fl4, dim=-1).sum(dim=2), scale=5.0)
                return f_sum, tau

            fc_t, fc_w = _local_force_torque(ff_p[..., 6:18])
            fd_t, fd_w = _local_force_torque(ff_p[..., 18:30])
            fl_t, fl_w = _local_force_torque(ff_p[..., 30:42])

            raw = self.mlp(self.norm(h).float())
            dt_net = raw[..., 0:3]
            dw_net = raw[..., 3:6]
            alpha = F.softplus(self.raw_step_bias.view(1, 1, 6) + raw[..., 6:12])
            trust = torch.sigmoid(raw[..., 12:13])

            dt_phys = alpha[..., 0:1] * fd_t + alpha[..., 1:2] * fc_t + alpha[..., 2:3] * fl_t
            dw_phys = (alpha[..., 3:4] * fd_w + alpha[..., 4:5] * fc_w + alpha[..., 5:6] * fl_w) * 0.1

            dt = _safe_norm_vec(trust * (dt_phys + dt_net), self.max_trans)
            dw = _safe_norm_vec(trust * (dw_phys + dw_net), self.max_rot)
            upd_pkt = torch.cat([dt, dw], dim=-1) * val_pkt.unsqueeze(-1).float()

            upd_full = c32.new_zeros((B, N, 6))
            upd_full[b_idx, idx_pkt] = upd_pkt
            out = decode_residue_frame_update(
                coords=c32,
                reference=ref_coords.float(),
                update=upd_full,
                active_mask=fine_mask,
                valid_mask=valid_mask,
                peptide_bond_mask=peptide_bond_mask,
            )
        return out, upd_full


class ForceEquiRefiner(nn.Module):
    """Physics-Force-Guided & Trust-Region-Gated SE(3)-Equivariant Refiner."""

    backbone_parameterization = "residue_frame"

    def __init__(
        self,
        hidden_size: int = 128,
        depth: int = 3,
        num_heads: int = 4,
        edge_dim: int = 48,
        mlp_ratio: float = 2.0,
        num_recycles: int = 2,
        k_intra: int = 20,
        k_inter: int = 24,
        pocket_cutoff: float = 16.0,
        pocket_max_nodes: int = 256,
        aa_dropout: float = 0.25,
        attn_drop: float = 0.10,
        drop: float = 0.15,
        drop_path: float = 0.05,
        rigid_max_trans: float = 1.0,
        rigid_max_rot_deg: float = 4.0,
        flex_max_trans: float = 0.5,
        flex_max_rot_deg: float = 8.0,
        rigid_only: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.depth = int(depth)
        self.edge_dim = int(edge_dim)
        self.num_recycles = int(num_recycles)
        self.k_intra = int(k_intra)
        self.k_inter = int(k_inter)
        self.pocket_cutoff = float(pocket_cutoff)
        self.pocket_max_nodes = int(pocket_max_nodes)
        self.aa_dropout = float(aa_dropout)
        self.rigid_only = bool(rigid_only)

        # Geometric/biophysical residue embeddings (heavy aa_dropout to prevent antigen sequence memorization)
        self.aa_embed = nn.Embedding(22, 32)
        self.chain_embed = nn.Embedding(2, 16)
        self.role_embed = nn.Embedding(3, 16)
        self.recyc_embed = nn.Embedding(max(1, num_recycles), 16)

        # Node input invariants (SE(3)-invariant per pocket residue):
        #   embeddings (32 aa + 16 chain + 16 role + 16 recycle = 80)
        #   + local backbone geometry (30D: phi/psi/omega, N-CA/CA-C bond devs, packing densities, 16-RBF min_inter_cb)
        #   + local-frame physics & force summary (30D: 6 scalars + log1p/asinh forces + cos + clash stats)
        #   = 140D total
        self.node_in = nn.Sequential(
            nn.Linear(140, hidden_size),
            RMSNorm(hidden_size),
            nn.SiLU(),
        )
        self.recyc_h_proj = nn.Sequential(
            RMSNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
        )
        nn.init.normal_(self.recyc_h_proj[1].weight, std=0.02)
        nn.init.zeros_(self.recyc_h_proj[1].bias)

        self.edge_in = nn.Sequential(
            nn.Linear(129, 96),
            nn.SiLU(),
            nn.Linear(96, edge_dim),
            RMSNorm(edge_dim),
        )

        self.blocks = nn.ModuleList([
            EquiFrameBlock(
                dim=hidden_size,
                num_heads=num_heads,
                edge_dim=edge_dim,
                mlp_ratio=mlp_ratio,
                attn_drop=attn_drop,
                drop=drop,
                drop_path=drop_path * (i / max(1, depth - 1)),
                layer_scale_init=0.2,
                use_sparse_ipa=False,
            )
            for i in range(depth)
        ])

        self.rigid_head = RigidPhysicsAgHead(
            dim=hidden_size,
            edge_dim=edge_dim,
            max_trans=rigid_max_trans,
            max_rot_deg=rigid_max_rot_deg,
        )
        self.flex_head = (
            None
            if self.rigid_only
            else FlexPhysicsFrameHead(dim=hidden_size, max_trans=flex_max_trans, max_rot_deg=flex_max_rot_deg)
        )
        self._last_recycle_outputs: List[Dict[str, Any]] = []

    @torch.no_grad()
    def _select_pocket_indices(
        self,
        coords: torch.Tensor,
        chain_type: torch.Tensor,
        fine_mask: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, _, _, _ = coords.shape
        dev = coords.device
        cb = build_virtual_cb(coords)
        d_cb = torch.cdist(cb, cb, compute_mode="donot_use_mm_for_euclid_dist")
        inter = chain_type.unsqueeze(2) != chain_type.unsqueeze(1)
        vp = valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1) & inter
        min_inter_cb = d_cb.masked_fill(~vp, 1e6).amin(dim=-1)

        pkt_lists: List[torch.Tensor] = []
        for b in range(B):
            vb = valid_mask[b]
            sel = vb & (fine_mask[b] | (min_inter_cb[b] < self.pocket_cutoff))
            for ct_val in (0, 1):
                cm = vb & (chain_type[b] == ct_val)
                cnt = int(cm.sum().item())
                if cnt > 0:
                    k = min(32, cnt)
                    sc = min_inter_cb[b].masked_fill(~cm, 1e7)
                    top = torch.topk(sc, k=k, largest=False).indices
                    sel[top] = True
            nz = torch.nonzero(sel, as_tuple=False).squeeze(-1)
            if nz.numel() > self.pocket_max_nodes:
                rank_sc = torch.where(fine_mask[b, nz], 0.0, 1000.0) + min_inter_cb[b, nz]
                keep = torch.topk(rank_sc, k=self.pocket_max_nodes, largest=False).indices
                nz = nz[keep].sort().values
            pkt_lists.append(nz)

        M = max(1, max(int(p.numel()) for p in pkt_lists))
        idx_pkt = torch.zeros((B, M), dtype=torch.long, device=dev)
        val_pkt = torch.zeros((B, M), dtype=torch.bool, device=dev)
        for b, nz in enumerate(pkt_lists):
            m = int(nz.numel())
            if m > 0:
                idx_pkt[b, :m] = nz
                val_pkt[b, :m] = True
        return idx_pkt, val_pkt

    @torch.no_grad()
    def _compute_node_geom_and_physics_inv(
        self,
        coords: torch.Tensor,
        force_feat: torch.Tensor,
        idx_pkt: torch.Tensor,
        val_pkt: torch.Tensor,
        chain_type: torch.Tensor,
        cdr_mask: torch.Tensor,
        fine_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        peptide_bond_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return strictly SE(3)-invariant `(geom30 [B, M, 30], phys30 [B, M, 30])` for pocket residues."""
        B, N, _, _ = coords.shape
        n_at, ca, c_at = coords[:, :, 0], coords[:, :, 1], coords[:, :, 2]

        cos_phi = coords.new_zeros((B, N)); sin_phi = coords.new_zeros((B, N))
        cos_psi = coords.new_zeros((B, N)); sin_psi = coords.new_zeros((B, N))
        cos_omg = coords.new_zeros((B, N)); sin_omg = coords.new_zeros((B, N))
        if N > 1:
            if peptide_bond_mask is None:
                pb = valid_mask[:, :-1] & valid_mask[:, 1:] & ((c_at[:, :-1] - n_at[:, 1:]).norm(dim=-1) <= 2.5)
            else:
                pb = peptide_bond_mask.bool() & valid_mask[:, :-1] & valid_mask[:, 1:]
            c1, s1 = _dihedral_cos_sin(c_at[:, :-1], n_at[:, 1:], ca[:, 1:], c_at[:, 1:])
            cos_phi[:, 1:] = torch.where(pb, c1, cos_phi[:, 1:])
            sin_phi[:, 1:] = torch.where(pb, s1, sin_phi[:, 1:])
            c2, s2 = _dihedral_cos_sin(n_at[:, :-1], ca[:, :-1], c_at[:, :-1], n_at[:, 1:])
            cos_psi[:, :-1] = torch.where(pb, c2, cos_psi[:, :-1])
            sin_psi[:, :-1] = torch.where(pb, s2, sin_psi[:, :-1])
            c3, s3 = _dihedral_cos_sin(ca[:, :-1], c_at[:, :-1], n_at[:, 1:], ca[:, 1:])
            cos_omg[:, :-1] = torch.where(pb, c3, cos_omg[:, :-1])
            sin_omg[:, :-1] = torch.where(pb, s3, sin_omg[:, :-1])

        b_idx = torch.arange(B, device=coords.device).unsqueeze(1)
        bb_pkt = coords[b_idx, idx_pkt]
        cb_pkt = build_virtual_cb(bb_pkt)
        n_pkt, ca_pkt, c_pkt = bb_pkt[:, :, 0], bb_pkt[:, :, 1], bb_pkt[:, :, 2]
        u_cb = cb_pkt - ca_pkt; u_cb = u_cb / torch.sqrt(u_cb.square().sum(dim=-1, keepdim=True) + 1e-12)
        u_n = n_pkt - ca_pkt; u_n = u_n / torch.sqrt(u_n.square().sum(dim=-1, keepdim=True) + 1e-12)
        d_nca = torch.sqrt((n_pkt - ca_pkt).square().sum(dim=-1) + 1e-12) - 1.458
        d_cac = torch.sqrt((c_pkt - ca_pkt).square().sum(dim=-1) + 1e-12) - 1.525
        dot_cbn = (u_cb * u_n).sum(dim=-1)

        d_cb_p = torch.cdist(cb_pkt, cb_pkt, compute_mode="donot_use_mm_for_euclid_dist")
        d_ca_p = torch.cdist(ca_pkt, ca_pkt, compute_mode="donot_use_mm_for_euclid_dist")
        ct_pkt = chain_type[b_idx, idx_pkt]
        inter_p = ct_pkt.unsqueeze(2) != ct_pkt.unsqueeze(1)
        same_p = ct_pkt.unsqueeze(2) == ct_pkt.unsqueeze(1)
        vp_p = val_pkt.unsqueeze(2) & val_pkt.unsqueeze(1)
        min_inter_cb = d_cb_p.masked_fill(~(vp_p & inter_p), 1e6).amin(dim=-1)

        intra_cnt = (torch.sigmoid(10.0 - d_ca_p) * (vp_p & same_p).float()).sum(dim=-1) / 20.0
        inter_8 = (torch.sigmoid(8.0 - d_cb_p) * (vp_p & inter_p).float()).sum(dim=-1) / 10.0
        inter_12 = (torch.sigmoid(12.0 - d_cb_p) * (vp_p & inter_p).float()).sum(dim=-1) / 20.0

        geom30 = torch.cat([
            torch.stack([
                cos_phi[b_idx, idx_pkt], sin_phi[b_idx, idx_pkt],
                cos_psi[b_idx, idx_pkt], sin_psi[b_idx, idx_pkt],
                cos_omg[b_idx, idx_pkt], sin_omg[b_idx, idx_pkt],
                d_nca, d_cac, dot_cbn, intra_cnt, inter_8, inter_12,
                fine_mask[b_idx, idx_pkt].float(), cdr_mask[b_idx, idx_pkt].float(),
            ], dim=-1),
            _rbf(min_inter_cb.clamp_max(20.0), 2.0, 18.0, 16),
        ], dim=-1)

        ff_p = force_feat.float()[b_idx, idx_pkt]
        scalars = ff_p[..., 0:6]
        fc4 = ff_p[..., 6:18].reshape(B, -1, 4, 3)
        fd4 = ff_p[..., 18:30].reshape(B, -1, 4, 3)
        fl4 = ff_p[..., 30:42].reshape(B, -1, 4, 3)
        cl_stats = ff_p[..., 42:46]

        fc_n4 = torch.sqrt(fc4.square().sum(dim=-1) + 1e-12)
        fd_n4 = torch.sqrt(fd4.square().sum(dim=-1) + 1e-12)
        fl_ca = fl4[:, :, 1, :]
        fl_n1 = torch.sqrt(fl_ca.square().sum(dim=-1, keepdim=True) + 1e-12)
        cos_cd = (fc4[:, :, 1] * fd4[:, :, 1]).sum(dim=-1, keepdim=True) / (fc_n4[:, :, 1:2].clamp_min(1e-4) * fd_n4[:, :, 1:2].clamp_min(1e-4))
        cos_cl = (fc4[:, :, 1] * fl_ca).sum(dim=-1, keepdim=True) / (fc_n4[:, :, 1:2].clamp_min(1e-4) * fl_n1.clamp_min(1e-4))

        phys34 = torch.cat([
            scalars,
            torch.log1p(fc_n4), torch.asinh(fc4[:, :, 1]),
            torch.log1p(fd_n4), torch.asinh(fd4[:, :, 1]),
            torch.log1p(fl_n1), torch.asinh(fl_ca),
            cos_cd, cos_cl,
            torch.log1p(cl_stats.clamp_min(0.0)),
        ], dim=-1) * val_pkt.unsqueeze(-1).float()

        return geom30, phys34

    @torch.no_grad()
    def _build_sparse_knn_and_edges(
        self,
        coords_pkt: torch.Tensor,
        ct_pkt: torch.Tensor,
        val_pkt: torch.Tensor,
        idx_pkt: torch.Tensor,
        peptide_bond_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build split sparse k-NN graph (k_intra + k_inter) and 129D SE(3)-invariant 5-atom edge features."""
        B, M, _, _ = coords_pkt.shape
        dev = coords_pkt.device
        R_pkt, t_pkt = backbone_frames(coords_pkt)
        cb_pkt = build_virtual_cb(coords_pkt)
        atoms5 = torch.cat([coords_pkt, cb_pkt.unsqueeze(-2)], dim=-2)

        d_ca = torch.cdist(t_pkt, t_pkt, compute_mode="donot_use_mm_for_euclid_dist")
        eye = torch.eye(M, dtype=torch.bool, device=dev).unsqueeze(0)
        vp = val_pkt.unsqueeze(2) & val_pkt.unsqueeze(1)
        same = vp & (ct_pkt.unsqueeze(2) == ct_pkt.unsqueeze(1)) & (~eye)
        diff = vp & (ct_pkt.unsqueeze(2) != ct_pkt.unsqueeze(1))

        ki = min(self.k_intra, M)
        kx = min(self.k_inter, M)
        v_i, idx_i = torch.topk(-d_ca.masked_fill(~same, 1e6), k=ki, dim=-1)
        ok_i = (-v_i) < 1e5
        v_x, idx_x = torch.topk(-d_ca.masked_fill(~diff, 1e6), k=kx, dim=-1)
        ok_x = (-v_x) < 1e5

        nbr_idx = torch.cat([idx_i, idx_x], dim=-1)
        nbr_valid = torch.cat([ok_i, ok_x], dim=-1)
        nbr_inter = torch.cat([torch.zeros_like(ok_i), ok_x], dim=-1)
        nbr_idx = torch.where(nbr_valid, nbr_idx, 0)

        b_idx = torch.arange(B, device=dev)[:, None, None]
        aj = atoms5[b_idx, nbr_idx]
        ai = atoms5.unsqueeze(2)
        Rj = R_pkt[b_idx, nbr_idx]
        tj = t_pkt[b_idx, nbr_idx]

        def _pd(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
            return torch.sqrt((p - q).square().sum(dim=-1) + 1e-12)

        d_pair = torch.stack([
            _pd(ai[..., 1, :], aj[..., 1, :]),
            _pd(ai[..., 4, :], aj[..., 4, :]),
            _pd(ai[..., 0, :], aj[..., 3, :]),
            _pd(ai[..., 3, :], aj[..., 0, :]),
            _pd(ai[..., 1, :], aj[..., 4, :]),
            _pd(ai[..., 4, :], aj[..., 1, :]),
        ], dim=-1)
        rbf6 = _rbf(d_pair.clamp_max(20.0), 2.0, 18.0, 16).reshape(B, M, ki + kx, 96)

        delta_t = tj - t_pkt.unsqueeze(2)
        u_ij = delta_t / torch.sqrt(delta_t.square().sum(dim=-1, keepdim=True) + 1e-8)
        dir_i = torch.einsum("bmkx,bmxc->bmkc", u_ij, R_pkt)
        dir_j = torch.einsum("bmkx,bmkxc->bmkc", -u_ij, Rj)
        R_rel = torch.matmul(R_pkt.unsqueeze(2).transpose(-2, -1), Rj).reshape(B, M, ki + kx, 9)

        sep = (idx_pkt[b_idx, nbr_idx] - idx_pkt.unsqueeze(2)).float()
        is_inter_f = nbr_inter.float().unsqueeze(-1)
        is_pep_step = ((~nbr_inter) & nbr_valid & (sep.abs() == 1.0))
        if peptide_bond_mask is not None and peptide_bond_mask.shape[1] > 0:
            min_orig = torch.minimum(idx_pkt.unsqueeze(2), idx_pkt[b_idx, nbr_idx]).clamp_max(peptide_bond_mask.shape[1] - 1)
            is_pep_step = is_pep_step & peptide_bond_mask[b_idx, min_orig].bool()
        is_pep_f = is_pep_step.float().unsqueeze(-1)

        sep_clip = (sep.clamp(-32.0, 32.0) / 32.0).unsqueeze(-1) * (~nbr_inter).float().unsqueeze(-1)
        sep_mag = torch.log1p(sep.abs()).clamp_max(4.5)
        sep_rbf = _rbf(sep_mag, 0.0, 4.5, 15) * (~nbr_inter).float().unsqueeze(-1)

        edge_raw = torch.cat([rbf6, dir_i, dir_j, R_rel, is_inter_f, is_pep_f, sep_clip, sep_rbf], dim=-1)
        edge_raw = edge_raw * nbr_valid.unsqueeze(-1).float()
        return edge_raw, nbr_idx, nbr_valid, nbr_inter, R_pkt, t_pkt

    def forward(
        self,
        x0: torch.Tensor,                 # [B, N, 4, 3]
        aatype: torch.Tensor,             # [B, N]
        chain_type: torch.Tensor,         # [B, N]
        cdr_mask: torch.Tensor,           # [B, N]
        fine_mask: torch.Tensor,          # [B, N]
        valid_mask: torch.Tensor,         # [B, N]
        peptide_bond_mask: Optional[torch.Tensor],
        force_fn: Callable[[torch.Tensor], torch.Tensor],  # coords [B,N,4,3] -> force_feat [B,N,46]
        init_force_feat: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
        """Run K-recycle physics-force-guided SE(3)-equivariant refinement."""
        B, N, _, _ = x0.shape
        dev = x0.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            x_cur = x0.float()
            vf = valid_mask.float().unsqueeze(-1)
            center = (x_cur[:, :, 1, :] * vf).sum(dim=1, keepdim=True) / vf.sum(dim=1, keepdim=True).clamp_min(1.0)
            x_cur = x_cur - center.unsqueeze(2)
            x_cur = torch.where(valid_mask[:, :, None, None], x_cur, x_cur.new_zeros(()))

        idx_pkt, val_pkt = self._select_pocket_indices(x_cur, chain_type, fine_mask, valid_mask)
        b_idx = torch.arange(B, device=dev).unsqueeze(1)
        aa_pkt = aatype[b_idx, idx_pkt].long().clamp(0, 21)
        if self.training and self.aa_dropout > 0.0:
            drop_aa = torch.rand_like(aa_pkt.float()) < self.aa_dropout
            aa_pkt = torch.where(drop_aa, torch.full_like(aa_pkt, 20), aa_pkt)
        ct_pkt = chain_type[b_idx, idx_pkt].long().clamp(0, 1)
        cdr_pkt = cdr_mask[b_idx, idx_pkt]
        fine_pkt = fine_mask[b_idx, idx_pkt]
        role_pkt = torch.where(
            cdr_pkt,
            torch.full_like(ct_pkt, 1),
            torch.where(fine_pkt & (ct_pkt == 1), torch.full_like(ct_pkt, 2), torch.zeros_like(ct_pkt)),
        )
        e_aa = self.aa_embed(aa_pkt)
        e_ct = self.chain_embed(ct_pkt)
        e_rl = self.role_embed(role_pkt)

        h_prev: Optional[torch.Tensor] = None
        recycle_outputs: List[Dict[str, Any]] = []

        for rec in range(self.num_recycles):
            if rec > 0:
                x_cur = x_cur.detach()
                h_prev = h_prev.detach() if h_prev is not None else None
            ff_cur = init_force_feat if (rec == 0 and init_force_feat is not None) else force_fn(x_cur.detach())

            geom30, phys34 = self._compute_node_geom_and_physics_inv(
                x_cur, ff_cur, idx_pkt, val_pkt, chain_type, cdr_mask, fine_mask, valid_mask, peptide_bond_mask
            )
            coords_pkt = x_cur[b_idx, idx_pkt]
            edge_raw, nbr_idx, nbr_valid, nbr_inter, R_pkt, t_pkt = self._build_sparse_knn_and_edges(
                coords_pkt, ct_pkt, val_pkt, idx_pkt, peptide_bond_mask
            )

            e_rc = self.recyc_embed(torch.full_like(ct_pkt, rec))
            node_in = torch.cat([e_aa, e_ct, e_rl, e_rc, geom30, phys34], dim=-1)
            h = self.node_in(node_in)
            if h_prev is not None:
                h = h + self.recyc_h_proj(h_prev)
            h = h * val_pkt.unsqueeze(-1).float()
            e = self.edge_in(edge_raw)

            for blk in self.blocks:
                h, e = blk(h=h, e=e, nbr_idx=nbr_idx, nbr_valid=nbr_valid, val_pkt=val_pkt, R_pkt=R_pkt, t_pkt=t_pkt)
                h = h * val_pkt.unsqueeze(-1).float()

            x_rig, dt_rig, om_rig = self.rigid_head(
                h=h, e=e, coords=x_cur, force_feat=ff_cur,
                chain_type=chain_type, valid_mask=valid_mask,
                idx_pkt=idx_pkt, nbr_idx=nbr_idx, nbr_valid=nbr_valid, nbr_inter=nbr_inter,
                ct_pkt=ct_pkt, val_pkt=val_pkt, R_pkt=R_pkt, t_pkt=t_pkt,
            )

            if self.flex_head is None:
                x_next = x_rig
                df_full = None
            else:
                x_next, df_full = self.flex_head(
                    h=h, force_feat=ff_cur, idx_pkt=idx_pkt, val_pkt=val_pkt,
                    coords=x_rig, ref_coords=x_rig, fine_mask=fine_mask, valid_mask=valid_mask,
                    peptide_bond_mask=peptide_bond_mask,
                )

            with torch.amp.autocast(device_type=dev.type, enabled=False):
                x_next_world = x_next.float() + center.unsqueeze(2)
                x_rig_world = x_rig.float() + center.unsqueeze(2)
            recycle_outputs.append({
                "coords": x_next_world,
                "x_rigid": x_rig_world,
                "delta_t": dt_rig,
                "omega": om_rig,
                "df": df_full,
            })
            x_cur = x_next
            h_prev = h

        self._last_recycle_outputs = recycle_outputs
        return recycle_outputs[-1]["coords"], recycle_outputs
