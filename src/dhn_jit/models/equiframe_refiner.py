"""SE(3)-equivariant Pocket-Scoped Iterative Residue-Frame Refiner (`EquiFrame-Recyc`).

Designed cleanly from first principles:
  - Zero non-equivariant global xyz inputs, zero dead adaLN-Zero/t=0/context tokens, zero whole-Ag pooling.
  - Pocket-scoped sparse split k-NN graph (`K_intra=20, K_inter=24`) with 5-atom `(N, CA, C, O, CB)`
    frame-invariant edge representations (`129 -> D_e=48`).
  - Geometry injected into BOTH attention logits AND values (+ optional SparseIPA 3D point attention).
  - Strictly SE(3)-equivariant epitope-pivoted pairwise spring + torque rigid antigen head.
  - Strictly SE(3)-equivariant local residue-frame flexible CDR/epitope update (`decode_residue_frame_update`).
  - Weight-shared iterative coordinate recycling (`K=3`, stop-grad across recycles).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from dhn_jit.geometry.residue_frame import decode_residue_frame_update
from dhn_jit.geometry.se3 import (
    _so3_exp_batch,
    backbone_frames,
    build_virtual_cb,
)


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply fp32-stabilized root-mean-square layer normalization."""
        orig = x.dtype
        xf = x.float()
        norm = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(orig)


def _drop_path(x: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    if (not training) or p <= 0.0:
        return x
    keep = 1.0 - p
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    mask = torch.rand(shape, dtype=x.dtype, device=x.device).lt_(keep)
    return x * mask.to(x.dtype) / keep


def _rbf(d: torch.Tensor, d_min: float = 2.0, d_max: float = 18.0, bins: int = 16) -> torch.Tensor:
    centers = torch.linspace(d_min, d_max, bins, device=d.device, dtype=d.dtype)
    sigma = (d_max - d_min) / max(1, bins - 1)
    return torch.exp(-0.5 * ((d.unsqueeze(-1) - centers) / sigma).square())


def _safe_norm_vec(v: torch.Tensor, max_norm: float) -> torch.Tensor:
    """Smoothly norm-cap a 3D vector while preserving exact SO(3) equivariance."""
    n = torch.sqrt(v.square().sum(dim=-1, keepdim=True) + 1e-12)
    scale = max_norm * torch.tanh(n / max_norm) / n
    return v * scale


def _dihedral_cos_sin(p0: torch.Tensor, p1: torch.Tensor, p2: torch.Tensor, p3: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Smooth, singularity-free `(cos, sin)` of dihedral angle defined by 4 points `[..., 3]`."""
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1_n = b1 / torch.sqrt(b1.square().sum(dim=-1, keepdim=True) + 1e-12)
    v = b0 - (b0 * b1_n).sum(dim=-1, keepdim=True) * b1_n
    w = b2 - (b2 * b1_n).sum(dim=-1, keepdim=True) * b1_n
    x = (v * w).sum(dim=-1)
    y = (torch.linalg.cross(b1_n, v, dim=-1) * w).sum(dim=-1)
    r = torch.sqrt(x.square() + y.square() + 1e-8)
    return x / r, y / r


class EquiFrameBlock(nn.Module):
    """Edge-conditioned sparse transformer block with optional SparseIPA 3D point attention."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        edge_dim: int,
        mlp_ratio: float = 2.0,
        attn_drop: float = 0.10,
        drop: float = 0.15,
        drop_path: float = 0.10,
        layer_scale_init: float = 0.2,
        use_sparse_ipa: bool = False,
        ipa_num_points: int = 4,
        ipa_rel_agg: bool = False,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.edge_dim = edge_dim
        self.drop_path = drop_path
        self.use_sparse_ipa = use_sparse_ipa
        self.ipa_num_points = ipa_num_points
        self.ipa_rel_agg = bool(ipa_rel_agg)

        self.norm1 = RMSNorm(dim)
        self.norm_e = RMSNorm(edge_dim)

        self.qkv = nn.Linear(dim, 3 * dim)
        self.e_logit = nn.Linear(edge_dim, num_heads)
        self.e_val = nn.Linear(edge_dim, dim)

        if use_sparse_ipa:
            n_pts = num_heads * ipa_num_points * 3
            self.ipa_q = nn.Linear(dim, n_pts)
            self.ipa_k = nn.Linear(dim, n_pts)
            self.ipa_v = nn.Linear(dim, n_pts)
            self.ipa_head_w = nn.Parameter(torch.zeros(num_heads))
            in_out = dim + num_heads * ipa_num_points * 4
        else:
            in_out = dim

        self.proj = nn.Linear(in_out, dim)
        nn.init.normal_(self.proj.weight, std=0.05 / math.sqrt(dim))
        nn.init.zeros_(self.proj.bias)

        self.attn_drop = nn.Dropout(attn_drop)
        self.out_drop = nn.Dropout(drop)
        self.gamma1 = nn.Parameter(torch.full((dim,), layer_scale_init))

        # Factored edge residual update
        self.e_l = nn.Linear(dim, edge_dim, bias=False)
        self.e_r = nn.Linear(dim, edge_dim, bias=False)
        self.e_e = nn.Linear(edge_dim, edge_dim)
        self.e_out = nn.Linear(edge_dim, edge_dim)
        nn.init.normal_(self.e_out.weight, std=0.05 / math.sqrt(edge_dim))
        nn.init.zeros_(self.e_out.bias)
        self.e_drop = nn.Dropout(drop)
        self.gamma_e = nn.Parameter(torch.full((edge_dim,), layer_scale_init))

        # SwiGLU FFN
        self.norm2 = RMSNorm(dim)
        ffn_h = int(dim * mlp_ratio)
        self.w_gate_val = nn.Linear(dim, 2 * ffn_h)
        self.w_ffn_out = nn.Linear(ffn_h, dim)
        nn.init.normal_(self.w_ffn_out.weight, std=0.05 / math.sqrt(dim))
        nn.init.zeros_(self.w_ffn_out.bias)
        self.ffn_drop = nn.Dropout(drop)
        self.gamma2 = nn.Parameter(torch.full((dim,), layer_scale_init))

    def forward(
        self,
        h: torch.Tensor,          # [B, M, D]
        e: torch.Tensor,          # [B, M, K, D_e]
        nbr_idx: torch.Tensor,    # [B, M, K]
        nbr_valid: torch.Tensor,  # [B, M, K]
        val_pkt: torch.Tensor,    # [B, M]
        R_pkt: torch.Tensor,      # [B, M, 3, 3]
        t_pkt: torch.Tensor,      # [B, M, 3]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run one SE(3)-invariant edge-biased attention (+ optional SparseIPA) and SwiGLU FFN block."""
        B, M, K = nbr_idx.shape
        H, Dh = self.num_heads, self.head_dim

        hn = self.norm1(h)
        en = self.norm_e(e)

        q, k, v = self.qkv(hn).chunk(3, dim=-1)
        q = q.view(B, M, H, Dh)
        k_flat = k.view(B, M, H * Dh)
        v_flat = v.view(B, M, H * Dh)

        b_idx = torch.arange(B, device=h.device)[:, None, None]
        k_n = k_flat[b_idx, nbr_idx].view(B, M, K, H, Dh)
        v_n = v_flat[b_idx, nbr_idx].view(B, M, K, H, Dh)

        logits = torch.einsum("bmhd,bmkhd->bmkh", q, k_n) / math.sqrt(Dh)
        logits = logits + self.e_logit(en)  # [B, M, K, H]

        if self.use_sparse_ipa:
            P = self.ipa_num_points
            with torch.amp.autocast(device_type=h.device.type, enabled=False):
                hn32 = hn.float()
                qp_loc = self.ipa_q(hn32).view(B, M, H, P, 3)
                kp_loc = self.ipa_k(hn32).view(B, M, H, P, 3)
                vp_loc = self.ipa_v(hn32).view(B, M, H, P, 3)

                # Local -> world points: p_w = p_loc @ R_i^T + t_i
                qp_w = torch.einsum("bmhpc,bmxc->bmhpx", qp_loc, R_pkt) + t_pkt[:, :, None, None, :]
                kp_w = torch.einsum("bmhpc,bmxc->bmhpx", kp_loc, R_pkt) + t_pkt[:, :, None, None, :]
                vp_w = torch.einsum("bmhpc,bmxc->bmhpx", vp_loc, R_pkt) + t_pkt[:, :, None, None, :]

                kp_n = kp_w[b_idx, nbr_idx]  # [B, M, K, H, P, 3]
                vp_n = vp_w[b_idx, nbr_idx]  # [B, M, K, H, P, 3]

                dist2 = (qp_w[:, :, None, :, :, :] - kp_n).square().sum(dim=-1)  # [B, M, K, H, P]
                w_ipa = F.softplus(self.ipa_head_w).view(1, 1, 1, H) * math.sqrt(2.0 / (9.0 * P))
                ipa_bias = -0.5 * w_ipa * dist2.sum(dim=-1)  # [B, M, K, H]
                logits = logits + ipa_bias.to(logits.dtype)

        has_any = nbr_valid.any(dim=-1, keepdim=True)  # [B, M, 1]
        logits = logits.masked_fill(~nbr_valid.unsqueeze(-1), -1e9)
        attn = torch.softmax(logits, dim=2) * has_any.unsqueeze(-1).to(logits.dtype)
        attn = self.attn_drop(attn)

        e_v = self.e_val(en).view(B, M, K, H, Dh)
        out_s = torch.einsum("bmkh,bmkhd->bmhd", attn, v_n + e_v).reshape(B, M, self.dim)

        if self.use_sparse_ipa:
            P = self.ipa_num_points
            with torch.amp.autocast(device_type=h.device.type, enabled=False):
                if self.ipa_rel_agg:
                    dvp_w = vp_n - t_pkt[:, :, None, None, None, :]
                    out_p_w_rel = torch.einsum("bmkh,bmkhpx->bmhpx", attn.float(), dvp_w)
                    out_p_loc = torch.einsum("bmhpx,bmxc->bmhpc", out_p_w_rel, R_pkt)
                else:
                    out_p_w = torch.einsum("bmkh,bmkhpx->bmhpx", attn.float(), vp_n)
                    # World -> i's local frame: (out_p_w - t_i) @ R_i
                    out_p_loc = torch.einsum("bmhpx,bmxc->bmhpc", out_p_w - t_pkt[:, :, None, None, :], R_pkt)
                out_p_norm = torch.sqrt(out_p_loc.square().sum(dim=-1, keepdim=True) + 1e-8)
                ipa_feat = torch.cat([out_p_loc.reshape(B, M, -1), out_p_norm.reshape(B, M, -1)], dim=-1)
            out_s = torch.cat([out_s, ipa_feat.to(out_s.dtype)], dim=-1)

        msg = self.out_drop(self.proj(out_s))
        h = h + _drop_path(self.gamma1 * msg, self.drop_path, self.training)

        # Edge residual update
        er = self.e_r(hn)[b_idx, nbr_idx]
        e_upd = self.e_out(F.silu(self.e_l(hn).unsqueeze(2) + er + self.e_e(en)))
        e = e + _drop_path(self.gamma_e * self.e_drop(e_upd), self.drop_path, self.training)
        e = e * nbr_valid.unsqueeze(-1).to(e.dtype)

        # SwiGLU FFN
        gate, val = self.w_gate_val(self.norm2(h)).chunk(2, dim=-1)
        ffn_out = self.ffn_drop(self.w_ffn_out(F.silu(gate) * val))
        h = h + _drop_path(self.gamma2 * ffn_out, self.drop_path, self.training)
        h = h * val_pkt.unsqueeze(-1).to(h.dtype)
        return h, e


class RigidAgEquiHead(nn.Module):
    """Exact SE(3)-equivariant epitope-pivoted pairwise spring + torque rigid Ag update."""

    def __init__(
        self,
        dim: int,
        edge_dim: int,
        max_trans: float = 12.0,
        max_rot_deg: float = 25.0,
    ) -> None:
        super().__init__()
        self.max_trans = float(max_trans)
        self.max_rot = float(max_rot_deg * math.pi / 180.0)

        self.norm_h = RMSNorm(dim)
        self.norm_e = RMSNorm(edge_dim)
        self.pivot_attn = nn.Linear(dim, 1)

        self.f_hi = nn.Linear(dim, edge_dim, bias=False)
        self.f_hj = nn.Linear(dim, edge_dim, bias=False)
        self.f_e = nn.Linear(edge_dim, edge_dim)
        self.f_out = nn.Linear(edge_dim, 5)  # alpha_logit, s_rad, f_loc(3)
        nn.init.normal_(self.f_out.weight, std=0.002)
        nn.init.zeros_(self.f_out.bias)

        self.m_out = nn.Linear(dim, 3)  # spin torque in local frame
        nn.init.normal_(self.m_out.weight, std=0.002)
        nn.init.zeros_(self.m_out.bias)

    def forward(
        self,
        h: torch.Tensor,          # [B, M, D]
        e: torch.Tensor,          # [B, M, K, D_e]
        coords: torch.Tensor,     # [B, N, 4, 3] (full complex fp32)
        chain_type: torch.Tensor, # [B, N]
        valid_mask: torch.Tensor, # [B, N]
        nbr_idx: torch.Tensor,    # [B, M, K]
        nbr_valid: torch.Tensor,  # [B, M, K]
        nbr_inter: torch.Tensor,  # [B, M, K]
        ct_pkt: torch.Tensor,     # [B, M]
        val_pkt: torch.Tensor,    # [B, M]
        R_pkt: torch.Tensor,      # [B, M, 3, 3]
        t_pkt: torch.Tensor,      # [B, M, 3]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict an SE(3)-equivariant rigid antigen update (coords, delta_t, omega) around a learned pivot."""
        B, M, K = nbr_idx.shape
        ag_pkt = (ct_pkt == 1) & val_pkt
        hn = self.norm_h(h)
        en = self.norm_e(e)

        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            hn32 = hn.float()
            en32 = en.float()
            w_logits = self.pivot_attn(hn32).squeeze(-1).masked_fill(~ag_pkt, -1e9)
            has_ag_pkt = ag_pkt.any(dim=-1, keepdim=True)
            w_piv = torch.softmax(w_logits, dim=-1) * has_ag_pkt.float()
            p_ag = (w_piv.unsqueeze(-1) * t_pkt).sum(dim=1)  # [B, 3]

            b_idx = torch.arange(B, device=h.device)[:, None, None]
            t_j = t_pkt[b_idx, nbr_idx]  # [B, M, K, 3]
            diff = t_j - t_pkt.unsqueeze(2)
            u_ij = diff / torch.sqrt(diff.square().sum(dim=-1, keepdim=True) + 1.0)

            f_hid = F.silu(self.f_hi(hn32).unsqueeze(2) + self.f_hj(hn32)[b_idx, nbr_idx] + self.f_e(en32))
            f_raw = self.f_out(f_hid)
            alpha_logit, s_rad, f_loc = f_raw[..., 0], f_raw[..., 1:2], f_raw[..., 2:5]

            edge_ok = ag_pkt.unsqueeze(2) & nbr_valid & nbr_inter
            has_edge = edge_ok.any(dim=-1, keepdim=True)
            alpha = torch.softmax(alpha_logit.masked_fill(~edge_ok, -1e9), dim=-1) * has_edge.float()

            f_world_edge = s_rad * u_ij + torch.einsum("bmkc,bmxc->bmkx", f_loc, R_pkt)
            f_i = (alpha.unsqueeze(-1) * f_world_edge).sum(dim=2)  # [B, M, 3]

            m_loc = self.m_out(hn32)
            m_world = torch.einsum("bmc,bmxc->bmx", m_loc, R_pkt)  # [B, M, 3]

            r_i = t_pkt - p_ag.unsqueeze(1)
            r_rms = torch.sqrt((w_piv * r_i.square().sum(dim=-1)).sum(dim=1, keepdim=True) + 1.0)
            F_ag = (w_piv.unsqueeze(-1) * f_i).sum(dim=1)
            tau_ag = (w_piv.unsqueeze(-1) * (torch.linalg.cross(r_i, f_i, dim=-1) / r_rms.unsqueeze(-1) + m_world)).sum(dim=1)

            delta_t = _safe_norm_vec(F_ag, self.max_trans)
            omega = _safe_norm_vec(tau_ag, self.max_rot)
            R_rig = _so3_exp_batch(omega)  # [B, 3, 3]

            ag_full = (chain_type == 1) & valid_mask
            x_ag = coords - p_ag[:, None, None, :]
            x_rot = torch.matmul(x_ag.reshape(B, -1, 3), R_rig.transpose(-2, -1)).reshape_as(coords)
            x_moved = x_rot + (p_ag + delta_t)[:, None, None, :]
            out_coords = torch.where(ag_full[:, :, None, None], x_moved, coords)
        return out_coords, delta_t, omega


class FlexFrameEquiHead(nn.Module):
    """Strictly SE(3)-equivariant local residue-frame update head on active fine residues."""

    def __init__(self, dim: int, max_trans: float = 2.0, max_rot_deg: float = 20.0) -> None:
        super().__init__()
        self.max_trans = float(max_trans)
        self.max_rot = float(max_rot_deg * math.pi / 180.0)
        self.norm = RMSNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, 6),
        )
        nn.init.normal_(self.mlp[-1].weight, std=0.002)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self,
        h: torch.Tensor,                  # [B, M, D]
        idx_pkt: torch.Tensor,            # [B, M]
        val_pkt: torch.Tensor,            # [B, M]
        coords: torch.Tensor,             # [B, N, 4, 3]
        ref_coords: torch.Tensor,         # [B, N, 4, 3]
        fine_mask: torch.Tensor,          # [B, N]
        valid_mask: torch.Tensor,         # [B, N]
        peptide_bond_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict bounded local residue-frame translation/rotation updates on active fine residues."""
        B, N, _, _ = coords.shape
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            raw = self.mlp(self.norm(h).float())
            dt = _safe_norm_vec(raw[..., :3], self.max_trans)
            dw = _safe_norm_vec(raw[..., 3:], self.max_rot)
            upd_pkt = torch.cat([dt, dw], dim=-1) * val_pkt.unsqueeze(-1).float()

            upd_full = coords.new_zeros((B, N, 6))
            b_idx = torch.arange(B, device=h.device).unsqueeze(1)
            upd_full[b_idx, idx_pkt] = upd_pkt
            out = decode_residue_frame_update(
                coords=coords,
                reference=ref_coords,
                update=upd_full,
                active_mask=fine_mask,
                valid_mask=valid_mask,
                peptide_bond_mask=peptide_bond_mask,
            )
        return out, upd_full


class EquiFrameRecycBackbone(nn.Module):
    """SE(3)-equivariant Pocket-Scoped Iterative Refiner drop-in replacement for `JiTStructureBackbone`."""

    backbone_parameterization = "residue_frame"

    def __init__(
        self,
        hidden_size: int = 160,
        depth: int = 4,
        num_heads: int = 4,
        edge_dim: int = 48,
        mlp_ratio: float = 2.0,
        num_recycles: int = 3,
        k_intra: int = 20,
        k_inter: int = 24,
        pocket_cutoff: float = 16.0,
        pocket_max_nodes: int = 256,
        aa_dropout: float = 0.25,
        attn_drop: float = 0.10,
        drop: float = 0.15,
        drop_path: float = 0.10,
        use_sparse_ipa: bool = False,
        ipa_num_points: int = 4,
        rigid_only: bool = False,
        rigid_first_recycle: bool = True,
        rigid_max_trans: float = 12.0,
        rigid_max_rot_deg: float = 25.0,
        flex_max_trans: float = 2.0,
        flex_max_rot_deg: float = 20.0,
        plm_dim: int = 0,
        plm_hidden: int = 32,
        plm_dropout: float = 0.20,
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
        self.rigid_first_recycle = bool(rigid_first_recycle)
        self.plm_dim = int(plm_dim)

        self.aa_embed = nn.Embedding(22, 64)
        self.chain_embed = nn.Embedding(2, 16)
        self.role_embed = nn.Embedding(3, 16)
        self.recyc_embed = nn.Embedding(max(1, num_recycles), 16)

        # Node input: 64 + 16 + 16 + 16 + 30 geom = 142
        self.node_in = nn.Sequential(
            nn.Linear(142, hidden_size),
            RMSNorm(hidden_size),
            nn.SiLU(),
        )
        self.recyc_h_proj = nn.Sequential(
            RMSNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
        )
        nn.init.normal_(self.recyc_h_proj[1].weight, std=0.02)
        nn.init.zeros_(self.recyc_h_proj[1].bias)

        if self.plm_dim > 0:
            ph = max(16, int(plm_hidden))
            self.plm_proj = nn.Sequential(
                nn.Linear(self.plm_dim, ph),
                nn.LayerNorm(ph),
                nn.SiLU(),
                nn.Dropout(plm_dropout),
                nn.Linear(ph, hidden_size),
            )
            nn.init.normal_(self.plm_proj[-1].weight, std=0.02)
            nn.init.zeros_(self.plm_proj[-1].bias)
        else:
            self.plm_proj = None

        # Edge input: 6*16 RBF (96) + dir_i(3) + dir_j(3) + R_rel(9) + inter(1) + pep(1) + sep_clip(1) + sep_rbf(15) = 129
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
                use_sparse_ipa=use_sparse_ipa,
                ipa_num_points=ipa_num_points,
            )
            for i in range(depth)
        ])

        self.rigid_head = RigidAgEquiHead(
            dim=hidden_size,
            edge_dim=edge_dim,
            max_trans=rigid_max_trans,
            max_rot_deg=rigid_max_rot_deg,
        )
        self.flex_head = (
            None
            if self.rigid_only
            else FlexFrameEquiHead(dim=hidden_size, max_trans=flex_max_trans, max_rot_deg=flex_max_rot_deg)
        )

        # Compatibility caches read by DHNJiTRefiner
        self._last_z_rigid: Optional[torch.Tensor] = None
        self._last_recycle_outputs: List[Dict[str, Any]] = []

    @torch.no_grad()
    def _select_pocket_indices(
        self,
        ref_coords: torch.Tensor,
        chain_type: torch.Tensor,
        fine_mask: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, _, _ = ref_coords.shape
        dev = ref_coords.device
        cb = build_virtual_cb(ref_coords)
        d_cb = torch.cdist(cb, cb, compute_mode='donot_use_mm_for_euclid_dist')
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
    def _compute_pocket_node_geom(
        self,
        coords: torch.Tensor,
        idx_pkt: torch.Tensor,
        val_pkt: torch.Tensor,
        chain_type: torch.Tensor,
        cdr_mask: torch.Tensor,
        fine_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        peptide_bond_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Compute O(N) backbone torsions + O(M^2) pocket-only contact/burial invariants -> [B, M, 30]."""
        B, N, _, _ = coords.shape
        n_at = coords[:, :, 0, :]
        ca = coords[:, :, 1, :]
        c_at = coords[:, :, 2, :]

        cos_phi = coords.new_zeros((B, N))
        sin_phi = coords.new_zeros((B, N))
        cos_psi = coords.new_zeros((B, N))
        sin_psi = coords.new_zeros((B, N))
        cos_omg = coords.new_zeros((B, N))
        sin_omg = coords.new_zeros((B, N))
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

        u_cb = cb_pkt - ca_pkt
        u_cb = u_cb / torch.sqrt(u_cb.square().sum(dim=-1, keepdim=True) + 1e-12)
        u_n = n_pkt - ca_pkt
        u_n = u_n / torch.sqrt(u_n.square().sum(dim=-1, keepdim=True) + 1e-12)
        d_nca = torch.sqrt((n_pkt - ca_pkt).square().sum(dim=-1) + 1e-12) - 1.458
        d_cac = torch.sqrt((c_pkt - ca_pkt).square().sum(dim=-1) + 1e-12) - 1.525
        dot_cbn = (u_cb * u_n).sum(dim=-1)

        d_cb_p = torch.cdist(cb_pkt, cb_pkt, compute_mode='donot_use_mm_for_euclid_dist')
        d_ca_p = torch.cdist(ca_pkt, ca_pkt, compute_mode='donot_use_mm_for_euclid_dist')
        ct_pkt = chain_type[b_idx, idx_pkt]
        inter_p = ct_pkt.unsqueeze(2) != ct_pkt.unsqueeze(1)
        same_p = ct_pkt.unsqueeze(2) == ct_pkt.unsqueeze(1)
        vp_p = val_pkt.unsqueeze(2) & val_pkt.unsqueeze(1)
        min_inter_cb = d_cb_p.masked_fill(~(vp_p & inter_p), 1e6).amin(dim=-1)

        intra_cnt = (torch.sigmoid(10.0 - d_ca_p) * (vp_p & same_p).float()).sum(dim=-1) / 20.0
        inter_8 = (torch.sigmoid(8.0 - d_cb_p) * (vp_p & inter_p).float()).sum(dim=-1) / 10.0
        inter_12 = (torch.sigmoid(12.0 - d_cb_p) * (vp_p & inter_p).float()).sum(dim=-1) / 20.0

        return torch.cat([
            torch.stack([
                cos_phi[b_idx, idx_pkt], sin_phi[b_idx, idx_pkt],
                cos_psi[b_idx, idx_pkt], sin_psi[b_idx, idx_pkt],
                cos_omg[b_idx, idx_pkt], sin_omg[b_idx, idx_pkt],
                d_nca, d_cac, dot_cbn, intra_cnt, inter_8, inter_12,
                fine_mask[b_idx, idx_pkt].float(), cdr_mask[b_idx, idx_pkt].float(),
            ], dim=-1),
            _rbf(min_inter_cb.clamp_max(20.0), 2.0, 18.0, 16),
        ], dim=-1)

    @torch.no_grad()
    def _build_sparse_knn_and_edges(
        self,
        coords_pkt: torch.Tensor,     # [B, M, 4, 3]
        ct_pkt: torch.Tensor,         # [B, M]
        val_pkt: torch.Tensor,        # [B, M]
        idx_pkt: torch.Tensor,        # [B, M]
        peptide_bond_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, M, _, _ = coords_pkt.shape
        dev = coords_pkt.device
        R_pkt, t_pkt = backbone_frames(coords_pkt)
        cb_pkt = build_virtual_cb(coords_pkt)
        atoms5 = torch.cat([coords_pkt, cb_pkt.unsqueeze(-2)], dim=-2)  # [B, M, 5, 3]

        d_ca = torch.cdist(t_pkt, t_pkt, compute_mode='donot_use_mm_for_euclid_dist')
        eye = torch.eye(M, dtype=torch.bool, device=dev).unsqueeze(0)
        vp = val_pkt.unsqueeze(2) & val_pkt.unsqueeze(1)
        same = vp & (ct_pkt.unsqueeze(2) == ct_pkt.unsqueeze(1)) & (~eye)
        diff = vp & (ct_pkt.unsqueeze(2) != ct_pkt.unsqueeze(1))

        ki = min(self.k_intra, M)
        kx = min(self.k_inter, M)
        di = d_ca.masked_fill(~same, 1e6)
        v_i, idx_i = torch.topk(-di, k=ki, dim=-1)
        ok_i = (-v_i) < 1e5

        dx = d_ca.masked_fill(~diff, 1e6)
        v_x, idx_x = torch.topk(-dx, k=kx, dim=-1)
        ok_x = (-v_x) < 1e5

        nbr_idx = torch.cat([idx_i, idx_x], dim=-1)  # [B, M, K]
        nbr_valid = torch.cat([ok_i, ok_x], dim=-1)
        nbr_inter = torch.cat([torch.zeros_like(ok_i), ok_x], dim=-1)
        nbr_idx = torch.where(nbr_valid, nbr_idx, 0)

        b_idx = torch.arange(B, device=dev)[:, None, None]
        aj = atoms5[b_idx, nbr_idx]       # [B, M, K, 5, 3]
        ai = atoms5.unsqueeze(2)          # [B, M, 1, 5, 3]
        Rj = R_pkt[b_idx, nbr_idx]        # [B, M, K, 3, 3]
        tj = t_pkt[b_idx, nbr_idx]        # [B, M, K, 3]

        def _pdist(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
            return torch.sqrt((p - q).square().sum(dim=-1) + 1e-12)

        d_pair = torch.stack([
            _pdist(ai[..., 1, :], aj[..., 1, :]),  # CA-CA
            _pdist(ai[..., 4, :], aj[..., 4, :]),  # CB-CB
            _pdist(ai[..., 0, :], aj[..., 3, :]),  # N_i-O_j
            _pdist(ai[..., 3, :], aj[..., 0, :]),  # O_i-N_j
            _pdist(ai[..., 1, :], aj[..., 4, :]),  # CA_i-CB_j
            _pdist(ai[..., 4, :], aj[..., 1, :]),  # CB_i-CA_j
        ], dim=-1)  # [B, M, K, 6]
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
            pb_edge = peptide_bond_mask[b_idx, min_orig].bool()
            is_pep_step = is_pep_step & pb_edge
        is_pep_f = is_pep_step.float().unsqueeze(-1)

        sep_clip = (sep.clamp(-32.0, 32.0) / 32.0).unsqueeze(-1) * (~nbr_inter).float().unsqueeze(-1)
        sep_mag = torch.log1p(sep.abs()).clamp_max(4.5)
        sep_rbf = _rbf(sep_mag, 0.0, 4.5, 15) * (~nbr_inter).float().unsqueeze(-1)

        edge_raw = torch.cat([rbf6, dir_i, dir_j, R_rel, is_inter_f, is_pep_f, sep_clip, sep_rbf], dim=-1)  # 129
        edge_raw = edge_raw * nbr_valid.unsqueeze(-1).float()
        return edge_raw, nbr_idx, nbr_valid, nbr_inter, R_pkt, t_pkt

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        decoys_canon: torch.Tensor,
        aatype: torch.Tensor,
        chain_type: torch.Tensor,
        cdr_mask: torch.Tensor,
        fine_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        supernode_coords: Optional[torch.Tensor] = None,
        supernode_assign: Optional[torch.Tensor] = None,
        supernode_valid: Optional[torch.Tensor] = None,
        drop_context_mask: Optional[torch.Tensor] = None,
        peptide_bond_mask: Optional[torch.Tensor] = None,
        plm_feat: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Run multi-recycle pocket-scoped SE(3)-equivariant backbone refinement."""
        del t, decoys_canon, supernode_coords, supernode_assign, supernode_valid, drop_context_mask
        B, N, _, _ = z_t.shape
        dev = z_t.device
        # Center coordinates on valid CA centroid (exact translation equivariance & cdist precision)
        vm_f = valid_mask.unsqueeze(-1).float()
        ca0 = z_t[:, :, 1, :].float()
        center0 = ((ca0 * vm_f).sum(dim=1) / valid_mask.sum(dim=1, keepdim=True).clamp_min(1).float()).detach()
        ref_coords = (z_t.float() - center0[:, None, None, :]).detach()

        # Sample residue AA dropout mask once per forward pass (shared across recycles like sequence identity)
        if self.training and self.aa_dropout > 0.0:
            drop_aa = (torch.rand((B, N), device=dev) < self.aa_dropout) & valid_mask
            aa_masked = torch.where(drop_aa, torch.full_like(aatype, 20), aatype)
        else:
            aa_masked = aatype

        idx_pkt, val_pkt = self._select_pocket_indices(ref_coords, chain_type, fine_mask, valid_mask)
        M = idx_pkt.shape[1]
        b_idx = torch.arange(B, device=dev).unsqueeze(1)
        aa_pkt = aa_masked[b_idx, idx_pkt].clamp(0, 21)
        ct_pkt = chain_type[b_idx, idx_pkt]
        cdr_pkt = cdr_mask[b_idx, idx_pkt]
        fine_pkt = fine_mask[b_idx, idx_pkt]
        role_pkt = torch.where(cdr_pkt, 1, torch.where(fine_pkt, 2, 0))
        plm_pkt = plm_feat[b_idx, idx_pkt] if (self.plm_proj is not None and plm_feat is not None) else None

        x_curr = ref_coords
        h_prev_full = z_t.new_zeros((B, N, self.hidden_size))
        recyc_outputs: List[Dict[str, Any]] = []
        last_rigid = x_curr

        for r in range(self.num_recycles):
            x_in = x_curr.detach()
            geom_pkt = self._compute_pocket_node_geom(
                x_in, idx_pkt, val_pkt, chain_type, cdr_mask, fine_mask, valid_mask, peptide_bond_mask
            )
            coords_pkt = x_in[b_idx, idx_pkt]
            edge_raw, nbr_idx, nbr_valid, nbr_inter, R_pkt, t_pkt = self._build_sparse_knn_and_edges(
                coords_pkt, ct_pkt, val_pkt, idx_pkt, peptide_bond_mask
            )

            rec_id = torch.full((B, M), r, dtype=torch.long, device=dev)
            node_raw = torch.cat([
                self.aa_embed(aa_pkt),
                self.chain_embed(ct_pkt.clamp(0, 1)),
                self.role_embed(role_pkt),
                self.recyc_embed(rec_id),
                geom_pkt.to(self.aa_embed.weight.dtype),
            ], dim=-1)

            h = self.node_in(node_raw)
            h = h + self.recyc_h_proj(h_prev_full[b_idx, idx_pkt].detach().to(h.dtype))
            if plm_pkt is not None:
                h = h + self.plm_proj(plm_pkt.to(h.dtype))
            h = h * val_pkt.unsqueeze(-1).to(h.dtype)

            e = self.edge_in(edge_raw.to(h.dtype)) * nbr_valid.unsqueeze(-1).to(h.dtype)
            for blk in self.blocks:
                h, e = blk(h, e, nbr_idx, nbr_valid, val_pkt, R_pkt, t_pkt)

            x_rigid, delta_t, omega = self.rigid_head(
                h=h, e=e, coords=x_in, chain_type=chain_type, valid_mask=valid_mask,
                nbr_idx=nbr_idx, nbr_valid=nbr_valid, nbr_inter=nbr_inter,
                ct_pkt=ct_pkt, val_pkt=val_pkt, R_pkt=R_pkt, t_pkt=t_pkt,
            )

            if self.flex_head is not None:
                x_flex, delta_flex = self.flex_head(
                    h=h, idx_pkt=idx_pkt, val_pkt=val_pkt, coords=x_rigid, ref_coords=ref_coords,
                    fine_mask=fine_mask, valid_mask=valid_mask, peptide_bond_mask=peptide_bond_mask,
                )
                if self.rigid_first_recycle and r == 0:
                    # Keep recycle 0 strictly rigid structurally while touching flex_head graph cleanly
                    x_out = x_rigid + 0.0 * x_flex.sum()
                    delta_flex_used = delta_flex * 0.0
                else:
                    x_out = x_flex
                    delta_flex_used = delta_flex
            else:
                x_out = x_rigid
                delta_flex_used = None

            # Scatter refined node hidden state back into [B, N, D] for next recycle
            next_h_full = h_prev_full.new_zeros((B, N, self.hidden_size))
            next_h_full[b_idx, idx_pkt] = h.detach().to(next_h_full.dtype)
            h_prev_full = next_h_full

            x_curr = x_out
            last_rigid = x_rigid
            c_off = center0[:, None, None, :]
            recyc_outputs.append({
                "x_out": x_out + c_off,
                "x_rigid": x_rigid + c_off,
                "delta_flex": delta_flex_used,
                "delta_t": delta_t,
                "omega": omega,
            })

        c_off = center0[:, None, None, :]
        self._last_z_rigid = last_rigid + c_off
        self._last_recycle_outputs = recyc_outputs
        return x_curr + c_off, {"num_recycles": self.num_recycles}
