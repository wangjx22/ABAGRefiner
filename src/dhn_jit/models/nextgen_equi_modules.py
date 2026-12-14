"""Next-Gen Modular Extensions for AllostericEquiRefiner (`FR-F` / `M1..M6` series).

Implements four strictly SE(3)-equivariant, zero-leakage methodological pillars:
  1. OpenDDE-v2 Inspired 4-Factor Surface-Normal Shape Complementarity & Anchor Compliance Conditioning
     (`compute_opendde_shape_comp_fields`, `OpenDDEShapeCompModule`, `compute_opendde_sc_loss`)
  2. Curvature & Energy-Feedback Meta-Learned SE(3) Line-Search (`MetaLineSearchController`)
  3. Low-Dimensional (`36D`) Physical Fast-Modulator Bank & Strictly Label-Free Differentiable
     Self-Supervised Physical Potential for First-Order Meta-SGD / FOMAML Test-Time Adaptation
     (`FastPhysicalModulatorBank`, `compute_self_supervised_phys_loss_per_sample`)
  4. Bounded Gaussian Impulse Policy Head for Ground-Truth Geometric Reward GRPO & Trajectory-DPO
     (`GaussianImpulsePolicyHead`)
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from dhn_jit.geometry.se3 import (
    _so3_exp_batch,
    backbone_frames,
    build_virtual_cb,
    kabsch_transform,
)
from dhn_jit.models.equiframe_refiner import RMSNorm


# ---------------------------------------------------------------------------
# Pillar 1: OpenDDE-v2 4-Factor Surface-Normal Shape Complementarity
# ---------------------------------------------------------------------------

def _masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    neg_big = torch.full_like(logits, -1e9)
    ml = torch.where(mask, logits, neg_big)
    mx = ml.amax(dim=dim, keepdim=True)
    mx = torch.where(mask.any(dim=dim, keepdim=True), mx, torch.zeros_like(mx))
    ex = torch.where(mask, torch.exp((ml - mx).clamp(-40.0, 0.0)), torch.zeros_like(logits))
    den = ex.sum(dim=dim, keepdim=True).clamp_min(eps)
    return torch.where(mask, ex / den, torch.zeros_like(logits))


def compute_opendde_shape_comp_fields(
    coords: torch.Tensor,        # [B, N, 4, 3]
    chain_type: torch.Tensor,    # [B, N] (0=Ab, 1=Ag)
    valid_mask: torch.Tensor,    # [B, N]
    density_sigma: float = 2.4,
    iface_cutoff: float = 12.0,
    gap_mean: float = 5.2,
    gap_scale: float = 2.0,
    clash_dist: float = 3.2,
    clash_scale: float = 0.45,
    pool_temp: float = 16.0,
    chunk_size: int = 128,
    return_pair_map: bool = False,
    eps: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """Exact backbone+virtual-CB adaptation of OpenDDE's 4-factor shape complementarity fields.

    100% sequence-blind and strictly SO(3)-equivariant (outward normals) / SE(3)-invariant (scores).
    """
    with torch.amp.autocast(device_type=coords.device.type, enabled=False):
        c32 = coords.float()
        B, N, _, _ = c32.shape
        dev = c32.device
        vm = valid_mask.bool()
        cb = build_virtual_cb(c32)                                  # [B, N, 3]
        atoms5 = torch.cat([c32, cb.unsqueeze(-2)], dim=-2)         # [B, N, 5, 3]
        all_atoms = atoms5.reshape(B, N * 5, 3)                     # [B, 5N, 3]
        atom_ct = chain_type.unsqueeze(-1).expand(B, N, 5).reshape(B, N * 5)
        atom_vm = vm.unsqueeze(-1).expand(B, N, 5).reshape(B, N * 5)

        inv_2s2 = 1.0 / (2.0 * density_sigma * density_sigma)
        inv_s2 = 1.0 / (density_sigma * density_sigma)

        # 1. Intra-partner Gaussian density gradient -> outward molecular surface normal n_i
        grad_chunks = []
        for s in range(0, N, chunk_size):
            e = min(N, s + chunk_size)
            cent = cb[:, s:e, :]                                    # [B, C, 3]
            ct_c = chain_type[:, s:e]                               # [B, C]
            same_p = (ct_c.unsqueeze(-1) == atom_ct.unsqueeze(1)) & atom_vm.unsqueeze(1) & vm[:, s:e].unsqueeze(-1)
            delta = cent.unsqueeze(2) - all_atoms.unsqueeze(1)      # [B, C, 5N, 3]
            sq = delta.square().sum(dim=-1)
            # Zero-out far atoms (> 4*sigma) and self-distance smoothly via Gaussian
            gw = torch.exp((-sq * inv_2s2).clamp(-40.0, 0.0)) * same_p.float()
            grad_chunks.append((gw.unsqueeze(-1) * delta).sum(dim=2) * inv_s2)
        tok_grad = torch.cat(grad_chunks, dim=1)                    # [B, N, 3]
        n_strength = torch.sqrt(tok_grad.square().sum(dim=-1) + 1e-12)
        n_world = tok_grad / n_strength.clamp_min(eps).unsqueeze(-1)
        tok_valid = vm & (n_strength > 1e-3)

        # 2. Cross-partner 4-factor pair shape complementarity: facing * opposite * gap * anti_clash
        d_pair_chunks = []
        sc_tok_chunks = []
        tok_mask_chunks = []
        pair_sc_chunks = []
        pair_m_chunks = []
        topk_vals = c32.new_full((B, 32), -1e9)

        for s in range(0, N, chunk_size):
            e = min(N, s + chunk_size)
            c_ch = cb[:, s:e, :]
            n_ch = n_world[:, s:e, :]
            v_ch = tok_valid[:, s:e]
            ct_ch = chain_type[:, s:e]

            delta_ij = cb.unsqueeze(1) - c_ch.unsqueeze(2)          # [B, C, N, 3] (j - i)
            dist_ij = torch.sqrt(delta_ij.square().sum(dim=-1) + 1e-12)
            u_ij = delta_ij / dist_ij.clamp_min(eps).unsqueeze(-1)

            ni = n_ch.unsqueeze(2)                                  # [B, C, 1, 3]
            nj = n_world.unsqueeze(1)                               # [B, 1, N, 3]
            facing = F.relu((ni * u_ij).sum(dim=-1)) * F.relu((nj * (-u_ij)).sum(dim=-1))
            opposite = 0.5 * (1.0 - (ni * nj).sum(dim=-1))
            gap = torch.exp(-(((dist_ij - gap_mean) / gap_scale) ** 2))
            anti_clash = 1.0 - torch.sigmoid((clash_dist - dist_ij) / clash_scale)
            p_sc = facing * opposite * gap * anti_clash

            cross = (ct_ch.unsqueeze(2) != chain_type.unsqueeze(1))
            p_mask = v_ch.unsqueeze(2) & tok_valid.unsqueeze(1) & cross & (dist_ij <= iface_cutoff)
            p_sc = torch.where(p_mask, p_sc, torch.zeros_like(p_sc))

            w_p = _masked_softmax(-(dist_ij * dist_ij) / pool_temp, p_mask, dim=-1, eps=eps)
            s_tok = (w_p * p_sc).sum(dim=-1)
            m_tok = p_mask.any(dim=-1)
            s_tok = torch.where(m_tok, s_tok, torch.zeros_like(s_tok))
            sc_tok_chunks.append(s_tok)
            tok_mask_chunks.append(m_tok)
            if return_pair_map:
                pair_sc_chunks.append(p_sc)
                pair_m_chunks.append(p_mask)

            # Differentiable top-32 pair accumulation across chunks
            flat_sc = torch.where(p_mask, p_sc, c32.new_full(p_sc.shape, -1e9)).reshape(B, -1)
            k_c = min(32, flat_sc.shape[1])
            ch_top = torch.topk(flat_sc, k=k_c, dim=-1).values
            topk_vals = torch.topk(torch.cat([topk_vals, ch_top], dim=-1), k=32, dim=-1).values

        sc_token = torch.cat(sc_tok_chunks, dim=1)                  # [B, N]
        sc_tok_mask = torch.cat(tok_mask_chunks, dim=1)             # [B, N]
        sc_global = sc_token.sum(dim=-1) / sc_tok_mask.float().sum(dim=-1).clamp_min(1.0)
        sc_global = torch.where(sc_tok_mask.any(dim=-1), sc_global, torch.zeros_like(sc_global))

        valid_top = topk_vals > -1e5
        sc_top32 = torch.where(valid_top, topk_vals, torch.zeros_like(topk_vals)).sum(dim=-1) / valid_top.float().sum(dim=-1).clamp_min(1.0)
        sc_top32 = torch.where(valid_top.any(dim=-1), sc_top32, torch.zeros_like(sc_top32))

        out = {
            "normal_world": n_world,
            "normal_strength": n_strength,
            "sc_token": sc_token,
            "sc_token_mask": sc_tok_mask,
            "sc_global": sc_global,
            "sc_top32": sc_top32,
        }
        if return_pair_map:
            out["pair_sc"] = torch.cat(pair_sc_chunks, dim=1)
            out["pair_mask"] = torch.cat(pair_m_chunks, dim=1)
        return out


class OpenDDEShapeCompModule(nn.Module):
    """Injects OpenDDE-v2 surface-normal shape complementarity & anchor compliance into AllostericEquiRefiner."""

    def __init__(self, hidden_size: int, edge_dim: int, strict_zero_init: bool = False) -> None:
        super().__init__()
        self.node_proj = nn.Sequential(
            nn.Linear(5, 32),
            nn.SiLU(),
            nn.Linear(32, hidden_size),
        )
        if strict_zero_init:
            nn.init.zeros_(self.node_proj[-1].weight)
        else:
            nn.init.normal_(self.node_proj[-1].weight, std=1e-3)
        nn.init.zeros_(self.node_proj[-1].bias)

        self.edge_proj = nn.Sequential(
            nn.Linear(4, 24),
            nn.SiLU(),
            nn.Linear(24, edge_dim),
        )
        if strict_zero_init:
            nn.init.zeros_(self.edge_proj[-1].weight)
        else:
            nn.init.normal_(self.edge_proj[-1].weight, std=1e-3)
        nn.init.zeros_(self.edge_proj[-1].bias)

        # Learnable anchor compliance stiffness (pins high-confidence well-packed anchors, frees CDR3/clash loops)
        self.raw_anc_stiff = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))

    def compute_node_edge_residuals(
        self,
        coords: torch.Tensor,          # [B, N, 4, 3]
        chain_type: torch.Tensor,      # [B, N]
        valid_mask: torch.Tensor,      # [B, N]
        idx_z0: torch.Tensor,          # [B, M]
        val_z0: torch.Tensor,          # [B, M]
        nbr_idx: torch.Tensor,         # [B, M, K]
        nbr_valid: torch.Tensor,       # [B, M, K]
        nbr_inter: torch.Tensor,       # [B, M, K]
        R_pkt: torch.Tensor,           # [B, M, 3, 3]
        t_pkt: torch.Tensor,           # [B, M, 3]
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute OpenDDE outward-normal shape-complementarity node/edge residuals on Zone-0."""
        B, M = idx_z0.shape
        dev = coords.device
        b_idx = torch.arange(B, device=dev).unsqueeze(1)
        with torch.no_grad():
            sc = compute_opendde_shape_comp_fields(coords, chain_type, valid_mask, return_pair_map=False)
            n_z0 = sc["normal_world"][b_idx, idx_z0]               # [B, M, 3]
            ns_z0 = sc["normal_strength"][b_idx, idx_z0]           # [B, M]
            st_z0 = sc["sc_token"][b_idx, idx_z0]                  # [B, M]
            # Local-frame projection R_i^T n_i (strictly SE(3)-invariant!)
            n_loc = torch.einsum("bmx,bmxc->bmc", n_z0, R_pkt)
            node_feat5 = torch.cat([
                torch.log1p(ns_z0.clamp_min(0.0)).unsqueeze(-1),
                n_loc,
                st_z0.unsqueeze(-1),
            ], dim=-1) * val_z0.float().unsqueeze(-1)

            # Edge 4-factor invariants on Zone-0 cross-chain edges
            cb_full = build_virtual_cb(coords.float())
            cb_z0 = cb_full[b_idx, idx_z0]                         # [B, M, 3]
            b3 = torch.arange(B, device=dev)[:, None, None]
            cb_j = cb_z0[b3, nbr_idx]
            n_j = n_z0[b3, nbr_idx]
            delta_ij = cb_j - cb_z0.unsqueeze(2)
            dist_ij = torch.sqrt(delta_ij.square().sum(dim=-1) + 1e-12)
            u_ij = delta_ij / dist_ij.clamp_min(1e-6).unsqueeze(-1)
            ni_e = n_z0.unsqueeze(2)
            facing = F.relu((ni_e * u_ij).sum(dim=-1)) * F.relu((n_j * (-u_ij)).sum(dim=-1))
            opposite = 0.5 * (1.0 - (ni_e * n_j).sum(dim=-1))
            gap = torch.exp(-(((dist_ij - 5.2) / 2.0) ** 2))
            anti_cl = 1.0 - torch.sigmoid((3.2 - dist_ij) / 0.45)
            pair_sc = facing * opposite * gap * anti_cl
            e_m = (nbr_valid & nbr_inter).float().unsqueeze(-1)
            edge_feat4 = torch.stack([facing, opposite, gap, pair_sc], dim=-1) * e_m

        dh = self.node_proj(node_feat5) * val_z0.float().unsqueeze(-1)
        de = self.edge_proj(edge_feat4) * e_m
        return dh, de, sc

    def modulate_gamma0(
        self,
        gamma0: torch.Tensor,          # [B, N]
        ff_cur: torch.Tensor,          # [B, N, 46]
        role7: torch.Tensor,           # [B, N]
        valid_mask: torch.Tensor,      # [B, N]
    ) -> torch.Tensor:
        """Damp elastic compliance `gamma0` on well-packed non-CDR3 anchor residues."""
        with torch.amp.autocast(device_type=gamma0.device.type, enabled=False):
            ff32 = ff_cur.float()
            dlb = ff32[..., 2]
            f_dlb_n = torch.sqrt(ff32[..., 18:30].reshape(ff32.shape[0], ff32.shape[1], 4, 3)[:, :, 1].square().sum(dim=-1) + 1e-12)
            f_cl_n = torch.sqrt(ff32[..., 30:42].reshape(ff32.shape[0], ff32.shape[1], 4, 3)[:, :, 1].square().sum(dim=-1) + 1e-12)
            is_cdr3 = (role7 == 1) | (role7 == 3)
            c_anc = torch.sigmoid(dlb - 0.5 * f_cl_n - 0.3 * f_dlb_n) * (~is_cdr3).float() * valid_mask.float()
            stiff = F.softplus(self.raw_anc_stiff)
            return gamma0 / (1.0 + stiff * c_anc)


def compute_opendde_sc_loss(
    pred_bb: torch.Tensor,
    gt_bb: torch.Tensor,
    chain_type: torch.Tensor,
    gt_mask: torch.Tensor,
    sample_weights: torch.Tensor,
) -> torch.Tensor:
    """3-axis OpenDDE shape-complementarity loss strictly supervised on resolved `gt_mask`."""
    B = pred_bb.shape[0]
    with torch.amp.autocast(device_type=pred_bb.device.type, enabled=False):
        p32 = pred_bb.float()
        g32 = gt_bb.float().detach()
        gm = gt_mask.bool()
        sc_pr = compute_opendde_shape_comp_fields(p32, chain_type, gm, return_pair_map=False)
        with torch.no_grad():
            sc_gt = compute_opendde_shape_comp_fields(g32, chain_type, gm, return_pair_map=False)

        m_tok = sc_gt["sc_token_mask"] | sc_pr["sc_token_mask"]
        tok_l = (F.smooth_l1_loss(sc_pr["sc_token"], sc_gt["sc_token"], beta=0.05, reduction="none") * m_tok.float()).sum(dim=1) / m_tok.float().sum(dim=1).clamp_min(1.0)
        top_l = F.relu(sc_gt["sc_top32"] - sc_pr["sc_top32"])

        # Kabsch-aligned outward surface normal orientation complementarity across interface residues
        n_pr = sc_pr["normal_world"]
        n_gt = sc_gt["normal_world"]
        ori_list = []
        for b in range(B):
            mb = m_tok[b] & gm[b]
            if int(mb.sum().item()) < 4:
                ori_list.append(p32.new_zeros(()))
                continue
            Rb, _ = kabsch_transform(p32[b : b + 1, :, 1, :].detach(), g32[b : b + 1, :, 1, :], mask=mb.unsqueeze(0))
            n_pr_aln = torch.einsum("nc,xc->nx", n_pr[b, mb], Rb[0])
            cos_n = (n_pr_aln * n_gt[b, mb]).sum(dim=-1).clamp(-1.0, 1.0)
            ori_list.append((1.0 - cos_n).mean())
        ori_l = torch.stack(ori_list)
        per_b = tok_l + 0.5 * top_l + 0.35 * ori_l
        sw = sample_weights.to(dtype=per_b.dtype, device=per_b.device)
        return (per_b * sw).sum() / sw.sum().clamp_min(1.0)


# ---------------------------------------------------------------------------
# Pillar 2: Curvature & Energy-Feedback Meta-Learned SE(3) Line-Search
# ---------------------------------------------------------------------------

class MetaLineSearchController(nn.Module):
    """Learned secant / backtracking controller across recycles using strictly SE(3)-invariant trial feedback."""

    def __init__(self, hidden_size: int, strict_zero_init: bool = False) -> None:
        super().__init__()
        self.node_fb_proj = nn.Sequential(
            nn.Linear(6, 32),
            nn.SiLU(),
            nn.Linear(32, hidden_size),
        )
        if strict_zero_init:
            nn.init.zeros_(self.node_fb_proj[-1].weight)
        else:
            nn.init.normal_(self.node_fb_proj[-1].weight, std=1e-3)
        nn.init.zeros_(self.node_fb_proj[-1].bias)

        self.ctrl_mlp = nn.Sequential(
            nn.Linear(8, 32),
            nn.SiLU(),
            nn.Linear(32, 4),  # raw_bt, raw_s_rig, raw_s_flex, raw_s_tether
        )
        if strict_zero_init:
            nn.init.zeros_(self.ctrl_mlp[-1].weight)
        else:
            nn.init.normal_(self.ctrl_mlp[-1].weight, std=1e-3)
        nn.init.zeros_(self.ctrl_mlp[-1].bias)

    @staticmethod
    def _smooth_cb55_count(coords: torch.Tensor, chain_type: torch.Tensor, aatype: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        B = coords.shape[0]
        cb = build_virtual_cb(coords.float())
        has_cb = valid_mask.bool() & (aatype != 5) & (aatype < 20)
        out = coords.new_zeros((B,), dtype=torch.float32)
        for b in range(B):
            ab = (chain_type[b] == 0) & has_cb[b]
            ag = (chain_type[b] == 1) & has_cb[b]
            if ab.any() and ag.any():
                d = torch.cdist(cb[b, ab], cb[b, ag], compute_mode="donot_use_mm_for_euclid_dist")
                out[b] = torch.sigmoid((5.5 - d) / 0.35).sum()
        return out

    def compute_feedback_and_controls(
        self,
        x_prev: torch.Tensor,       # [B, N, 4, 3]
        ff_prev: torch.Tensor,      # [B, N, 46]
        x_cur: torch.Tensor,        # [B, N, 4, 3]
        ff_cur: torch.Tensor,       # [B, N, 46]
        d_inter_cb: torch.Tensor,   # [B, N]
        chain_type: torch.Tensor,   # [B, N]
        aatype: torch.Tensor,       # [B, N]
        valid_mask: torch.Tensor,   # [B, N]
        idx_z0: torch.Tensor,       # [B, M]
        val_z0: torch.Tensor,       # [B, M]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute recycle-to-recycle SE(3)-invariant trial feedback and geodesic backtracking controls."""
        B = x_cur.shape[0]
        dev = x_cur.device
        b_idx = torch.arange(B, device=dev).unsqueeze(1)
        with torch.no_grad():
            R0, t0 = backbone_frames(x_prev.float())
            R1, t1 = backbone_frames(x_cur.float())
            ff0 = ff_prev.float()
            ff1 = ff_cur.float()

            # Map local-frame CA forces to world frame -> dot product is strictly SE(3)-invariant!
            fc0_w = torch.einsum("bnc,bnxc->bnx", ff0[..., 6:18].reshape(B, -1, 4, 3)[:, :, 1], R0)
            fc1_w = torch.einsum("bnc,bnxc->bnx", ff1[..., 6:18].reshape(B, -1, 4, 3)[:, :, 1], R1)
            fl0_w = torch.einsum("bnc,bnxc->bnx", ff0[..., 30:42].reshape(B, -1, 4, 3)[:, :, 1], R0)
            fl1_w = torch.einsum("bnc,bnxc->bnx", ff1[..., 30:42].reshape(B, -1, 4, 3)[:, :, 1], R1)

            cos_fc = (fc0_w * fc1_w).sum(dim=-1) / (
                torch.sqrt(fc0_w.square().sum(dim=-1) + 1e-8) * torch.sqrt(fc1_w.square().sum(dim=-1) + 1e-8)
            ).clamp_min(1e-4)
            cos_fl = (fl0_w * fl1_w).sum(dim=-1) / (
                torch.sqrt(fl0_w.square().sum(dim=-1) + 1e-8) * torch.sqrt(fl1_w.square().sum(dim=-1) + 1e-8)
            ).clamp_min(1e-4)

            ddlb = (ff1[..., 2] - ff0[..., 2]).clamp(-5.0, 5.0)
            dc5 = torch.asinh(ff1[..., 42] - ff0[..., 42])
            disp = torch.sqrt((t1 - t0).square().sum(dim=-1) + 1e-12)
            # Local force norm ratio log((||f1||+0.1)/(||f0||+0.1))
            f_ratio = torch.log(
                (torch.sqrt(fc1_w.square().sum(dim=-1) + 1e-8) + 0.1)
                / (torch.sqrt(fc0_w.square().sum(dim=-1) + 1e-8) + 0.1)
            ).clamp(-3.0, 3.0)

            fb_full = torch.stack([cos_fc, cos_fl, ddlb, dc5, torch.log1p(disp), f_ratio], dim=-1)
            fb_z0 = fb_full[b_idx, idx_z0] * val_z0.float().unsqueeze(-1)

            if_m = ((d_inter_cb <= 10.0) & valid_mask.bool()).float()
            if_den = if_m.sum(dim=1, keepdim=True).clamp_min(1.0)
            vf = valid_mask.float()
            v_den = vf.sum(dim=1, keepdim=True).clamp_min(1.0)

            dc5_tot = ((ff1[..., 42] - ff0[..., 42]) * vf).sum(dim=1, keepdim=True) * 0.5
            dbb_tot = ((ff1[..., 43] - ff0[..., 43]) * vf).sum(dim=1, keepdim=True) * 0.5
            dncb = (self._smooth_cb55_count(x_cur, chain_type, aatype, valid_mask) - self._smooth_cb55_count(x_prev, chain_type, aatype, valid_mask)).unsqueeze(-1)

            glob8 = torch.cat([
                (cos_fc * if_m).sum(dim=1, keepdim=True) / if_den,
                (cos_fl * if_m).sum(dim=1, keepdim=True) / if_den,
                (ddlb * if_m).sum(dim=1, keepdim=True) / if_den,
                torch.asinh(dc5_tot),
                torch.asinh(dbb_tot),
                torch.asinh(dncb),
                (disp * vf).sum(dim=1, keepdim=True) / v_den,
                (disp * vf).amax(dim=1, keepdim=True),
            ], dim=-1)

        dh_fb = self.node_fb_proj(fb_z0) * val_z0.float().unsqueeze(-1)
        raw_c = self.ctrl_mlp(glob8)
        beta_bt = 0.25 + 0.75 * torch.sigmoid(raw_c[:, 0:1] + 2.2)        # [B, 1] in (0.25, 1.0), ~0.925 at init
        scale_rig = 2.0 * torch.sigmoid(raw_c[:, 1:2])                     # [B, 1] ~1.0 at init
        scale_flex = 2.0 * torch.sigmoid(raw_c[:, 2:3])                    # [B, 1] ~1.0 at init
        scale_tether = torch.exp(0.5 * torch.tanh(raw_c[:, 3:4]))          # [B, 1] ~1.0 at init
        return dh_fb, {
            "beta_bt": beta_bt,
            "scale_rig": scale_rig,
            "scale_flex": scale_flex,
            "scale_tether": scale_tether,
        }

    @staticmethod
    def geodesic_backtrack_coords(
        x_prev: torch.Tensor,       # [B, N, 4, 3]
        x_cur: torch.Tensor,        # [B, N, 4, 3]
        beta_bt: torch.Tensor,      # [B, 1] in [0, 1]
        valid_mask: torch.Tensor,   # [B, N]
    ) -> torch.Tensor:
        """Exact per-residue rigid-frame SE(3) geodesic interpolation between x_prev (0) and x_cur (1)."""
        with torch.amp.autocast(device_type=x_cur.device.type, enabled=False):
            c0 = x_prev.float()
            c1 = x_cur.float()
            R0, t0 = backbone_frames(c0)
            R1, t1 = backbone_frames(c1)
            R_rel = torch.matmul(R1, R0.transpose(-2, -1))
            trc = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
            theta = torch.acos(((trc - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6))
            skew_v = torch.stack([
                R_rel[..., 2, 1] - R_rel[..., 1, 2],
                R_rel[..., 0, 2] - R_rel[..., 2, 0],
                R_rel[..., 1, 0] - R_rel[..., 0, 1],
            ], dim=-1)
            om = 0.5 * skew_v / torch.sinc(theta / math.pi).clamp_min(1e-4).unsqueeze(-1)
            b_exp = beta_bt.float().view(-1, 1, 1)
            dR = _so3_exp_batch((b_exp * om).reshape(-1, 3)).reshape_as(R0)
            R_g = torch.matmul(dR, R0)
            t_g = t0 + b_exp * (t1 - t0)
            x_loc = torch.einsum("bnax,bnxc->bnac", c0 - t0.unsqueeze(2), R0)
            x_out = torch.einsum("bnac,bnxc->bnax", x_loc, R_g) + t_g.unsqueeze(2)
            return torch.where(valid_mask[:, :, None, None], x_out, c0)


# ---------------------------------------------------------------------------
# Pillar 3: Low-Dim Physical Fast-Modulator Bank & Self-Supervised FOMAML
# ---------------------------------------------------------------------------

class FastPhysicalModulatorBank(nn.Module):
    """36-dimensional fast physical modulator bank + Meta-SGD learned per-parameter inner learning rates.

    At phi == 0, all multiplicative gains are identically exp(0) == 1.0 and additive logit shifts are 0.0.
    Layout (36 scalars per complex [B, 36]):
      [0:6]   : Ag rigid force/torque channel log-gains
      [6:8]   : EqGate (rig, flex) logit shifts
      [8:14]  : Zone-0 force/torque channel log-gains
      [14:21] : Per-role7 compliance log-multipliers
      [21:24] : CDR3 arch-hinge scale, Zone-0 cap_t scale, SENM u_cap scale
      [24:30] : SENM stiffness log-scales (k_cn, k_ang, k_3d, k_hb, k_rot, mu0)
      [30:36] : VL rigid scale + global rigid/flex trust damping
    """

    def __init__(self, init_inner_lr_logit: float = -3.2) -> None:
        super().__init__()
        self.phi0 = nn.Parameter(torch.zeros(36, dtype=torch.float32))
        self.log_inner_lr = nn.Parameter(torch.full((36,), float(init_inner_lr_logit), dtype=torch.float32))

    def get_inner_lr(self) -> torch.Tensor:
        """Return strictly positive per-parameter Meta-SGD inner learning rates in `[1e-4, 0.25]`."""
        return F.softplus(self.log_inner_lr).clamp(1e-4, 0.25)

    @staticmethod
    def unpack(phi_b: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Unpack [B, 36] fast modulators into bounded physical multipliers/offsets."""
        p = 0.8 * torch.tanh(phi_b.float() / 0.8)  # smooth bounded range (-0.8, 0.8)
        return {
            "ag_rig_gain": torch.exp(p[:, 0:6]),              # [B, 6]
            "eq_rig_shift": p[:, 6:7],                        # [B, 1]
            "eq_flex_shift": p[:, 7:8],                       # [B, 1]
            "z0_phys_gain": torch.exp(p[:, 8:14]),            # [B, 6]
            "role7_comp_gain": torch.exp(p[:, 14:21]),        # [B, 7]
            "hinge_gain": torch.exp(p[:, 21:22]),             # [B, 1]
            "z0_cap_gain": torch.exp(0.5 * p[:, 22:23]),      # [B, 1]
            "senm_cap_gain": torch.exp(0.5 * p[:, 23:24]),    # [B, 1]
            "senm_k_gain": torch.exp(p[:, 24:30]),            # [B, 6] (k_cn, k_ang, k_3d, k_hb, k_rot, mu0)
            "vl_rig_gain": torch.exp(p[:, 30:32]),            # [B, 2] (t, w)
            "glob_rig_gain": torch.exp(0.6 * p[:, 32:34]),    # [B, 2] (t, w)
            "glob_flex_gain": torch.exp(0.6 * p[:, 34:36]),   # [B, 2] (f, tau)
        }


def compute_self_supervised_phys_loss_per_sample(
    coords: torch.Tensor,                       # [B, N, 4, 3]
    x0_ref: torch.Tensor,                       # [B, N, 4, 3]
    chain_type: torch.Tensor,                   # [B, N]
    cdr_mask: torch.Tensor,                     # [B, N]
    d_locus: torch.Tensor,                      # [B, N]
    aatype: torch.Tensor,                       # [B, N]
    valid_mask: torch.Tensor,                   # [B, N]
    peptide_bond_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    """Strictly label-free, SE(3)-invariant differentiable physical energy per complex `[B]`.

    By construction, accepts NO ground-truth coordinates or masks (`gt`, `gt_mask` strictly forbidden).
    Identical at both training time and blind test-time inner-loop adaptation.
    """
    with torch.amp.autocast(device_type=coords.device.type, enabled=False):
        c = coords.float()
        c0 = x0_ref.float().detach()
        B, N, _, _ = c.shape
        dev = c.device
        vm = valid_mask.bool()
        cb = build_virtual_cb(c)
        cb0 = build_virtual_cb(c0).detach()
        a5 = torch.cat([c, cb.unsqueeze(-2)], dim=-2)
        a5_0 = torch.cat([c0, cb0.unsqueeze(-2)], dim=-2)

        # CrysA 5-atom inter-chain steric threshold matrix
        T5 = c.new_tensor([
            [3.06, 3.06, 3.06, 2.66, 2.80],
            [3.06, 3.61, 3.06, 3.06, 2.80],
            [3.06, 3.06, 3.06, 3.06, 2.80],
            [2.66, 3.06, 3.06, 3.06, 2.80],
            [2.80, 2.80, 2.80, 2.80, 3.15],
        ])
        has_cb = vm & (aatype != 5) & (aatype < 20)

        # OpenDDE outward-normal shape complementarity (label-free!)
        sc = compute_opendde_shape_comp_fields(c, chain_type, vm, return_pair_map=False)
        sc_g = sc["sc_global"]  # [B]

        # Peptide C_i - N_{i+1} covalent conservation
        if N > 1 and peptide_bond_mask is not None and peptide_bond_mask.any():
            pb_m = peptide_bond_mask.bool() & vm[:, :-1] & vm[:, 1:]
            d_cn = torch.sqrt((c[:, :-1, 2] - c[:, 1:, 0]).square().sum(dim=-1) + 1e-12)
            d_cn0 = torch.sqrt((c0[:, :-1, 2] - c0[:, 1:, 0]).square().sum(dim=-1) + 1e-12).detach()
            e_cn = (((d_cn - d_cn0).square()) * pb_m.float()).sum(dim=1) / pb_m.float().sum(dim=1).clamp_min(1.0)
        else:
            e_cn = c.new_zeros((B,))

        losses = []
        for b in range(B):
            ab = (chain_type[b] == 0) & vm[b]
            ag = (chain_type[b] == 1) & vm[b]
            e_cl = c.new_zeros(())
            e_con = c.new_zeros(())
            if ab.any() and ag.any():
                d_ca0 = torch.cdist(c0[b, ab, 1], c0[b, ag, 1], compute_mode="donot_use_mm_for_euclid_dist")
                ab_n = (d_ca0 < 14.0).any(dim=1)
                ag_n = (d_ca0 < 14.0).any(dim=0)
                if ab_n.any() and ag_n.any():
                    pa = a5[b, ab][ab_n]       # [na, 5, 3]
                    pg = a5[b, ag][ag_n]       # [ng, 5, 3]
                    pa0 = a5_0[b, ab][ab_n]
                    pg0 = a5_0[b, ag][ag_n]
                    na, ng = pa.shape[0], pg.shape[0]
                    # Valid 5-atom mask (mask virtual CB on GLY)
                    ma = torch.ones((na, 5), dtype=torch.bool, device=dev); ma[:, 4] = has_cb[b, ab][ab_n]
                    mg = torch.ones((ng, 5), dtype=torch.bool, device=dev); mg[:, 4] = has_cb[b, ag][ag_n]
                    pm = (ma[:, :, None, None] & mg[None, None, :, :]).float()

                    diff = pa[:, :, None, None, :] - pg[None, None, :, :, :]
                    d_cur = torch.sqrt(diff.square().sum(dim=-1) + 1e-12)
                    d_ref = torch.sqrt((pa0[:, :, None, None, :] - pg0[None, None, :, :, :]).square().sum(dim=-1) + 1e-12).detach()
                    t_mat = T5.view(1, 5, 1, 5)
                    # Absolute steric relief + strict per-pair non-worsening relative to x0_ref
                    t_eff = torch.minimum(t_mat, d_ref - 0.02)
                    v_abs = (F.relu(t_mat - 0.04 - d_cur).square() * pm).sum() / 10.0
                    v_exc = (F.relu(t_eff - d_cur).square() * pm).sum() / 10.0
                    e_cl = v_abs + 2.0 * v_exc

                    # Smooth BB@3.0 clash relief vs smooth CB@5.5 contact conservation
                    d_bb_cur = d_cur[:, :4, :, :4]
                    d_bb_ref = d_ref[:, :4, :, :4]
                    bb30_cur = torch.sigmoid((3.00 - d_bb_cur) / 0.12).sum()
                    bb30_ref = torch.sigmoid((3.00 - d_bb_ref) / 0.12).sum().detach()
                    relieved_bb = F.relu(bb30_ref - bb30_cur)

                    ab_cb = has_cb[b, ab][ab_n]
                    ag_cb = has_cb[b, ag][ag_n]
                    if ab_cb.any() and ag_cb.any():
                        dcb_c = d_cur[ab_cb, 4][:, ag_cb, 4]
                        dcb_0 = d_ref[ab_cb, 4][:, ag_cb, 4]
                        ncb_c = torch.sigmoid((5.5 - dcb_c) / 0.35).sum()
                        ncb_0 = torch.sigmoid((5.5 - dcb_0) / 0.35).sum().detach()
                        e_con = F.relu((ncb_0 - ncb_c) - (0.12 + 0.25 * relieved_bb)).square()

            # Intra-partner elastic strain conservation (k=8 nearest same-partner CA pairs)
            e_str = c.new_zeros(())
            if int(vm[b].sum().item()) > 8:
                ca_b = c[b, vm[b], 1]
                ca0_b = c0[b, vm[b], 1]
                ct_b = chain_type[b, vm[b]]
                dl_b = d_locus[b, vm[b]]
                d0_m = torch.cdist(ca0_b, ca0_b, compute_mode="donot_use_mm_for_euclid_dist")
                same_m = (ct_b.unsqueeze(1) == ct_b.unsqueeze(0)) & (~torch.eye(ca0_b.shape[0], dtype=torch.bool, device=dev))
                k_loc = min(8, ca0_b.shape[0] - 1)
                nv, ni = torch.topk(-d0_m.masked_fill(~same_m, 1e6), k=k_loc, dim=-1)
                ok = (-nv) < 12.0
                ni = torch.where(ok, ni, 0)
                d_cur_k = torch.sqrt((ca_b.unsqueeze(1) - ca_b[ni]).square().sum(dim=-1) + 1e-12)
                d_ref_k = (-nv).clamp_max(12.0).detach()
                w_sh = (1.0 + 2.0 * (dl_b > 8.0).float()).unsqueeze(-1) * ok.float()
                e_str = (((d_cur_k - d_ref_k).square()) * w_sh).sum() / w_sh.sum().clamp_min(1.0)

            losses.append(2.0 * e_cl + 25.0 * e_cn[b] + 0.6 * e_con - 0.25 * sc_g[b] + 0.30 * e_str)
        return torch.stack(losses)


# ---------------------------------------------------------------------------
# Pillar 4: Bounded Gaussian Impulse Policy Head (GT-GRPO & Trajectory-DPO)
# ---------------------------------------------------------------------------

class GaussianImpulsePolicyHead(nn.Module):
    """Learnable bounded Gaussian exploration stds over rigid, Zone-0, and CDR3 hinge impulses.

    Deterministic mean (zero noise) is always used in eval() mode; stochastic sampling is active ONLY
    during GRPO / Trajectory-DPO training rollouts.
    """

    def __init__(self) -> None:
        super().__init__()
        # [dt_ag(3), om_ag(3)] -> exp(-3.4) ~ 0.033 A / 0.033 rad*0.25
        self.log_std_ag = nn.Parameter(torch.tensor([-3.3, -3.3, -3.3, -4.4, -4.4, -4.4], dtype=torch.float32))
        # Per-role7 [dt_loc(3), dw_loc(3)] -> highest on CDR-H3 (role 1), mild elsewhere
        init_z0 = torch.full((7, 6), -3.8, dtype=torch.float32)
        init_z0[1, :3] = -3.0   # CDR-H3 ~ 0.05 A
        init_z0[1, 3:] = -4.2
        init_z0[2, :3] = -3.4
        init_z0[3, :3] = -3.2
        init_z0[5, :3] = -3.3   # Ag epitope
        self.log_std_z0_role = nn.Parameter(init_z0)

    def get_ag_std(self) -> torch.Tensor:
        """Return bounded exploration standard deviations for the 6D antigen rigid action."""
        return torch.exp(self.log_std_ag.clamp(-5.2, -2.4))

    def get_z0_std(self, role_p: torch.Tensor) -> torch.Tensor:
        """Return per-residue Zone-0 exploration standard deviations indexed by 7-class structural role."""
        # role_p: [B, M] -> [B, M, 6]
        ls = self.log_std_z0_role.clamp(-5.5, -2.4)
        return torch.exp(ls[role_p])

    @staticmethod
    def gaussian_log_prob(x: torch.Tensor, mu: torch.Tensor, std: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compute diagonal Gaussian log-probability summed over all non-batch dimensions."""
        var = (std * std).clamp_min(1e-10)
        lp = -0.5 * (((x - mu).square() / var) + 2.0 * torch.log(std.clamp_min(1e-5)) + math.log(2.0 * math.pi))
        if mask is not None:
            lp = lp * mask.float()
        return lp.sum(dim=tuple(range(1, lp.ndim)))

    @staticmethod
    def gaussian_kl(mu: torch.Tensor, std: torch.Tensor, mu_ref: torch.Tensor, std_ref: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compute exact analytical KL divergence between two diagonal Gaussians."""
        s1 = std.clamp_min(1e-5)
        s0 = std_ref.clamp_min(1e-5)
        kl = torch.log(s0 / s1) + (s1.square() + (mu - mu_ref).square()) / (2.0 * s0.square()) - 0.5
        if mask is not None:
            kl = kl * mask.float()
        return kl.sum(dim=tuple(range(1, kl.ndim)))
