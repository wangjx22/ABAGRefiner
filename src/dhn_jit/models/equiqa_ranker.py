"""EquiQA-Rank: Strictly SE(3)-invariant Equilibrium-Physics & Force-Norm Interface Graph Ranker."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from dhn_jit.geometry.se3 import backbone_frames, build_gt_interface_mask, build_virtual_cb
from dhn_jit.models.equiframe_refiner import EquiFrameBlock, RMSNorm, _dihedral_cos_sin, _rbf


def _compute_local_and_global_physics(
    coords: torch.Tensor,                # [B, N, 4, 3]
    force_feat: torch.Tensor,            # [B, N, 46]
    aatype: torch.Tensor,                # [B, N]
    chain_type: torch.Tensor,            # [B, N]
    cdr_mask: torch.Tensor,              # [B, N]
    valid_mask: torch.Tensor,            # [B, N]
    peptide_bond_mask: Optional[torch.Tensor],
    iface_cutoff: float = 10.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute strictly SE(3)-invariant per-residue geometry+physics [B, N, 67],
    interface mask [B, N], global physics summary [B, 32], and centered coords [B, N, 4, 3].

    Strictly blind to antigen amino-acid identity (uses only Gly/Pro geometric flags and chain/CDR/iface roles).
    """
    B, N, _, _ = coords.shape
    dev = coords.device

    with torch.no_grad():
        coords32 = coords.float()
        ff32 = force_feat.float()
        # Center coordinates per sample for exact numerical stability
        v_f = valid_mask.float().unsqueeze(-1)
        ca_center = (coords32[:, :, 1, :] * v_f).sum(dim=1, keepdim=True) / v_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        x = coords32 - ca_center.unsqueeze(2)

        iface = build_gt_interface_mask(x, chain_type, valid_mask, cutoff=iface_cutoff).bool() & valid_mask

        n_at, ca, c_at = x[:, :, 0], x[:, :, 1], x[:, :, 2]
        cb = build_virtual_cb(x)

        # 1. Backbone dihedrals (6D) & forward/backward C-N peptide bond errors (2D)
        cos_phi = x.new_zeros((B, N))
        sin_phi = x.new_zeros((B, N))
        cos_psi = x.new_zeros((B, N))
        sin_psi = x.new_zeros((B, N))
        cos_omg = x.new_zeros((B, N))
        sin_omg = x.new_zeros((B, N))
        cn_err_fwd = x.new_zeros((B, N))
        cn_err_bwd = x.new_zeros((B, N))
        cn_bond_err = x.new_zeros((B, max(N - 1, 0)))
        pb_valid = x.new_zeros((B, max(N - 1, 0)), dtype=torch.bool)

        if N > 1:
            d_cn = torch.sqrt((c_at[:, :-1] - n_at[:, 1:]).square().sum(dim=-1) + 1e-12)
            if peptide_bond_mask is None:
                pb = valid_mask[:, :-1] & valid_mask[:, 1:] & (d_cn <= 2.5)
            else:
                pb = peptide_bond_mask.bool() & valid_mask[:, :-1] & valid_mask[:, 1:]
            pb_valid = pb
            cn_bond_err = (d_cn - 1.33) * pb.float()
            cn_err_fwd[:, :-1] = cn_bond_err
            cn_err_bwd[:, 1:] = cn_bond_err

            c1, s1 = _dihedral_cos_sin(c_at[:, :-1], n_at[:, 1:], ca[:, 1:], c_at[:, 1:])
            cos_phi[:, 1:] = torch.where(pb, c1, cos_phi[:, 1:])
            sin_phi[:, 1:] = torch.where(pb, s1, sin_phi[:, 1:])
            c2, s2 = _dihedral_cos_sin(n_at[:, :-1], ca[:, :-1], c_at[:, :-1], n_at[:, 1:])
            cos_psi[:, :-1] = torch.where(pb, c2, cos_psi[:, :-1])
            sin_psi[:, :-1] = torch.where(pb, s2, sin_psi[:, :-1])
            c3, s3 = _dihedral_cos_sin(ca[:, :-1], c_at[:, :-1], n_at[:, 1:], ca[:, 1:])
            cos_omg[:, :-1] = torch.where(pb, c3, cos_omg[:, :-1])
            sin_omg[:, :-1] = torch.where(pb, s3, sin_omg[:, :-1])

        u_cb = cb - ca
        u_cb = u_cb / torch.sqrt(u_cb.square().sum(dim=-1, keepdim=True) + 1e-12)
        u_n = n_at - ca
        u_n = u_n / torch.sqrt(u_n.square().sum(dim=-1, keepdim=True) + 1e-12)
        d_nca = torch.sqrt((n_at - ca).square().sum(dim=-1) + 1e-12) - 1.458
        d_cac = torch.sqrt((c_at - ca).square().sum(dim=-1) + 1e-12) - 1.525
        dot_cbn = (u_cb * u_n).sum(dim=-1)

        # Inter-chain & intra-chain packing densities
        d_cb = torch.cdist(cb, cb, compute_mode="donot_use_mm_for_euclid_dist")
        d_ca = torch.cdist(ca, ca, compute_mode="donot_use_mm_for_euclid_dist")
        inter_p = chain_type.unsqueeze(2) != chain_type.unsqueeze(1)
        same_p = chain_type.unsqueeze(2) == chain_type.unsqueeze(1)
        vp = valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1)
        min_inter_cb = d_cb.masked_fill(~(vp & inter_p), 1e6).amin(dim=-1)

        intra_cnt = (torch.sigmoid(10.0 - d_ca) * (vp & same_p).float()).sum(dim=-1) / 20.0
        inter_5 = (torch.sigmoid(5.5 - d_cb) * (vp & inter_p).float()).sum(dim=-1) / 5.0
        inter_8 = (torch.sigmoid(8.0 - d_cb) * (vp & inter_p).float()).sum(dim=-1) / 10.0
        inter_12 = (torch.sigmoid(12.0 - d_cb) * (vp & inter_p).float()).sum(dim=-1) / 20.0

        # 2. Extract SE(3)-invariant equilibrium force & scalar features from force_feat [B, N, 46]
        scalars = ff32[..., 0:6]  # lp_cpx, lp_mono, dlb, ent_cpx, ent_mono, dent
        f_cpx4 = ff32[..., 6:18].reshape(B, N, 4, 3)
        f_dlb4 = ff32[..., 18:30].reshape(B, N, 4, 3)
        f_cl4 = ff32[..., 30:42].reshape(B, N, 4, 3)
        cl_stats = ff32[..., 42:46]  # clash5_res, bb30_res, ca36_res, cb36_res

        def _n4(f: torch.Tensor) -> torch.Tensor:
            return torch.sqrt(f.square().sum(dim=-1) + 1e-12)  # [B, N, 4]

        fcpx_n4 = _n4(f_cpx4)
        fdlb_n4 = _n4(f_dlb4)
        fcl_ca = f_cl4[:, :, 1, :]
        fcl_n1 = torch.sqrt(fcl_ca.square().sum(dim=-1, keepdim=True) + 1e-12)

        cos_cpx_dlb = (f_cpx4[:, :, 1, :] * f_dlb4[:, :, 1, :]).sum(dim=-1, keepdim=True) / (
            fcpx_n4[:, :, 1:2].clamp_min(1e-4) * fdlb_n4[:, :, 1:2].clamp_min(1e-4)
        )
        cos_cpx_cl = (f_cpx4[:, :, 1, :] * fcl_ca).sum(dim=-1, keepdim=True) / (
            fcpx_n4[:, :, 1:2].clamp_min(1e-4) * fcl_n1.clamp_min(1e-4)
        )

        # Role / minimal geometric AA flags (no antigen AA identity)
        is_ab = (chain_type == 0).float()
        is_ag = (chain_type == 1).float()
        is_gly = (aatype == 5).float()
        is_pro = (aatype == 12).float()

        # Per-residue invariant tensor:
        # 6 scalars + 4 log1p(fcpx) + 3 asinh(fcpx_ca) + 4 log1p(fdlb) + 3 asinh(fdlb_ca)
        # + 1 log1p(fcl_ca) + 3 asinh(fcl_ca) + 2 cos + 4 log1p(clash)
        # + 15 local geom + 16 min_inter_cb RBF + 6 flags = 67 dims
        per_res_inv = torch.cat([
            scalars,
            torch.log1p(fcpx_n4),
            torch.asinh(f_cpx4[:, :, 1, :]),
            torch.log1p(fdlb_n4),
            torch.asinh(f_dlb4[:, :, 1, :]),
            torch.log1p(fcl_n1),
            torch.asinh(fcl_ca),
            cos_cpx_dlb,
            cos_cpx_cl,
            torch.log1p(cl_stats.clamp_min(0.0)),
            torch.stack([
                cos_phi, sin_phi, cos_psi, sin_psi, cos_omg, sin_omg,
                cn_err_fwd, cn_err_bwd, d_nca, d_cac, dot_cbn,
                intra_cnt, inter_5, inter_8, inter_12,
            ], dim=-1),
            _rbf(min_inter_cb.clamp_max(20.0), 2.0, 18.0, 16),
            torch.stack([
                is_ab, is_ag, cdr_mask.float(), iface.float(), is_gly, is_pro,
            ], dim=-1),
        ], dim=-1) * valid_mask.unsqueeze(-1).float()

        # 3. Complex-level 32D universal physics summary vector
        std_aa = (aatype < 20) & valid_mask
        if_std = iface & std_aa
        ab_if = if_std & (chain_type == 0)
        ag_if = if_std & (chain_type == 1)

        def _masked_mean_std(t: torch.Tensor, m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            mf = m.float()
            den = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
            mu = (t * mf).sum(dim=1, keepdim=True) / den
            var = ((t - mu).square() * mf).sum(dim=1, keepdim=True) / den
            has = (m.sum(dim=1, keepdim=True) > 0).float()
            return mu.squeeze(1) * has.squeeze(1), torch.sqrt(var.clamp_min(0.0) + 1e-8).squeeze(1) * has.squeeze(1)

        fcpx_mag = torch.log1p(fcpx_n4[:, :, 1])
        fdlb_mag = torch.log1p(fdlb_n4[:, :, 1])

        if_feats = []
        for t in (scalars[..., 0], scalars[..., 1], scalars[..., 2], fcpx_mag, fdlb_mag):
            mu, sd = _masked_mean_std(t, if_std)
            if_feats.extend([mu, sd])

        all_feats = []
        for t in (scalars[..., 0], fcpx_mag):
            mu, sd = _masked_mean_std(t, std_aa)
            all_feats.extend([mu, sd])

        # C-N RMSE & mean abs error
        pb_f = pb_valid.float()
        cn_rmse = torch.sqrt((cn_bond_err.square() * pb_f).sum(dim=1) / pb_f.sum(dim=1).clamp_min(1.0) + 1e-12)
        cn_mae = (cn_bond_err.abs() * pb_f).sum(dim=1) / pb_f.sum(dim=1).clamp_min(1.0)

        chain_if_feats = []
        for m in (ab_if, ag_if):
            for t in (scalars[..., 0], scalars[..., 2], fcpx_mag, fdlb_mag):
                mu, _ = _masked_mean_std(t, m)
                chain_if_feats.append(mu)

        # Pairwise inter-chain CB counts & clash totals (divide BB/CA/CB residue sums by 2 since summed on both chains)
        ab_ag_vp = vp & (chain_type.unsqueeze(2) == 0) & (chain_type.unsqueeze(1) == 1)
        n_5a = ((d_cb < 5.5) & ab_ag_vp).float().sum(dim=(1, 2))
        n_8a = ((d_cb < 8.0) & ab_ag_vp).float().sum(dim=(1, 2))

        tot_clash5 = (cl_stats[..., 0] * valid_mask.float()).sum(dim=1) * 0.5
        tot_bb30 = (cl_stats[..., 1] * valid_mask.float()).sum(dim=1) * 0.5
        tot_ca36 = (cl_stats[..., 2] * valid_mask.float()).sum(dim=1) * 0.5
        tot_cb36 = (cl_stats[..., 3] * valid_mask.float()).sum(dim=1) * 0.5
        n_if_cnt = iface.float().sum(dim=1)

        g_phys = torch.stack(
            if_feats
            + all_feats
            + [cn_rmse, cn_mae]
            + chain_if_feats
            + [
                torch.log1p(tot_bb30.clamp_min(0.0)),
                torch.log1p(tot_ca36.clamp_min(0.0)),
                torch.log1p(tot_cb36.clamp_min(0.0)),
                torch.log1p(tot_clash5.clamp_min(0.0)),
                torch.log1p(n_if_cnt),
                torch.log1p(n_5a),
                torch.log1p(n_8a),
                (tot_bb30 / n_if_cnt.clamp_min(1.0)),
            ],
            dim=-1,
        )  # 10 + 4 + 2 + 8 + 8 = 32 dims

    return per_res_inv, iface, g_phys, x


class EquiQARanker(nn.Module):
    """Track 1 (`EquiQA-Rank`): Strictly SE(3)-invariant Pocket-Scoped Decoy Quality Ranker & Q_theta Scorer.

    Architecture (QA-B locked config: hidden=96, depth=3, 432.3K params):
      - Node invariants (67D): force magnitudes/angles, backbone geometry, min_inter_cb RBF, role flags.
      - Optional regularized structural prior (`use_mpnn_hv=True`): frozen LayerNormed ProteinMPNN `h_V`
        passed through a high-dropout (0.35), narrow 128D -> 16D bottleneck to curb sequence overfitting.
      - Pocket graph (`16.0 A`, M<=256, k_intra=16, k_inter=20): 3-layer `EquiFrameBlock` message passing.
      - Readout: 4-region attention pooling (Ab iface, Ag iface, full iface, pocket) + 32D global summary.
    """

    def __init__(
        self,
        hidden_size: int = 96,
        depth: int = 3,
        num_heads: int = 4,
        edge_dim: int = 32,
        mlp_ratio: float = 2.0,
        k_intra: int = 16,
        k_inter: int = 20,
        pocket_cutoff: float = 16.0,
        pocket_max_nodes: int = 256,
        iface_cutoff: float = 10.0,
        attn_drop: float = 0.10,
        drop: float = 0.20,
        drop_path: float = 0.10,
        use_mpnn_hv: bool = False,
        mpnn_hv_dim: int = 128,
        mpnn_hv_bottleneck: int = 16,
        mpnn_hv_drop: float = 0.35,
        use_set_rank: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.k_intra = int(k_intra)
        self.k_inter = int(k_inter)
        self.pocket_cutoff = float(pocket_cutoff)
        self.pocket_max_nodes = int(pocket_max_nodes)
        self.iface_cutoff = float(iface_cutoff)
        self.use_mpnn_hv = bool(use_mpnn_hv)
        self.use_set_rank = bool(use_set_rank)

        self.node_in = nn.Sequential(
            nn.Linear(67, hidden_size),
            RMSNorm(hidden_size),
            nn.SiLU(),
            nn.Dropout(drop),
        )

        if self.use_mpnn_hv:
            self.hv_proj = nn.Sequential(
                nn.Linear(mpnn_hv_dim, mpnn_hv_bottleneck),
                nn.LayerNorm(mpnn_hv_bottleneck),
                nn.SiLU(),
                nn.Dropout(mpnn_hv_drop),
                nn.Linear(mpnn_hv_bottleneck, hidden_size),
            )
            nn.init.normal_(self.hv_proj[-1].weight, std=0.02)
            nn.init.zeros_(self.hv_proj[-1].bias)
        else:
            self.hv_proj = None

        self.edge_in = nn.Sequential(
            nn.Linear(129, 64),
            nn.SiLU(),
            nn.Linear(64, edge_dim),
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

        self.norm_out = RMSNorm(hidden_size)
        # 4 multi-region attention pooling heads: Ab iface, Ag iface, full iface, full pocket
        self.pool_attn = nn.Linear(hidden_size, 4)
        self.g_proj = nn.Sequential(
            nn.Linear(32, hidden_size),
            RMSNorm(hidden_size),
            nn.SiLU(),
            nn.Dropout(drop),
        )

        d_rep = 5 * hidden_size  # 4 pooled regions + g_proj
        if self.use_set_rank:
            # Permutation-equivariant cross-decoy comparison over (G, K) candidates
            self.set_in = nn.Sequential(
                nn.Linear(2 * d_rep, hidden_size),
                RMSNorm(hidden_size),
                nn.SiLU(),
            )
            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=4,
                dim_feedforward=2 * hidden_size,
                dropout=drop,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.set_encoder = nn.TransformerEncoder(enc_layer, num_layers=1)
            head_in = d_rep + hidden_size
        else:
            self.set_in = None
            self.set_encoder = None
            head_in = d_rep

        self.score_head = nn.Sequential(
            nn.Linear(head_in, hidden_size),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(hidden_size, 1),
        )
        self.aux_head = nn.Sequential(
            nn.Linear(head_in, hidden_size),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(hidden_size, 2),  # pred_dockq_f1, pred_irmsd
        )

    @torch.no_grad()
    def _select_pocket_and_edges(
        self,
        x: torch.Tensor,               # [B, N, 4, 3]
        chain_type: torch.Tensor,      # [B, N]
        iface: torch.Tensor,           # [B, N]
        valid_mask: torch.Tensor,      # [B, N]
        peptide_bond_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, _, _ = x.shape
        dev = x.device
        cb = build_virtual_cb(x)
        d_cb = torch.cdist(cb, cb, compute_mode="donot_use_mm_for_euclid_dist")
        inter = chain_type.unsqueeze(2) != chain_type.unsqueeze(1)
        vp = valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1) & inter
        min_inter_cb = d_cb.masked_fill(~vp, 1e6).amin(dim=-1)

        pkt_lists = []
        for b in range(B):
            vb = valid_mask[b]
            sel = vb & (iface[b] | (min_inter_cb[b] < self.pocket_cutoff))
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
                rank_sc = torch.where(iface[b, nz], 0.0, 1000.0) + min_inter_cb[b, nz]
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

        b_idx = torch.arange(B, device=dev).unsqueeze(1)
        coords_pkt = x[b_idx, idx_pkt]
        ct_pkt = chain_type[b_idx, idx_pkt]
        R_pkt, t_pkt = backbone_frames(coords_pkt)
        cb_pkt = build_virtual_cb(coords_pkt)
        atoms5 = torch.cat([coords_pkt, cb_pkt.unsqueeze(-2)], dim=-2)

        d_ca = torch.cdist(t_pkt, t_pkt, compute_mode="donot_use_mm_for_euclid_dist")
        eye = torch.eye(M, dtype=torch.bool, device=dev).unsqueeze(0)
        vp_p = val_pkt.unsqueeze(2) & val_pkt.unsqueeze(1)
        same = vp_p & (ct_pkt.unsqueeze(2) == ct_pkt.unsqueeze(1)) & (~eye)
        diff = vp_p & (ct_pkt.unsqueeze(2) != ct_pkt.unsqueeze(1))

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

        bi2 = torch.arange(B, device=dev)[:, None, None]
        aj = atoms5[bi2, nbr_idx]
        ai = atoms5.unsqueeze(2)
        Rj = R_pkt[bi2, nbr_idx]
        tj = t_pkt[bi2, nbr_idx]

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

        sep = (idx_pkt[bi2, nbr_idx] - idx_pkt.unsqueeze(2)).float()
        is_inter_f = nbr_inter.float().unsqueeze(-1)
        is_pep_step = ((~nbr_inter) & nbr_valid & (sep.abs() == 1.0))
        if peptide_bond_mask is not None and peptide_bond_mask.shape[1] > 0:
            min_orig = torch.minimum(idx_pkt.unsqueeze(2), idx_pkt[bi2, nbr_idx]).clamp_max(peptide_bond_mask.shape[1] - 1)
            is_pep_step = is_pep_step & peptide_bond_mask[bi2, min_orig].bool()
        is_pep_f = is_pep_step.float().unsqueeze(-1)

        sep_clip = (sep.clamp(-32.0, 32.0) / 32.0).unsqueeze(-1) * (~nbr_inter).float().unsqueeze(-1)
        sep_mag = torch.log1p(sep.abs()).clamp_max(4.5)
        sep_rbf = _rbf(sep_mag, 0.0, 4.5, 15) * (~nbr_inter).float().unsqueeze(-1)

        edge_raw = torch.cat([rbf6, dir_i, dir_j, R_rel, is_inter_f, is_pep_f, sep_clip, sep_rbf], dim=-1)
        edge_raw = edge_raw * nbr_valid.unsqueeze(-1).float()
        return idx_pkt, val_pkt, edge_raw, nbr_idx, nbr_valid, R_pkt, t_pkt

    def forward(
        self,
        coords: torch.Tensor,
        force_feat: torch.Tensor,
        aatype: torch.Tensor,
        chain_type: torch.Tensor,
        cdr_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        peptide_bond_mask: Optional[torch.Tensor] = None,
        mpnn_hv: Optional[torch.Tensor] = None,
        group_shape: Optional[Tuple[int, int]] = None,  # (n_complexes, k_per_complex) for QA-C set mode
    ) -> Dict[str, torch.Tensor]:
        """Compute SE(3)-invariant decoy quality scores (`score`, `pred_dockq_f1`, `pred_irmsd`)."""
        per_res_inv, iface, g_phys, x = _compute_local_and_global_physics(
            coords=coords,
            force_feat=force_feat,
            aatype=aatype,
            chain_type=chain_type,
            cdr_mask=cdr_mask,
            valid_mask=valid_mask,
            peptide_bond_mask=peptide_bond_mask,
            iface_cutoff=self.iface_cutoff,
        )
        idx_pkt, val_pkt, edge_raw, nbr_idx, nbr_valid, R_pkt, t_pkt = self._select_pocket_and_edges(
            x=x,
            chain_type=chain_type,
            iface=iface,
            valid_mask=valid_mask,
            peptide_bond_mask=peptide_bond_mask,
        )

        B, M = idx_pkt.shape
        b_idx = torch.arange(B, device=x.device).unsqueeze(1)
        node_inv_pkt = per_res_inv[b_idx, idx_pkt]
        h = self.node_in(node_inv_pkt)
        if self.hv_proj is not None and mpnn_hv is not None:
            hv_pkt = mpnn_hv[b_idx, idx_pkt].float()
            h = h + self.hv_proj(hv_pkt)

        e = self.edge_in(edge_raw)
        for blk in self.blocks:
            h, e = blk(h=h, e=e, nbr_idx=nbr_idx, nbr_valid=nbr_valid, val_pkt=val_pkt, R_pkt=R_pkt, t_pkt=t_pkt)

        h = self.norm_out(h)
        if_pkt = iface[b_idx, idx_pkt] & val_pkt
        ct_pkt = chain_type[b_idx, idx_pkt]
        region_masks = torch.stack([
            if_pkt & (ct_pkt == 0),
            if_pkt & (ct_pkt == 1),
            if_pkt,
            val_pkt,
        ], dim=-1)  # [B, M, 4]

        logits = self.pool_attn(h).masked_fill(~region_masks, -1e9)  # [B, M, 4]
        has_reg = region_masks.any(dim=1, keepdim=True)  # [B, 1, 4]
        w = torch.softmax(logits, dim=1) * has_reg.float()
        pooled = torch.einsum("bmk,bmd->bkd", w, h).reshape(B, 4 * self.hidden_size)
        rep = torch.cat([pooled, self.g_proj(g_phys)], dim=-1)  # [B, d_rep]

        if self.use_set_rank and self.set_encoder is not None:
            if group_shape is None:
                G, K = B, 1
            else:
                G, K = group_shape
                assert G * K == B
            rep_gk = rep.view(G, K, -1)
            if K > 1:
                mu_k = rep_gk.mean(dim=1, keepdim=True)
                sd_k = rep_gk.std(dim=1, unbiased=False, keepdim=True) + 1e-4
                z_k = (rep_gk - mu_k) / sd_k
            else:
                z_k = torch.zeros_like(rep_gk)
            set_in = self.set_in(torch.cat([rep_gk, z_k], dim=-1))
            set_out = self.set_encoder(set_in).reshape(B, -1)
            feat_fin = torch.cat([rep, set_out], dim=-1)
        else:
            feat_fin = rep

        score = self.score_head(feat_fin).squeeze(-1)
        aux = self.aux_head(feat_fin)
        return {
            "score": score,
            "pred_dockq_f1": aux[:, 0],
            "pred_irmsd": aux[:, 1],
        }
