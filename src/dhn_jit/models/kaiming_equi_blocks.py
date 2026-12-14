"""Kaiming-Style Residual Identity Conditioning & Sparse Pair-Triangle Refiner (`KaimingEquiRefiner`).

Designed from first principles for controlled ablation over `AllostericEquiRefiner` (`FR-E9`):
  1. **DiT-style `AdaLN-Zero` Modality/Energy Conditioning**:
     - Computes a strictly label-free, $SE(3)$-invariant, batch-independent conditioning vector `c_glob`
       per recycle from observable complex geometry & physical state:
         * Antibody modality (`has_vl` = Fab vs `1 - has_vl` = VHH)
         * Normalized `CDR-H3` length & VHH × `CDR-H3` interaction
         * Initial cross-chain steric clash energy (`log1p(c5)`) & backbone clashes (`log1p(bb30)`)
         * Initial interface contact density (`<= 8 A` and `<= 12 A`) & interface MPNN `delta_logp_bind`
         * Normalized recycle progress `t / T`
     - Modulates each `EquiFrameBlock`'s residual node/edge representations, Stage-1/Stage-2 trust gates,
       step scales, and per-role7 elastic compliance using **strictly zero-initialized output projections**
       so step 0 is an **exact mathematical identity** (`0.0 A` drift) over warm-started `FR-E9`.

  2. **Sparse Local Zone-0 Interface Pair-Triangle Update (`K <= 32`)**:
     - Selects the top-K (`K <= 32`) interface core residues per complex (prioritizing `CDR-H3`, `CDR-L3`,
       antigen epitope, and closest cross-chain virtual-CB contacts).
     - Runs outgoing + incoming triangle multiplicative updates on the `K x K` $SE(3)$-invariant pair
       representation to tighten multi-body `CDR-H3` <-> epitope geometric consistency.
     - Feeds back BOTH a zero-initialized pair-biased node residual into Zone-0 `h` AND a zero-initialized
       $SE(3)$-equivariant cross-chain radial force residual into Stage-2 `f_drive_w` (prior to `_SENMSolver`
       and peptide closure so covalent geometry `|Δd_CN| <= 0.002 A` is strictly preserved).

Zero-leakage guarantee:
  - Preserves the exact `AllostericEquiRefiner.forward(...)` signature and output keys.
  - Zero `gt` / `gt_mask` arguments anywhere in the module.
  - Strictly $SE(3)$-equivariant and `B=2 vs B=1` batch-parity exact.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from dhn_jit.geometry.se3 import build_virtual_cb, _so3_exp_batch
from dhn_jit.models.allosteric_equi_refiner import (
    AllostericEquiRefiner,
    compute_post_rigid_clash_local,
    infer_subchains_and_roles,
)
from dhn_jit.models.equiframe_refiner import RMSNorm, _rbf, _safe_norm_vec


def compute_observable_condition_vector(
    meta: Dict[str, torch.Tensor],
    ff_cur: torch.Tensor,
    valid_mask: torch.Tensor,
    rec: int,
    num_recycles: int,
) -> torch.Tensor:
    """Compute strictly label-free, $SE(3)$-invariant, per-sample conditioning vector `[B, 10]`."""
    B = valid_mask.shape[0]
    dev = valid_mask.device
    vf = valid_mask.float()
    ff32 = ff_cur.float()

    has_vl = meta["has_vl"].float()                                                   # [B, 1] 1=Fab, 0=VHH
    is_vhh = 1.0 - has_vl                                                             # [B, 1]
    cdrh3_len = (((meta["role7"] == 1) & valid_mask).float().sum(dim=1, keepdim=True) / 16.0).clamp(0.0, 2.5)
    c5_tot = (ff32[..., 42] * vf).sum(dim=1, keepdim=True) * 0.5
    bb30_tot = (ff32[..., 43] * vf).sum(dim=1, keepdim=True) * 0.5
    log_c5 = torch.log1p(c5_tot.clamp_min(0.0))
    log_bb30 = torch.log1p(bb30_tot.clamp_min(0.0))

    d_icb = meta["d_inter_cb"].float()
    n_if8 = ((d_icb <= 8.0) & valid_mask).float().sum(dim=1, keepdim=True)
    n_if12 = ((d_icb <= 12.0) & valid_mask).float().sum(dim=1, keepdim=True)
    log_if8 = torch.log1p(n_if8 / 20.0)
    log_if12 = torch.log1p(n_if12 / 40.0)

    if10_m = ((d_icb <= 10.0) & valid_mask).float()
    dlb_if = ((ff32[..., 2] * if10_m).sum(dim=1, keepdim=True) / if10_m.sum(dim=1, keepdim=True).clamp_min(1.0)).clamp(-5.0, 5.0)

    t_val = float(rec) / float(max(1, num_recycles - 1)) if num_recycles > 1 else 0.0
    t_frac = torch.full((B, 1), t_val, dtype=torch.float32, device=dev)
    vhh_h3 = is_vhh * cdrh3_len

    return torch.cat([
        has_vl, is_vhh, cdrh3_len, log_c5, log_bb30,
        log_if8, log_if12, dlb_if, t_frac, vhh_h3,
    ], dim=-1)


class AdaLNCondEncoder(nn.Module):
    """Encodes the 10D observable modality/energy/recycle vector into a shared conditioning embedding."""

    def __init__(self, in_dim: int = 10, cond_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, cond_dim),
            RMSNorm(cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )

    def forward(self, c_glob: torch.Tensor) -> torch.Tensor:
        """Encode 10D global SE(3)-invariant complex observables into a conditioning embedding."""
        return self.net(c_glob.float())


class AdaLNBlockModulator(nn.Module):
    """Per-block DiT-style `AdaLN-Zero` residual modulator for Zone-0 nodes `h` and edges `e`."""

    def __init__(self, hidden_size: int, edge_dim: int, cond_dim: int = 64) -> None:
        super().__init__()
        self.role_emb = nn.Embedding(7, 16)
        self.h_norm = RMSNorm(hidden_size)
        self.e_norm = RMSNorm(edge_dim)
        self.to_h = nn.Linear(cond_dim + 16, 2 * hidden_size)
        self.to_e = nn.Linear(cond_dim, edge_dim)
        # Strict AdaLN-Zero initialization: exact identity at step 0!
        nn.init.zeros_(self.to_h.weight)
        nn.init.zeros_(self.to_h.bias)
        nn.init.zeros_(self.to_e.weight)
        nn.init.zeros_(self.to_e.bias)

    def forward(
        self,
        h: torch.Tensor,          # [B, M, D]
        e: torch.Tensor,          # [B, M, K, De]
        c_emb: torch.Tensor,      # [B, C]
        r7_pkt: torch.Tensor,     # [B, M]
        val_z0: torch.Tensor,     # [B, M]
        nbr_valid: torch.Tensor,  # [B, M, K]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply zero-initialized post-block AdaLN residual modulation to Zone-0 node and edge states."""
        B, M, _ = h.shape
        c_res = torch.cat([c_emb.unsqueeze(1).expand(B, M, -1), self.role_emb(r7_pkt.clamp(0, 6))], dim=-1)
        scale_h, shift_h = self.to_h(c_res).chunk(2, dim=-1)
        scale_h = torch.tanh(scale_h)
        h_out = (h + self.h_norm(h) * scale_h + shift_h) * val_z0.unsqueeze(-1).to(h.dtype)

        scale_e = torch.tanh(self.to_e(c_emb)).view(B, 1, 1, -1)
        e_out = (e + self.e_norm(e) * scale_e) * nbr_valid.unsqueeze(-1).to(e.dtype)
        return h_out, e_out


class SparseInterfacePairTriangle(nn.Module):
    """Sparse local Zone-0 Pair-Triangle update on the top-K (`K <= 32`) interface core residues.

    Strictly $SE(3)$-invariant pair representation with outgoing+incoming triangle multiplication,
    producing:
      1. Zero-initialized pair-biased node residual `dh_z0 [B, M, D]`
      2. Zero-initialized $SE(3)$-equivariant cross-chain radial force residual `df_tri_w [B, N, 3]`
    """

    def __init__(
        self,
        hidden_size: int = 128,
        cond_dim: int = 64,
        top_k: int = 32,
        pair_dim: int = 32,
        num_heads: int = 4,
        sym_tri_force: bool = False,
    ) -> None:
        super().__init__()
        assert hidden_size % num_heads == 0
        self.hidden_size = int(hidden_size)
        self.top_k = int(top_k)
        self.pair_dim = int(pair_dim)
        self.num_heads = int(num_heads)
        self.head_dim = hidden_size // num_heads
        self.sym_tri_force = bool(sym_tri_force)

        self.norm_h = RMSNorm(hidden_size)
        self.left_proj = nn.Linear(hidden_size, pair_dim, bias=False)
        self.right_proj = nn.Linear(hidden_size, pair_dim, bias=False)
        # Geo invariants: d_ca RBF(8) + d_cb RBF(8) + diag(R_i^T R_j)(3) + is_inter(1) + any_h3(1) = 21D
        self.geo_proj = nn.Sequential(nn.Linear(21, pair_dim), nn.SiLU(), nn.Linear(pair_dim, pair_dim))
        self.cond_to_z = nn.Linear(cond_dim, pair_dim)

        # Outgoing + Incoming triangle multiplicative update
        self.norm_z = RMSNorm(pair_dim)
        self.out_a = nn.Linear(pair_dim, pair_dim, bias=False)
        self.out_ga = nn.Linear(pair_dim, pair_dim)
        self.out_b = nn.Linear(pair_dim, pair_dim, bias=False)
        self.out_gb = nn.Linear(pair_dim, pair_dim)

        self.in_a = nn.Linear(pair_dim, pair_dim, bias=False)
        self.in_ga = nn.Linear(pair_dim, pair_dim)
        self.in_b = nn.Linear(pair_dim, pair_dim, bias=False)
        self.in_gb = nn.Linear(pair_dim, pair_dim)

        self.norm_tri = RMSNorm(pair_dim)
        self.tri_out_proj = nn.Linear(pair_dim, pair_dim)
        self.tri_gate = nn.Linear(pair_dim, pair_dim)

        # Pair-biased multi-head node attention + zero-init output projection
        self.norm_z_post = RMSNorm(pair_dim)
        self.attn_qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.pair_to_bias = nn.Linear(pair_dim, num_heads, bias=False)
        self.pair_to_val = nn.Linear(pair_dim, pair_dim)
        self.node_out_zero = nn.Linear(hidden_size + pair_dim, hidden_size)
        nn.init.zeros_(self.node_out_zero.weight)
        nn.init.zeros_(self.node_out_zero.bias)

        # Zero-init $SE(3)$-invariant scalar edge weight -> equivariant unit-vector force residual
        self.pair_force_zero = nn.Linear(pair_dim, 1)
        nn.init.zeros_(self.pair_force_zero.weight)
        nn.init.zeros_(self.pair_force_zero.bias)

    def forward(
        self,
        h: torch.Tensor,              # [B, M, D]
        c_emb: Optional[torch.Tensor],# [B, C] or None
        coords_z0: torch.Tensor,      # [B, M, 4, 3]
        R_pkt: torch.Tensor,          # [B, M, 3, 3]
        t_pkt: torch.Tensor,          # [B, M, 3]
        d_inter_cb_z0: torch.Tensor,  # [B, M]
        ct_pkt: torch.Tensor,         # [B, M]
        r7_pkt: torch.Tensor,         # [B, M]
        val_z0: torch.Tensor,         # [B, M]
        idx_z0: torch.Tensor,         # [B, M]
        num_full_res: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Top-K interface pair-triangle node residuals and SE(3)-equivariant radial force residuals."""
        B, M, D = h.shape
        dev = h.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            # 1. Deterministic, $SE(3)$-invariant, batch-independent top-K core selection
            with torch.no_grad():
                pri = d_inter_cb_z0.float().clone()
                pri = pri - torch.where(r7_pkt == 1, pri.new_tensor(4.0), pri.new_zeros(()))
                pri = pri - torch.where((r7_pkt == 3) | (r7_pkt == 5), pri.new_tensor(2.0), pri.new_zeros(()))
                pri = pri.masked_fill(~val_z0, 1e6)
                k_sel = min(self.top_k, M)
                _, tri_pos = torch.topk(pri, k=k_sel, dim=-1, largest=False)
                tri_pos, _ = torch.sort(tri_pos, dim=-1)

            b1 = torch.arange(B, device=dev).unsqueeze(1)
            tri_val = val_z0[b1, tri_pos]                                   # [B, K]
            pair_m = tri_val.unsqueeze(2) & tri_val.unsqueeze(1)            # [B, K, K]
            pair_m_f = pair_m.float().unsqueeze(-1)                         # [B, K, K, 1]
            k_valid_sqrt = tri_val.float().sum(dim=-1).clamp_min(1.0).sqrt().view(B, 1, 1, 1)

            h_k = self.norm_h(h.float()[b1, tri_pos])                       # [B, K, D]
            t_k = t_pkt.float()[b1, tri_pos]                                # [B, K, 3]
            R_k = R_pkt.float()[b1, tri_pos]                                # [B, K, 3, 3]
            cb_k = build_virtual_cb(coords_z0.float()[b1, tri_pos])         # [B, K, 3]
            ct_k = ct_pkt[b1, tri_pos]                                      # [B, K]
            r7_k = r7_pkt[b1, tri_pos]                                      # [B, K]

            # 2. Strictly $SE(3)$-invariant pair geometry
            diff_ca = t_k.unsqueeze(1) - t_k.unsqueeze(2)                   # [B, K, K, 3] (t_j - t_i)
            d_ca = torch.sqrt(diff_ca.square().sum(dim=-1) + 1e-12)         # [B, K, K]
            d_cb = torch.sqrt((cb_k.unsqueeze(1) - cb_k.unsqueeze(2)).square().sum(dim=-1) + 1e-12)
            # Exact $SO(3)$-invariant diagonal of R_i^T R_j: dot products of corresponding local axes
            R_rel_diag = torch.einsum("bixa,bjxa->bija", R_k, R_k)          # [B, K, K, 3]
            is_inter = (ct_k.unsqueeze(2) != ct_k.unsqueeze(1))             # [B, K, K]
            any_h3 = ((r7_k == 1).unsqueeze(2) | (r7_k == 1).unsqueeze(1))  # [B, K, K]

            geo_feat = torch.cat([
                _rbf(d_ca.clamp_max(18.0), 2.0, 18.0, 8),
                _rbf(d_cb.clamp_max(18.0), 2.0, 18.0, 8),
                R_rel_diag,
                is_inter.float().unsqueeze(-1),
                any_h3.float().unsqueeze(-1),
            ], dim=-1)

            z = self.left_proj(h_k).unsqueeze(2) + self.right_proj(h_k).unsqueeze(1) + self.geo_proj(geo_feat)
            if c_emb is not None:
                z = z + self.cond_to_z(c_emb.float()).view(B, 1, 1, self.pair_dim)
            z = z * pair_m_f

            # 3. Outgoing + Incoming Triangle Multiplicative Update
            zn = self.norm_z(z)
            a_out = torch.sigmoid(self.out_ga(zn)) * self.out_a(zn) * pair_m_f
            b_out = torch.sigmoid(self.out_gb(zn)) * self.out_b(zn) * pair_m_f
            t_out = torch.einsum("bikd,bjkd->bijd", a_out, b_out) / k_valid_sqrt

            a_in = torch.sigmoid(self.in_ga(zn)) * self.in_a(zn) * pair_m_f
            b_in = torch.sigmoid(self.in_gb(zn)) * self.in_b(zn) * pair_m_f
            t_in = torch.einsum("bkid,bkjd->bijd", a_in, b_in) / k_valid_sqrt

            z = (z + torch.sigmoid(self.tri_gate(zn)) * self.tri_out_proj(self.norm_tri(t_out + t_in))) * pair_m_f
            z_post = self.norm_z_post(z) * pair_m_f

            # 4. Pair-biased attention node residual (zero-initialized -> exact identity at step 0!)
            H, Dh = self.num_heads, self.head_dim
            q, k, v = self.attn_qkv(h_k).chunk(3, dim=-1)
            q = q.view(B, k_sel, H, Dh)
            k = k.view(B, k_sel, H, Dh)
            v = v.view(B, k_sel, H, Dh)
            logits = torch.einsum("bihd,bjhd->bijh", q, k) / math.sqrt(Dh) + self.pair_to_bias(z_post)
            logits = logits.masked_fill(~tri_val[:, None, :, None], -1e9)
            attn = torch.softmax(logits, dim=2) * tri_val[:, :, None, None].float()
            out_h = torch.einsum("bijh,bjhd->bihd", attn, v).reshape(B, k_sel, D)
            attn_mean = attn.mean(dim=-1, keepdim=True)                     # [B, K, K, 1]
            out_p = (attn_mean * self.pair_to_val(z_post)).sum(dim=2)       # [B, K, Dp]
            dh_k = self.node_out_zero(torch.cat([out_h, out_p], dim=-1)) * tri_val.unsqueeze(-1).float()

            h_out = h.float().scatter_add(1, tri_pos.unsqueeze(-1).expand_as(dh_k), dh_k)
            h_out = h_out * val_z0.unsqueeze(-1).float()

            # 5. $SE(3)$-equivariant cross-chain radial force residual (zero-initialized!)
            inter_near = pair_m & is_inter & (d_ca < 14.0)
            u_ij = diff_ca / torch.sqrt(diff_ca.square().sum(dim=-1, keepdim=True) + 1e-8)
            if self.sym_tri_force:
                z_sym = 0.5 * (z_post + z_post.transpose(1, 2))
                w_rad = 0.25 * torch.tanh(self.pair_force_zero(z_sym)) * inter_near.float().unsqueeze(-1)
                deg_i = inter_near.float().sum(dim=2).clamp_min(1.0)
                deg_sym = torch.sqrt(deg_i.unsqueeze(2) * deg_i.unsqueeze(1)).unsqueeze(-1)
                df_k_w = ((w_rad / deg_sym) * u_ij).sum(dim=2) * tri_val.unsqueeze(-1).float()
            else:
                w_rad = 0.25 * torch.tanh(self.pair_force_zero(z_post)) * inter_near.float().unsqueeze(-1)
                n_inter_sqrt = inter_near.float().sum(dim=-1, keepdim=True).clamp_min(1.0).sqrt()
                df_k_w = ((w_rad * u_ij).sum(dim=2) / n_inter_sqrt) * tri_val.unsqueeze(-1).float()

            full_idx_k = idx_z0[b1, tri_pos]                                # [B, K]
            df_tri_full = h_out.new_zeros((B, num_full_res, 3))
            df_tri_full = df_tri_full.scatter_add(1, full_idx_k.unsqueeze(-1).expand_as(df_k_w), df_k_w)

        return h_out.to(h.dtype), df_tri_full


class KaimingEquiRefiner(AllostericEquiRefiner):
    """AllostericEquiRefiner augmented with DiT `AdaLN-Zero` conditioning & Sparse Zone-0 Pair-Triangle."""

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
        use_fast_modulators: bool = False,
        tta_steps: int = 0,
        use_policy_head: bool = False,
        # Kaiming architectural additions
        use_adaln_zero: bool = True,
        adaln_cond_dim: int = 64,
        use_pair_tri: bool = True,
        tri_top_k: int = 32,
        tri_pair_dim: int = 32,
        tri_num_heads: int = 4,
        # Optional Class-B clean engineering fixes (default False for 100% backward compatibility)
        ipa_rel_agg: bool = False,
        smooth_z0_cap: bool = False,
        strict_zero_init_b1_m2: bool = False,
        sym_tri_force: bool = False,
        recompute_ff_after_bt: bool = False,
    ) -> None:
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
            use_fast_modulators=use_fast_modulators,
            tta_steps=tta_steps,
            use_policy_head=use_policy_head,
            ipa_rel_agg=ipa_rel_agg,
            smooth_z0_cap=smooth_z0_cap,
            strict_zero_init_b1_m2=strict_zero_init_b1_m2,
        )
        self.use_adaln_zero = bool(use_adaln_zero)
        self.adaln_cond_dim = int(adaln_cond_dim)
        self.use_pair_tri = bool(use_pair_tri)
        self.recompute_ff_after_bt = bool(recompute_ff_after_bt)

        if self.use_adaln_zero:
            self.adaln_cond = AdaLNCondEncoder(in_dim=10, cond_dim=adaln_cond_dim)
            self.adaln_blocks = nn.ModuleList([
                AdaLNBlockModulator(hidden_size=hidden_size, edge_dim=edge_dim, cond_dim=adaln_cond_dim)
                for _ in range(depth)
            ])
            # Modulates: [d_rig_logit, d_flex_logit, d_rig_logscale, d_flex_logscale]
            self.adaln_gate_head = nn.Linear(adaln_cond_dim, 4)
            nn.init.zeros_(self.adaln_gate_head.weight)
            nn.init.zeros_(self.adaln_gate_head.bias)
            # Per-role7 compliance log-scale shift (differentiates VHH vs Fab CDR-H3/framework compliance)
            self.adaln_role_comp = nn.Linear(adaln_cond_dim, 7)
            nn.init.zeros_(self.adaln_role_comp.weight)
            nn.init.zeros_(self.adaln_role_comp.bias)

        if self.use_pair_tri:
            self.pair_tri = SparseInterfacePairTriangle(
                hidden_size=hidden_size,
                cond_dim=adaln_cond_dim,
                top_k=tri_top_k,
                pair_dim=tri_pair_dim,
                num_heads=tri_num_heads,
                sym_tri_force=sym_tri_force,
            )

    def _run_trunk_recycle(
        self,
        rec: int,
        x_cur: torch.Tensor,
        ff_cur: torch.Tensor,
        h_prev_full: torch.Tensor,
        x_prev: Optional[torch.Tensor],
        ff_prev: Optional[torch.Tensor],
        aatype: torch.Tensor,
        chain_type: torch.Tensor,
        cdr_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        peptide_bond_mask: Optional[torch.Tensor],
        chain_ids: Optional[Sequence[Sequence[str]]],
        force_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        B, N = x_cur.shape[:2]
        dev = x_cur.device
        meta = infer_subchains_and_roles(x_cur, chain_type, cdr_mask, valid_mask, peptide_bond_mask, chain_ids=chain_ids)
        sub_role, role7 = meta["sub_role"], meta["role7"]
        d_inter_cb, d_locus = meta["d_inter_cb"], meta["d_locus"]

        idx_z0, val_z0 = self._select_zone0(d_inter_cb, cdr_mask, role7, sub_role, chain_type, valid_mask, x_cur)
        b_idx = torch.arange(B, device=dev).unsqueeze(1)

        ls_ctrl = None
        dh_fb = None
        if self.use_meta_linesearch and rec > 0 and (x_prev is not None) and (ff_prev is not None):
            dh_fb, ls_ctrl = self.meta_ls.compute_feedback_and_controls(
                x_prev=x_prev, ff_prev=ff_prev, x_cur=x_cur, ff_cur=ff_cur,
                d_inter_cb=d_inter_cb, chain_type=chain_type, aatype=aatype,
                valid_mask=valid_mask, idx_z0=idx_z0, val_z0=val_z0,
            )
            x_cur = self.meta_ls.geodesic_backtrack_coords(x_prev, x_cur, ls_ctrl["beta_bt"], valid_mask)
            if self.recompute_ff_after_bt and force_fn is not None:
                ff_cur = force_fn(x_cur.detach())
            meta = infer_subchains_and_roles(x_cur, chain_type, cdr_mask, valid_mask, peptide_bond_mask, chain_ids=chain_ids)
            sub_role, role7 = meta["sub_role"], meta["role7"]
            d_inter_cb, d_locus = meta["d_inter_cb"], meta["d_locus"]

        # Compute AdaLN-Zero observable conditioning embedding (label-free & SE(3)-invariant)
        c_emb = None
        if self.use_adaln_zero:
            c_glob = compute_observable_condition_vector(meta, ff_cur, valid_mask, rec=rec, num_recycles=self.num_recycles)
            c_emb = self.adaln_cond(c_glob)

        # Role-stratified Zone-0 AA masking (identical to AllostericEquiRefiner)
        aa_z0 = aatype[b_idx, idx_z0].long().clamp(0, 21)
        if self.training:
            ct_p = chain_type[b_idx, idx_z0]
            r7_p = role7[b_idx, idx_z0]
            p_drop = torch.where(ct_p == 1, x_cur.new_tensor(0.50), torch.where((r7_p == 1) | (r7_p == 2) | (r7_p == 3), x_cur.new_tensor(0.15), x_cur.new_tensor(0.35)))
            do_drop = torch.rand_like(p_drop) < p_drop
            use_coarse = do_drop & (torch.rand_like(p_drop) < 0.5)
            coarse_tok = self.coarse_aa_table[aa_z0]
            aa_z0 = torch.where(use_coarse, coarse_tok, torch.where(do_drop, torch.full_like(aa_z0, 20), aa_z0))

        sr_pkt = sub_role[b_idx, idx_z0]
        r7_pkt = role7[b_idx, idx_z0]
        ct_pkt = chain_type[b_idx, idx_z0]

        geom_blind32 = self._compute_full_geom_blind32(x_cur, d_inter_cb, d_locus, chain_type, role7, valid_mask, peptide_bond_mask)
        ff_z0 = ff_cur.float()[b_idx, idx_z0]
        fc4 = ff_z0[..., 6:18].reshape(B, -1, 4, 3)
        fd4 = ff_z0[..., 18:30].reshape(B, -1, 4, 3)
        fl4 = ff_z0[..., 30:42].reshape(B, -1, 4, 3)
        fc_n4 = torch.sqrt(fc4.square().sum(dim=-1) + 1e-12)
        fd_n4 = torch.sqrt(fd4.square().sum(dim=-1) + 1e-12)
        fl_ca = fl4[:, :, 1, :]
        fl_n1 = torch.sqrt(fl_ca.square().sum(dim=-1, keepdim=True) + 1e-12)
        cos_cd = (fc4[:, :, 1] * fd4[:, :, 1]).sum(dim=-1, keepdim=True) / (fc_n4[:, :, 1:2].clamp_min(1e-4) * fd_n4[:, :, 1:2].clamp_min(1e-4))
        cos_cl = (fc4[:, :, 1] * fl_ca).sum(dim=-1, keepdim=True) / (fc_n4[:, :, 1:2].clamp_min(1e-4) * fl_n1.clamp_min(1e-4))
        phys34_z0 = torch.cat([
            ff_z0[..., 0:6],
            torch.log1p(fc_n4), torch.asinh(fc4[:, :, 1]),
            torch.log1p(fd_n4), torch.asinh(fd4[:, :, 1]),
            torch.log1p(fl_n1), torch.asinh(fl_ca),
            cos_cd, cos_cl, torch.log1p(ff_z0[..., 42:46].clamp_min(0.0)),
        ], dim=-1) * val_z0.unsqueeze(-1).float()

        e_rc = self.recyc_embed(torch.full_like(sr_pkt, rec))
        node_in = torch.cat([self.aa_embed(aa_z0), self.sub_embed(sr_pkt), self.role_embed(r7_pkt), e_rc, geom_blind32[b_idx, idx_z0], phys34_z0], dim=-1)
        h = self.node_in(node_in)
        if rec > 0:
            h = h + self.recyc_h_proj(h_prev_full[b_idx, idx_z0])
        if dh_fb is not None:
            h = h + dh_fb
        h = h * val_z0.unsqueeze(-1).float()

        coords_z0 = x_cur[b_idx, idx_z0]
        edge_raw, nbr_idx, nbr_valid, nbr_inter, R_pkt, t_pkt = self._build_z0_edges(
            coords_z0, ct_pkt, sr_pkt, r7_pkt, val_z0, idx_z0, peptide_bond_mask
        )
        e = self.edge_in(edge_raw)
        if self.use_opendde_sc:
            dh_sc, de_sc, _ = self.opendde_sc.compute_node_edge_residuals(
                x_cur, chain_type, valid_mask, idx_z0, val_z0, nbr_idx, nbr_valid, nbr_inter, R_pkt, t_pkt
            )
            h = (h + dh_sc) * val_z0.unsqueeze(-1).float()
            e = (e + de_sc) * nbr_valid.unsqueeze(-1).float()

        for blk_idx, blk in enumerate(self.blocks):
            h, e = blk(h=h, e=e, nbr_idx=nbr_idx, nbr_valid=nbr_valid, val_pkt=val_z0, R_pkt=R_pkt, t_pkt=t_pkt)
            h = h * val_z0.unsqueeze(-1).float()
            if self.use_adaln_zero:
                h, e = self.adaln_blocks[blk_idx](h=h, e=e, c_emb=c_emb, r7_pkt=r7_pkt, val_z0=val_z0, nbr_valid=nbr_valid)

        df_tri_w = None
        if self.use_pair_tri:
            h, df_tri_w = self.pair_tri(
                h=h, c_emb=c_emb, coords_z0=coords_z0, R_pkt=R_pkt, t_pkt=t_pkt,
                d_inter_cb_z0=d_inter_cb[b_idx, idx_z0], ct_pkt=ct_pkt, r7_pkt=r7_pkt,
                val_z0=val_z0, idx_z0=idx_z0, num_full_res=N,
            )

        return {
            "x_cur": x_cur, "ff_cur": ff_cur, "meta": meta, "h": h, "e": e, "ff_z0": ff_z0,
            "idx_z0": idx_z0, "val_z0": val_z0, "nbr_idx": nbr_idx, "nbr_valid": nbr_valid,
            "nbr_inter": nbr_inter, "ct_pkt": ct_pkt, "sr_pkt": sr_pkt, "R_pkt": R_pkt, "t_pkt": t_pkt,
            "ls_ctrl": ls_ctrl, "c_emb": c_emb, "df_tri_w": df_tri_w,
        }

    def _decode_stage1_stage2(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        x_cur: torch.Tensor,
        ff_cur: torch.Tensor,
        ff_z0: torch.Tensor,
        aatype: torch.Tensor,
        chain_type: torch.Tensor,
        cdr_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        peptide_bond_mask: Optional[torch.Tensor],
        meta: Dict[str, torch.Tensor],
        idx_z0: torch.Tensor,
        val_z0: torch.Tensor,
        nbr_idx: torch.Tensor,
        nbr_valid: torch.Tensor,
        nbr_inter: torch.Tensor,
        ct_pkt: torch.Tensor,
        sr_pkt: torch.Tensor,
        R_pkt: torch.Tensor,
        t_pkt: torch.Tensor,
        chain_ids: Optional[Sequence[Sequence[str]]],
        ls_ctrl: Optional[Dict[str, torch.Tensor]] = None,
        mod_dict: Optional[Dict[str, torch.Tensor]] = None,
        ag_noise_6: Optional[torch.Tensor] = None,
        z0_noise_6: Optional[torch.Tensor] = None,
        keep_s1_grad: bool = False,
        c_emb: Optional[torch.Tensor] = None,
        df_tri_w: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        B = x_cur.shape[0]
        dev = x_cur.device
        b_idx = torch.arange(B, device=dev).unsqueeze(1)
        sub_role, role7 = meta["sub_role"], meta["role7"]
        d_inter_cb, gamma0 = meta["d_inter_cb"], meta["gamma0"]

        # AdaLN-Zero Stage-1 / Stage-2 gate & scale controls (all exact identity at step 0!)
        if self.use_adaln_zero and c_emb is not None:
            g_adaln = self.adaln_gate_head(c_emb.float())            # [B, 4]
            d_rig_logit = 2.0 * torch.tanh(g_adaln[:, 0:1])
            d_flex_logit = 2.0 * torch.tanh(g_adaln[:, 1:2])
            rig_mult = torch.exp(0.5 * torch.tanh(g_adaln[:, 2:3]))
            flex_mult = torch.exp(0.5 * torch.tanh(g_adaln[:, 3:4]))
            r7_shift = 0.5 * torch.tanh(self.adaln_role_comp(c_emb.float()))  # [B, 7]
        else:
            d_rig_logit = None
            d_flex_logit = None
            rig_mult = None
            flex_mult = None
            r7_shift = None

        # Stage 1: Multi-Domain Rigid Co-Docking
        x_macro, dt_ag, om_ag, dt_vl, piv_info = self.rigid_head(
            h=h, e=e, coords=x_cur, force_feat=ff_cur, chain_type=chain_type,
            sub_role=sub_role, has_vl=meta["has_vl"], d_inter_cb=d_inter_cb,
            valid_mask=valid_mask, idx_pkt=idx_z0, nbr_idx=nbr_idx, nbr_valid=nbr_valid,
            nbr_inter=nbr_inter, ct_pkt=ct_pkt, sr_pkt=sr_pkt, val_pkt=val_z0,
            R_pkt=R_pkt, t_pkt=t_pkt, mod_dict=mod_dict,
        )
        om_vl = piv_info["om_vl"]

        if self.use_eq_gate:
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                vf_p = val_z0.float().unsqueeze(-1)
                h_pool_eq = self.eq_h_norm((h.float() * vf_p).sum(dim=1) / vf_p.sum(dim=1).clamp_min(1.0))
                if_m_eq = ((d_inter_cb <= 10.0) & valid_mask).float()
                if_den = if_m_eq.sum(dim=1, keepdim=True).clamp_min(1.0)
                ff_f32 = ff_cur.float()
                c5_pre = (ff_f32[..., 42] * valid_mask.float()).sum(dim=1, keepdim=True) * 0.5
                bb30_pre = (ff_f32[..., 43] * valid_mask.float()).sum(dim=1, keepdim=True) * 0.5
                dlb_if_mu = (ff_f32[..., 2] * if_m_eq).sum(dim=1, keepdim=True) / if_den
                fcpx_if_mu = (torch.sqrt(ff_f32[..., 6:18].reshape(B, -1, 4, 3)[:, :, 1].square().sum(dim=-1) + 1e-12) * if_m_eq).sum(dim=1, keepdim=True) / if_den
                fdlb_if_mu = (torch.sqrt(ff_f32[..., 18:30].reshape(B, -1, 4, 3)[:, :, 1].square().sum(dim=-1) + 1e-12) * if_m_eq).sum(dim=1, keepdim=True) / if_den
                eq_rig_in = torch.cat([
                    h_pool_eq,
                    torch.log1p(c5_pre.clamp_min(0.0)),
                    torch.log1p(bb30_pre.clamp_min(0.0)),
                    dlb_if_mu,
                    torch.log1p(fcpx_if_mu.clamp_min(0.0)),
                    torch.log1p(fdlb_if_mu.clamp_min(0.0)),
                ], dim=-1)
                rig_logit = self.eq_rig_mlp(eq_rig_in) + 1.5
                if d_rig_logit is not None:
                    rig_logit = rig_logit + d_rig_logit
                if mod_dict is not None:
                    rig_logit = rig_logit + mod_dict["eq_rig_shift"]
                g_eq_rig = torch.sigmoid(rig_logit)
                if ls_ctrl is not None:
                    g_eq_rig = (g_eq_rig * ls_ctrl["scale_rig"]).clamp(0.0, 1.5)
                eff_rig_scale = g_eq_rig * rig_mult if rig_mult is not None else g_eq_rig
                dt_ag = dt_ag * eff_rig_scale
                om_ag = om_ag * eff_rig_scale
                dt_vl = dt_vl * eff_rig_scale
                om_vl = om_vl * eff_rig_scale
                dt_ag_mu, om_ag_mu = dt_ag, om_ag
                if ag_noise_6 is not None:
                    dt_ag = _safe_norm_vec(dt_ag + ag_noise_6[:, :3], self.rigid_head.ag_max_trans)
                    om_ag = _safe_norm_vec(om_ag + ag_noise_6[:, 3:6], self.rigid_head.ag_max_rot)
                p_ag_c = piv_info["p_ag"]
                p_vl_c = piv_info["p_vl"]
                c32_cur = x_cur.float()
                R_ag_g = _so3_exp_batch(om_ag)
                x_ag_g = torch.einsum("bnac,bxc->bnax", c32_cur - p_ag_c[:, None, None, :], R_ag_g) + (p_ag_c + dt_ag)[:, None, None, :]
                R_vl_g = _so3_exp_batch(om_vl)
                x_vl_g = torch.einsum("bnac,bxc->bnax", c32_cur - p_vl_c[:, None, None, :], R_vl_g) + (p_vl_c + dt_vl)[:, None, None, :]
                ag_full_m = (chain_type == 1) & valid_mask
                vl_full_m = (sub_role == 1) & valid_mask
                x_macro = torch.where(ag_full_m[:, :, None, None], x_ag_g, torch.where(vl_full_m[:, :, None, None], x_vl_g, c32_cur))
        else:
            g_eq_rig = x_cur.new_ones((B, 1), dtype=torch.float32)
            dt_ag_mu, om_ag_mu = dt_ag, om_ag

        x_macro_s2 = x_macro if keep_s1_grad else (x_macro.detach() if self.decouple_stage1 else x_macro)

        ff_clash_post, _ = compute_post_rigid_clash_local(x_macro_s2, chain_type, valid_mask, aatype)
        ff_clash_post_z0 = ff_clash_post[b_idx, idx_z0]

        f_drive_w, tau_drive_w, u_loc_z0, h_inj_z0, _ = self.seed_head(
            h_z0=h, ff_z0=ff_z0, ff_clash_post_z0=ff_clash_post_z0,
            coords_macro=x_macro_s2, aatype=aatype, role7=role7, idx_z0=idx_z0, val_z0=val_z0,
            loop_arch=meta["loop_arch"], loop_seg_id=meta["loop_seg_id"],
            loop_stem_l=meta["loop_stem_l"], loop_stem_r=meta["loop_stem_r"],
            mod_dict=mod_dict, noise_z0_loc=z0_noise_6,
        )

        # Inject sparse pair-triangle $SE(3)$-equivariant force residual (exact 0 at step 0!)
        if df_tri_w is not None:
            f_drive_w = f_drive_w + df_tri_w

        if self.use_eq_gate:
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                c5_post = (ff_clash_post[..., 12].float() * valid_mask.float()).sum(dim=1, keepdim=True) * 0.5
                bb30_post = (ff_clash_post[..., 13].float() * valid_mask.float()).sum(dim=1, keepdim=True) * 0.5
                eq_flex_in = torch.cat([
                    h_pool_eq,
                    torch.log1p(c5_post.clamp_min(0.0)),
                    torch.log1p(bb30_post.clamp_min(0.0)),
                    dlb_if_mu,
                    torch.log1p(fcpx_if_mu.clamp_min(0.0)),
                    torch.log1p(fdlb_if_mu.clamp_min(0.0)),
                ], dim=-1)
                flex_logit = self.eq_flex_mlp(eq_flex_in) + 1.5
                if d_flex_logit is not None:
                    flex_logit = flex_logit + d_flex_logit
                if mod_dict is not None:
                    flex_logit = flex_logit + mod_dict["eq_flex_shift"]
                g_eq_flex = torch.sigmoid(flex_logit)
                if ls_ctrl is not None:
                    g_eq_flex = (g_eq_flex * ls_ctrl["scale_flex"]).clamp(0.0, 1.5)
                eff_flex_scale = g_eq_flex * flex_mult if flex_mult is not None else g_eq_flex
                f_drive_w = f_drive_w * eff_flex_scale.unsqueeze(-1)
                tau_drive_w = tau_drive_w * eff_flex_scale.unsqueeze(-1)
                u_loc_z0 = u_loc_z0 * eff_flex_scale.unsqueeze(-1)
        else:
            g_eq_flex = x_cur.new_ones((B, 1), dtype=torch.float32)

        gamma0_eff = gamma0
        if self.use_opendde_sc:
            gamma0_eff = self.opendde_sc.modulate_gamma0(gamma0_eff, ff_cur, role7, valid_mask)
        if r7_shift is not None:
            r7_mod = r7_shift.gather(1, role7.clamp(0, 6))
            gamma0_eff = torch.where(valid_mask, (gamma0_eff * torch.exp(r7_mod)).clamp(0.03, 1.5), gamma0_eff)
        if ls_ctrl is not None:
            gamma0_eff = gamma0_eff / ls_ctrl["scale_tether"]
        if mod_dict is not None:
            role_g = mod_dict["role7_comp_gain"].gather(1, role7.clamp(0, 6))
            gamma0_eff = (gamma0_eff * role_g).clamp(0.03, 1.5)

        if "wavefront" in self.arch_mode:
            meta_m = infer_subchains_and_roles(x_macro_s2, chain_type, cdr_mask, valid_mask, peptide_bond_mask, chain_ids=chain_ids)
            geom_m32 = self._compute_full_geom_blind32(x_macro_s2, meta_m["d_inter_cb"], meta_m["d_locus"], chain_type, role7, valid_mask, peptide_bond_mask)
            x_next = self.prop_solver(
                coords=x_macro_s2, geom_blind32=geom_m32, h_inj_z0=h_inj_z0, u_loc_z0=u_loc_z0,
                idx_z0=idx_z0, val_z0=val_z0, shell_id=meta_m["shell_id"], sub_role=sub_role,
                role7=role7, d_locus=meta_m["d_locus"], chain_type=chain_type,
                valid_mask=valid_mask, pb_mask=peptide_bond_mask,
            )
        elif "senm" in self.arch_mode:
            x_next = self.prop_solver(
                coords=x_macro_s2, chain_type=chain_type, valid_mask=valid_mask,
                pb_mask=peptide_bond_mask, gamma0=gamma0_eff,
                f_drive_w=f_drive_w, tau_drive_w=tau_drive_w, mod_dict=mod_dict,
            )
        else:
            x_next = self.prop_solver(
                coords=x_macro_s2, chain_type=chain_type, valid_mask=valid_mask,
                pb_mask=peptide_bond_mask, gamma0=gamma0_eff,
                f_drive_w=f_drive_w, tau_drive_w=tau_drive_w,
            )

        return {
            "x_next": x_next,
            "x_macro": x_macro,
            "x_macro_s2": x_macro_s2,
            "dt_ag": dt_ag,
            "om_ag": om_ag,
            "dt_ag_mu": dt_ag_mu,
            "om_ag_mu": om_ag_mu,
            "dt_vl": dt_vl,
            "om_vl": om_vl,
            "g_eq_rig": g_eq_rig,
            "g_eq_flex": g_eq_flex,
            "piv_info": piv_info,
            "u_loc_z0": u_loc_z0,
        }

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
        """Run K-recycle full-structure refinement with exact `AllostericEquiRefiner` signature & outputs."""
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

            dec = self._decode_stage1_stage2(
                h=h, e=e, x_cur=x_work, ff_cur=ff_work, ff_z0=tr["ff_z0"],
                aatype=aatype, chain_type=chain_type, cdr_mask=cdr_mask, valid_mask=valid_mask,
                peptide_bond_mask=peptide_bond_mask, meta=meta, idx_z0=tr["idx_z0"], val_z0=tr["val_z0"],
                nbr_idx=tr["nbr_idx"], nbr_valid=tr["nbr_valid"], nbr_inter=tr["nbr_inter"],
                ct_pkt=tr["ct_pkt"], sr_pkt=tr["sr_pkt"], R_pkt=tr["R_pkt"], t_pkt=tr["t_pkt"],
                chain_ids=chain_ids, ls_ctrl=tr["ls_ctrl"], mod_dict=None,
                c_emb=tr["c_emb"], df_tri_w=tr["df_tri_w"],
            )
            x_next = dec["x_next"]
            x_macro = dec["x_macro"]
            x_macro_s2 = dec["x_macro_s2"]
            piv_info = dec["piv_info"]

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
            recycle_outputs.append(rec_dict)

            x_prev = x_cur.detach()
            ff_prev = ff_work.detach()
            h_prev_full = x_cur.new_zeros((B, N, self.hidden_size))
            h_prev_full[b_idx, tr["idx_z0"]] = h
            x_cur = x_next

        return recycle_outputs[-1]["coords"], recycle_outputs
