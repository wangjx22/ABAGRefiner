"""Coarse-fine ABAG structural hierarchy: fine interface residues + coarse scaffold supernodes."""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from dhn_jit.geometry.se3 import build_virtual_cb


@dataclass
class CoarseFineHierarchy:
    """Deterministic decoy-derived coarse-fine partition of an ABAG complex (zero GT usage)."""

    fine_mask: torch.Tensor         # [B, N] boolean: CDRs + decoy-detected interface residues
    coarse_mask: torch.Tensor       # [B, N] boolean: conserved framework & distal antigen
    supernode_coords: torch.Tensor  # [B, M_sup, 3] pooled scaffold supernode centroids
    supernode_assign: torch.Tensor  # [B, M_sup, N] normalized pooling weights (rows sum to 1 or 0)
    supernode_valid: torch.Tensor   # [B, M_sup] boolean mask of active supernodes


def build_coarse_fine_hierarchy(
    decoys_canon: torch.Tensor,
    chain_type: torch.Tensor,
    cdr_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    interface_cutoff: float = 10.0,
    supernode_patch_size: int = 8,
) -> CoarseFineHierarchy:
    """Partition complex into fine interface tokens and coarse rigid supernodes using ONLY decoys.

    Args:
        decoys_canon:         [B, K, N, 4, 3] canonicalized decoy backbone coordinates.
        chain_type:           [B, N] integer chain role (0 = antibody, 1 = antigen).
        cdr_mask:             [B, N] boolean CDR loop mask.
        valid_mask:           [B, N] boolean valid residue mask.
        interface_cutoff:     Inter-chain C_beta distance threshold in Angstroms (computed on decoys).
        supernode_patch_size: Contiguous sequence window size for coarse scaffold pooling.
    """
    B, K, N, _, _ = decoys_canon.shape
    device = decoys_canon.device
    dtype = decoys_canon.dtype

    # Compute inter-chain C_beta contact union/mean across decoy ensemble (strictly GT-free!)
    mean_bb = decoys_canon.mean(dim=1)                  # [B, N, 4, 3]
    cb = build_virtual_cb(mean_bb)                      # [B, N, 3]
    dist = torch.cdist(cb, cb)                          # [B, N, N]

    inter_chain = (chain_type.unsqueeze(2) != chain_type.unsqueeze(1))
    valid_pair = valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1) & inter_chain
    masked_dist = dist.masked_fill(~valid_pair, 1e6)
    min_inter_dist = masked_dist.min(dim=-1).values     # [B, N]

    decoy_iface = (min_inter_dist <= interface_cutoff) & valid_mask
    fine_mask = valid_mask & (cdr_mask | decoy_iface)

    # Safety fallback: if decoy chains are initially docked > cutoff apart without CDR annotations,
    # promote the closest 16 residues per sample to fine_mask so refinement always has active DOFs.
    empty_fine = (fine_mask.sum(dim=-1) == 0) & (valid_mask.sum(dim=-1) > 0)
    if empty_fine.any():
        k_top = min(16, N)
        topk_idx = torch.topk(-min_inter_dist, k=k_top, dim=-1).indices  # [B, k_top]
        fallback = torch.zeros_like(fine_mask)
        fallback.scatter_(1, topk_idx, True)
        fine_mask = torch.where(empty_fine.unsqueeze(-1), fallback & valid_mask, fine_mask)

    coarse_mask = valid_mask & (~fine_mask)

    # Group coarse scaffold residues into fixed-stride contiguous patches strictly separated by chain_type
    num_patches = math.ceil(N / supernode_patch_size)
    assign = torch.zeros((B, 2 * num_patches, N), dtype=dtype, device=device)
    for ct_idx, ct_val in enumerate((0, 1)):
        ct_coarse = coarse_mask & (chain_type == ct_val)
        for p in range(num_patches):
            s = p * supernode_patch_size
            e = min(N, (p + 1) * supernode_patch_size)
            assign[:, ct_idx * num_patches + p, s:e] = ct_coarse[:, s:e].to(dtype)

    keep_cols = (assign.sum(dim=(0, 2)) > 0)
    if keep_cols.any():
        assign = assign[:, keep_cols, :]
    else:
        assign = assign[:, :1, :]
    row_sum = assign.sum(dim=-1, keepdim=True)          # [B, M_sup, 1]
    supernode_valid = row_sum.squeeze(-1) > 0           # [B, M_sup]
    assign_norm = assign / row_sum.clamp_min(1.0)

    ca = mean_bb[:, :, 1, :]                            # [B, N, 3]
    supernode_coords = torch.bmm(assign_norm, ca)       # [B, M_sup, 3]

    return CoarseFineHierarchy(
        fine_mask=fine_mask,
        coarse_mask=coarse_mask,
        supernode_coords=supernode_coords,
        supernode_assign=assign_norm,
        supernode_valid=supernode_valid,
    )
