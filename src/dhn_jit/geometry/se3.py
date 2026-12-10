"""SE(3) geometry, GT-free canonical frame alignment, backbone frames, and ABAG metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass
class CanonicalEnsemble:
    """Container for SE(3)-canonicalized multi-decoy ensemble and optional GT target."""

    decoys_canon: torch.Tensor          # [B, K, N, 4, 3]
    gt_canon: Optional[torch.Tensor]    # [B, N, 4, 3] or None at inference
    ref_R: torch.Tensor                 # [B, 3, 3] columns are world-frame basis vectors
    ref_t: torch.Tensor                 # [B, 3] world-frame anchor centroid


def _safe_work_dtype(tensor: torch.Tensor) -> torch.dtype:
    return torch.float32 if tensor.device.type == "mps" else torch.float64


def kabsch_transform(
    mobile: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute rigid transform (R, t) minimizing || (mobile @ R^T + t) - target ||_2^2.

    Args:
        mobile: [B, P, 3] source points.
        target: [B, P, 3] reference points.
        mask:   [B, P] boolean or float weights (1 = valid).

    Returns:
        R: [B, 3, 3] proper rotation matrix (det = +1) acting via x_aligned = x @ R^T + t.
        t: [B, 3] translation vector.
    """
    orig_dtype = mobile.dtype
    wdtype = _safe_work_dtype(mobile)
    mob = mobile.to(wdtype)
    tgt = target.to(wdtype)

    if mask is None:
        w = torch.ones(mob.shape[:-1], dtype=wdtype, device=mob.device)
    else:
        w = mask.to(wdtype)
    w_sum = w.sum(dim=-1, keepdim=True).clamp_min(1.0)  # [B, 1]
    w_exp = w.unsqueeze(-1)                             # [B, P, 1]

    mob_mean = (mob * w_exp).sum(dim=1) / w_sum         # [B, 3]
    tgt_mean = (tgt * w_exp).sum(dim=1) / w_sum         # [B, 3]

    mob_c = (mob - mob_mean.unsqueeze(1)) * w_exp
    tgt_c = (tgt - tgt_mean.unsqueeze(1)) * w_exp

    # Covariance H = tgt_c^T @ mob_c -> [B, 3, 3]
    H = torch.matmul(tgt_c.transpose(1, 2), mob_c)
    U, _, Vh = torch.linalg.svd(H)

    det_sign = torch.sign(torch.linalg.det(torch.matmul(U, Vh)))
    det_sign = torch.where(det_sign == 0, torch.ones_like(det_sign), det_sign)

    ones = torch.ones_like(det_sign)
    diag = torch.stack([ones, ones, det_sign], dim=-1)  # [B, 3]
    R = torch.matmul(U * diag.unsqueeze(1), Vh)         # [B, 3, 3]
    t = tgt_mean - torch.matmul(mob_mean.unsqueeze(1), R.transpose(1, 2)).squeeze(1)
    return R.to(orig_dtype), t.to(orig_dtype)


def apply_se3(coords: torch.Tensor, R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Apply (R, t) to coords of shape [B, ..., 3]: x' = x @ R^T + t."""
    leading = coords.shape[:-1]
    B = coords.shape[0]
    flat = coords.reshape(B, -1, 3)
    out = torch.matmul(flat, R.transpose(1, 2)) + t.unsqueeze(1)
    return out.reshape(leading + (3,))


def intrinsic_anchor_frame(
    bb_coords: torch.Tensor,
    anchor_mask: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Construct an intrinsic SE(3)-equivariant rigid frame (R, t) solely from anchor atoms.

    Under any global SE(3) action x' = x @ Q^T + d (det Q = +1), this satisfies:
        ref_R(x') = Q @ ref_R(x),   ref_t(x') = ref_t(x) @ Q^T + d,
    guaranteeing exact SE(3)-invariance of canonicalized coordinates without touching GT.

    Args:
        bb_coords:   [B, N, 4, 3] backbone atoms (N, CA, C, O) of reference decoy.
        anchor_mask: [B, N] boolean/float mask of conserved anchor residues (e.g. framework).
    """
    orig_dtype = bb_coords.dtype
    wdtype = _safe_work_dtype(bb_coords)
    bb = bb_coords.to(wdtype)
    w = anchor_mask.to(wdtype)
    w_sum = w.sum(dim=-1, keepdim=True).clamp_min(1.0)

    ca = bb[:, :, 1, :]  # [B, N, 3]
    ref_t = (ca * w.unsqueeze(-1)).sum(dim=1) / w_sum  # [B, 3]
    ca_c = ca - ref_t.unsqueeze(1)

    # Equivariant axis 1: linearly ramping sequence moment across anchor CAs
    N = bb.shape[1]
    ramp = torch.linspace(-1.0, 1.0, N, dtype=wdtype, device=bb.device).unsqueeze(0)  # [1, N]
    u1 = (ca_c * (w * ramp).unsqueeze(-1)).sum(dim=1)  # [B, 3]

    # Equivariant axis 2: mean anchor CA -> C covalent bond vector (fallback CA -> N)
    bond_ca_c = bb[:, :, 2, :] - bb[:, :, 1, :]
    bond_ca_n = bb[:, :, 0, :] - bb[:, :, 1, :]
    u2 = (bond_ca_c * w.unsqueeze(-1)).sum(dim=1) / w_sum

    e1 = u1 / torch.sqrt(u1.pow(2).sum(dim=-1, keepdim=True) + 1e-12).clamp_min(eps)
    u2_orth = u2 - (u2 * e1).sum(dim=-1, keepdim=True) * e1
    # Fallback if nearly collinear
    u2_alt = (bond_ca_n * w.unsqueeze(-1)).sum(dim=1) / w_sum
    u2_alt_orth = u2_alt - (u2_alt * e1).sum(dim=-1, keepdim=True) * e1
    use_alt = u2_orth.norm(dim=-1, keepdim=True) < 1e-4
    u2_final = torch.where(use_alt, u2_alt_orth, u2_orth)
    e2 = u2_final / torch.sqrt(u2_final.pow(2).sum(dim=-1, keepdim=True) + 1e-12).clamp_min(eps)
    e3 = torch.linalg.cross(e1, e2, dim=-1)

    # Columns of ref_R are basis vectors in world coordinates -> x_canon = (x - ref_t) @ ref_R
    ref_R = torch.stack([e1, e2, e3], dim=-1)  # [B, 3, 3]
    return ref_R.to(orig_dtype), ref_t.to(orig_dtype)


def canonicalize_decoy_ensemble(
    decoys: torch.Tensor,
    anchor_mask: torch.Tensor,
    gt: Optional[torch.Tensor] = None,
    *,
    valid_mask: Optional[torch.Tensor] = None,
    gt_mask: Optional[torch.Tensor] = None,
) -> CanonicalEnsemble:
    """Align by scaffold anchors and center on decoy 0's valid complex Cα atoms.

    Zero-leakage guarantee:
        `decoys_canon` is strictly independent of `gt`. Passing `gt=None` vs `gt=tensor`
        yields bit-identical `decoys_canon`, `ref_R`, and `ref_t`.

    Args:
        decoys:      [B, K, N, 4, 3] decoy backbone coordinates (N, CA, C, O).
        anchor_mask: [B, N] conserved anchor mask (1 = framework/scaffold anchor).
        gt:          Optional [B, N, 4, 3] ground-truth coordinates (training/eval only).
        valid_mask:  Optional [B, N] real decoy residues, excluding batch padding.
        gt_mask:     Optional [B, N] residues with available GT supervision.
    """
    B, K, N, A, _ = decoys.shape
    if valid_mask is None:
        valid_mask = torch.ones((B, N), dtype=torch.bool, device=decoys.device)
    anchor_mask = anchor_mask * valid_mask
    ref_R, _ = intrinsic_anchor_frame(decoys[:, 0], anchor_mask)

    ca = decoys[:, 0, :, 1].to(_safe_work_dtype(decoys))
    valid_ca = torch.where(valid_mask.unsqueeze(-1), ca, 0.0)
    ref_t = (valid_ca.sum(dim=1) / valid_mask.sum(dim=1, keepdim=True).clamp_min(1)).to(decoys.dtype)

    # Express Decoy 0 in intrinsic canonical frame: x_canon = (x - ref_t) @ ref_R
    d0_flat = (decoys[:, 0].reshape(B, N * A, 3) - ref_t.unsqueeze(1))
    d0_canon = torch.matmul(d0_flat, ref_R).reshape(B, N, A, 3)
    target_anchor_ca = d0_canon[:, :, 1, :]  # [B, N, 3]

    canon_list = [d0_canon]
    for k in range(1, K):
        dk_ca = decoys[:, k, :, 1, :]
        Rk, tk = kabsch_transform(dk_ca, target_anchor_ca, mask=anchor_mask)
        canon_list.append(apply_se3(decoys[:, k], Rk, tk))

    decoys_canon = torch.stack(canon_list, dim=1)  # [B, K, N, 4, 3]

    gt_canon = None
    if gt is not None:
        gt_anchors = anchor_mask if gt_mask is None else anchor_mask * gt_mask
        R_gt, t_gt = kabsch_transform(gt[:, :, 1, :], target_anchor_ca, mask=gt_anchors)
        gt_canon = apply_se3(gt, R_gt, t_gt)

    return CanonicalEnsemble(
        decoys_canon=decoys_canon,
        gt_canon=gt_canon,
        ref_R=ref_R,
        ref_t=ref_t,
    )


def canonical_to_world(
    coords_canon: torch.Tensor,
    ref_R: torch.Tensor,
    ref_t: torch.Tensor,
) -> torch.Tensor:
    """Map canonical coordinates back to input Decoy 0's world frame: x = x_canon @ R^T + t."""
    return apply_se3(coords_canon, ref_R, ref_t)


def build_virtual_cb(bb_coords: torch.Tensor) -> torch.Tensor:
    """Compute idealized virtual C_beta coordinates from backbone (N, CA, C).

    Uses standard tetrahedral geometry coefficients (ProteinMPNN / Rosetta convention).
    Args:
        bb_coords: [..., 4, 3] backbone (N, CA, C, O).
    Returns:
        cb: [..., 3] virtual C_beta coordinates.
    """
    n_atom = bb_coords[..., 0, :]
    ca_atom = bb_coords[..., 1, :]
    c_atom = bb_coords[..., 2, :]
    b = ca_atom - n_atom
    c = c_atom - ca_atom
    a = torch.linalg.cross(b, c, dim=-1)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + ca_atom


def backbone_frames(bb_coords: torch.Tensor, eps: float = 1e-6) -> Tuple[torch.Tensor, torch.Tensor]:
    """Construct local residue SE(3) rigid frames (R_local, t_local=CA) via Gram-Schmidt.

    Args:
        bb_coords: [B, N, 4, 3] (N, CA, C, O).
    Returns:
        R_local: [B, N, 3, 3] (columns are local x, y, z unit axes).
        t_local: [B, N, 3] CA positions.
    """
    n_pos = bb_coords[:, :, 0, :]
    ca_pos = bb_coords[:, :, 1, :]
    c_pos = bb_coords[:, :, 2, :]

    v1 = c_pos - ca_pos
    v2 = n_pos - ca_pos
    e1 = v1 / torch.sqrt(v1.pow(2).sum(dim=-1, keepdim=True) + 1e-12).clamp_min(eps)
    u2 = v2 - (v2 * e1).sum(dim=-1, keepdim=True) * e1
    e2 = u2 / torch.sqrt(u2.pow(2).sum(dim=-1, keepdim=True) + 1e-12).clamp_min(eps)
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    R_local = torch.stack([e1, e2, e3], dim=-1)
    return R_local, ca_pos


def compute_interface_fape(
    pred_bb: torch.Tensor,
    target_bb: torch.Tensor,
    frame_mask: torch.Tensor,
    point_mask: torch.Tensor,
    clamp_dist: float = 10.0,
    length_scale: float = 10.0,
    eps: float = 1e-4,
    chain_type: Optional[torch.Tensor] = None,
    inter_chain_weight: float = 1.0,
) -> torch.Tensor:
    """Compute Frame-Aligned Point Error (FAPE) over selected interface frames and CA points."""
    R_pred, t_pred = backbone_frames(pred_bb)
    R_tgt, t_tgt = backbone_frames(target_bb)

    ca_pred = pred_bb[:, :, 1, :]  # [B, N, 3]
    ca_tgt = target_bb[:, :, 1, :]

    # [B, N_frame, N_pt, 3]
    diff_pred = ca_pred.unsqueeze(1) - t_pred.unsqueeze(2)
    local_pred = torch.einsum("bfpk,bfkc->bfpc", diff_pred, R_pred)

    diff_tgt = ca_tgt.unsqueeze(1) - t_tgt.unsqueeze(2)
    local_tgt = torch.einsum("bfpk,bfkc->bfpc", diff_tgt, R_tgt)

    err = torch.sqrt(((local_pred - local_tgt) ** 2).sum(dim=-1) + eps)
    err = torch.clamp(err, max=clamp_dist) / length_scale

    pair_mask = (frame_mask.float().unsqueeze(2) * point_mask.float().unsqueeze(1))
    if chain_type is not None and inter_chain_weight != 1.0:
        inter = chain_type.unsqueeze(2) != chain_type.unsqueeze(1)
        w_pair = torch.where(inter, pred_bb.new_tensor(float(inter_chain_weight)), pred_bb.new_tensor(1.0))
        pair_mask = pair_mask * w_pair
    denom = pair_mask.sum().clamp_min(1.0)
    return (err * pair_mask).sum() / denom


def compute_interchain_contact_loss(
    pred_bb: torch.Tensor,
    target_bb: torch.Tensor,
    chain_type: torch.Tensor,
    valid_mask: torch.Tensor,
    cutoff_gt: float = 12.0,
    cutoff_pred: float = 10.0,
    fnat_cutoff: float = 8.5,
    huber_beta: float = 0.5,
    fp_weight: float = 0.0,
    sample_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Differentiable virtual-Cbeta distance loss on cross-chain contacts near the Fnat boundary."""
    cb_pred = build_virtual_cb(pred_bb)
    cb_tgt = build_virtual_cb(target_bb).detach()
    d_pred = torch.cdist(cb_pred, cb_pred)
    d_tgt = torch.cdist(cb_tgt, cb_tgt)
    inter = chain_type.unsqueeze(2) != chain_type.unsqueeze(1)
    valid_pair = valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1) & inter
    active_pair = valid_pair & ((d_tgt <= cutoff_gt) | (d_pred <= cutoff_pred))
    if fp_weight > 0.0:
        w_pair = torch.where(
            d_tgt <= fnat_cutoff,
            1.0,
            torch.where((d_pred < 8.0) & (d_tgt > 10.0), float(fp_weight), 0.5),
        ) * active_pair.float()
    else:
        w_pair = torch.where(d_tgt <= fnat_cutoff, 2.0, 1.0) * active_pair.float()
    if sample_weights is not None:
        w_pair = w_pair * sample_weights.to(dtype=w_pair.dtype, device=w_pair.device).view(-1, 1, 1)
    loss_el = F.smooth_l1_loss(d_pred, d_tgt, beta=huber_beta, reduction="none")
    return (loss_el * w_pair).sum() / w_pair.sum().clamp_min(1.0)


@torch.no_grad()
def compute_antigen_rigid_target(
    x0_clean: torch.Tensor,
    x1_gt: torch.Tensor,
    chain_type: torch.Tensor,
    gt_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute rigidly docked decoy antigen target via Kabsch alignment of x0_ag CA onto x1_gt CA."""
    ag_gt = (chain_type == 1) & gt_mask
    has_ag_rigid = ag_gt.sum(dim=-1) >= 3
    R_ag, t_ag = kabsch_transform(x0_clean[:, :, 1, :], x1_gt[:, :, 1, :], mask=ag_gt)
    x0_rot = apply_se3(x0_clean, R_ag, t_ag)
    ag_sel = (chain_type == 1)[:, :, None, None] & has_ag_rigid[:, None, None, None]
    x0_ag_docked = torch.where(ag_sel, x0_rot, x0_clean)
    return x0_ag_docked, has_ag_rigid


# Optional debug hook: set to a dict to receive the per-term breakdown of the last call.
_DEBUG_PARTS: Optional[dict] = None


def backbone_geometry_loss(
    pred_bb: torch.Tensor,
    ref_bb: torch.Tensor,
    refine_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    peptide_bond_mask: Optional[torch.Tensor] = None,
    sample_weights: Optional[torch.Tensor] = None,
    peptide_bond_weight: float = 1.0,
    ref_mode: str = "decoy",
    interior_only: bool = False,
    huber_beta: float = 0.0,
) -> torch.Tensor:
    """Enforce covalent intra-residue & inter-residue C_i-N_{i+1} peptide geometry and CA clash-free packing.

    `peptide_bond_weight` scales only the inter-residue C_i-N_{i+1} (+1-3 span) term; default 1.0
    reproduces the original behaviour bit-for-bit.
    """
    B, N, _, _ = pred_bb.shape
    w_b = (
        torch.ones(B, device=pred_bb.device, dtype=pred_bb.dtype)
        if sample_weights is None
        else sample_weights.to(device=pred_bb.device, dtype=pred_bb.dtype)
    )

    # 1. Intra-residue bond distances relative to reference decoy geometry (no GT needed)
    def _safe_dist(diff: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(diff.pow(2).sum(dim=-1) + 1e-12)

    bonds_pred = torch.stack([
        _safe_dist(pred_bb[:, :, 1] - pred_bb[:, :, 0]),  # N-CA (~1.46 A)
        _safe_dist(pred_bb[:, :, 2] - pred_bb[:, :, 1]),  # CA-C (~1.52 A)
        _safe_dist(pred_bb[:, :, 3] - pred_bb[:, :, 2]),  # C-O  (~1.23 A)
        _safe_dist(pred_bb[:, :, 2] - pred_bb[:, :, 0]),  # N-C  (~2.46 A, N-CA-C angle)
    ], dim=-1)
    if ref_mode == "ideal":
        ideal_intra = pred_bb.new_tensor([1.458, 1.525, 1.231, 2.456])
        bonds_ref = ideal_intra.view(1, 1, 4).expand_as(bonds_pred)
    elif ref_mode == "decoy":
        bonds_ref = torch.stack([
            (ref_bb[:, :, 1] - ref_bb[:, :, 0]).norm(dim=-1),
            (ref_bb[:, :, 2] - ref_bb[:, :, 1]).norm(dim=-1),
            (ref_bb[:, :, 3] - ref_bb[:, :, 2]).norm(dim=-1),
            (ref_bb[:, :, 2] - ref_bb[:, :, 0]).norm(dim=-1),
        ], dim=-1).detach()
    else:
        raise ValueError(f"Unknown ref_mode={ref_mode!r}")

    m = refine_mask.float()
    m_w = m * w_b.unsqueeze(1)
    bond_elem = (
        F.smooth_l1_loss(bonds_pred, bonds_ref, beta=huber_beta, reduction="none")
        if huber_beta > 0.0
        else (bonds_pred - bonds_ref) ** 2
    )
    bond_loss = (bond_elem.mean(dim=-1) * m_w).sum() / m.sum().clamp_min(1.0)

    # 2. Inter-residue covalent peptide bond C_i-N_{i+1} (~1.329 A) + planar 1-3 bond-angle spans
    if N > 1:
        ref_cn_raw = (ref_bb[:, :-1, 2] - ref_bb[:, 1:, 0]).norm(dim=-1).detach()
        if peptide_bond_mask is None:
            pep_valid = valid_mask[:, :-1] & valid_mask[:, 1:] & (ref_cn_raw <= 2.5)
        else:
            pep_valid = peptide_bond_mask.bool() & valid_mask[:, :-1] & valid_mask[:, 1:]
        if interior_only:
            pep_active = pep_valid & refine_mask[:, :-1] & refine_mask[:, 1:]
        else:
            pep_active = pep_valid & (refine_mask[:, :-1] | refine_mask[:, 1:])

        d_cn = _safe_dist(pred_bb[:, :-1, 2] - pred_bb[:, 1:, 0])   # C_i - N_{i+1} (~1.329 A)
        d_can = _safe_dist(pred_bb[:, :-1, 1] - pred_bb[:, 1:, 0])  # CA_i - N_{i+1} (~2.425 A)
        d_cca = _safe_dist(pred_bb[:, :-1, 2] - pred_bb[:, 1:, 1])  # C_i - CA_{i+1} (~2.435 A)
        if ref_mode == "ideal":
            ref_cn = torch.full_like(d_cn, 1.329)
            ref_can = torch.full_like(d_can, 2.425)
            ref_cca = torch.full_like(d_cca, 2.435)
        else:
            ref_cn = ref_cn_raw.clamp(1.25, 1.40)
            ref_can = (ref_bb[:, :-1, 1] - ref_bb[:, 1:, 0]).norm(dim=-1).detach().clamp(2.30, 2.55)
            ref_cca = (ref_bb[:, :-1, 2] - ref_bb[:, 1:, 1]).norm(dim=-1).detach().clamp(2.30, 2.55)

        if huber_beta > 0.0:
            pep_err = (
                F.smooth_l1_loss(d_cn, ref_cn, beta=huber_beta, reduction="none")
                + 0.5 * (
                    F.smooth_l1_loss(d_can, ref_can, beta=huber_beta, reduction="none")
                    + F.smooth_l1_loss(d_cca, ref_cca, beta=huber_beta, reduction="none")
                )
            )
        else:
            pep_err = (
                (d_cn - ref_cn) ** 2
                + 0.5 * ((d_can - ref_can) ** 2 + (d_cca - ref_cca) ** 2)
            )
        pep_w = pep_active.float() * w_b.unsqueeze(1)
        pep_loss = (pep_err * pep_w).sum() / pep_active.float().sum().clamp_min(1.0)
    else:
        pep_valid = torch.zeros((B, 0), dtype=torch.bool, device=pred_bb.device)
        pep_loss = pred_bb.new_zeros(())

    # 3. Non-bonded CA steric clash penalty (< 3.2 A; exempts only true covalently bonded neighbors)
    ca = pred_bb[:, :, 1, :]  # [B, N, 3]
    dist = torch.cdist(ca, ca)  # [B, N, N]
    bonded_adj = torch.zeros((B, N, N), dtype=torch.bool, device=ca.device)
    if N > 1:
        step_idx = torch.arange(N - 1, device=ca.device)
        bonded_adj[:, step_idx, step_idx + 1] = pep_valid
        bonded_adj[:, step_idx + 1, step_idx] = pep_valid
    self_eye = torch.eye(N, dtype=torch.bool, device=ca.device).unsqueeze(0)
    non_bonded = ~(self_eye | bonded_adj)
    pair_valid = valid_mask.unsqueeze(1) & valid_mask.unsqueeze(2) & non_bonded
    pair_active = (refine_mask.unsqueeze(1) | refine_mask.unsqueeze(2)) & pair_valid
    clash = F.relu(3.2 - dist) ** 2
    pair_w = pair_active.float() * w_b[:, None, None]
    clash_loss = (clash * pair_w).sum() / pair_active.float().sum().clamp_min(1.0)
    if _DEBUG_PARTS is not None:
        _DEBUG_PARTS.update(
            bond=float(bond_loss.detach()), pep=float(pep_loss.detach()), clash=float(clash_loss.detach())
        )
    return bond_loss + peptide_bond_weight * pep_loss + 0.5 * clash_loss


@torch.no_grad()
def build_gt_interface_mask(
    gt_bb: torch.Tensor,
    chain_type: torch.Tensor,
    valid_mask: torch.Tensor,
    cutoff: float = 10.0,
) -> torch.Tensor:
    """Build native (GT-only) Ab-Ag interface mask for unbiased backbone iRMSD evaluation.

    Following DockQ's 10.0 A native interface criterion adapted to 5-atom backbone+virtual-CB
    representations `(N, CA, C, O, CB)`, a residue belongs to the native interface iff at least
    one of its 5 backbone/CB atoms lies within `cutoff` Angstroms of any partner-chain (`Ab` vs `Ag`)
    backbone/CB atom in `gt_bb`. Strictly independent of decoy poses or predicted `fine_mask`.
    """
    B, N, _, _ = gt_bb.shape
    cb_gt = build_virtual_cb(gt_bb).unsqueeze(-2)  # [B, N, 1, 3]
    atoms5 = torch.cat([gt_bb, cb_gt], dim=-2)     # [B, N, 5, 3]

    inter_chain = chain_type.unsqueeze(2) != chain_type.unsqueeze(1)  # [B, N, N]
    valid_pair = valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1) & inter_chain

    flat = atoms5.reshape(B, N * 5, 3)
    res_pair_dist = torch.cdist(flat, flat).reshape(B, N, 5, N, 5).amin(dim=(2, 4))
    res_pair_dist = res_pair_dist.masked_fill(~valid_pair, 1e6)
    min_inter_dist = res_pair_dist.amin(dim=-1)  # [B, N]
    iface = (min_inter_dist < cutoff) & valid_mask

    # Guard against degenerate Kabsch SVD (<4 residues) in pathological distant synthetic inputs
    for b in range(B):
        if int(iface[b].sum().item()) < 4 and int(valid_mask[b].sum().item()) >= 4:
            k = min(8, int(valid_mask[b].sum().item()))
            masked_d = min_inter_dist[b].masked_fill(~valid_mask[b], 1e7)
            topk_idx = torch.topk(masked_d, k=k, largest=False).indices
            iface[b, topk_idx] = True
    return iface


@torch.no_grad()
def compute_irmsd(
    pred_bb: torch.Tensor,
    gt_bb: torch.Tensor,
    interface_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute backbone interface RMSD (N, CA, C, O) after Kabsch superposition on `interface_mask`.

    Note: Pass `build_gt_interface_mask(gt_bb, chain_type, valid_mask)` as `interface_mask` during
    validation/benchmarking so interface membership depends solely on the native complex (not decoys).
    """
    B, N, A, _ = pred_bb.shape
    atom_mask = interface_mask.unsqueeze(-1).expand(B, N, A).reshape(B, N * A)
    mob = pred_bb.reshape(B, N * A, 3)
    tgt = gt_bb.reshape(B, N * A, 3)
    R, t = kabsch_transform(mob, tgt, mask=atom_mask)
    aligned = apply_se3(mob, R, t)
    sq_err = ((aligned - tgt) ** 2).sum(dim=-1) * atom_mask.float()
    denom = atom_mask.float().sum(dim=-1).clamp_min(1.0)
    return torch.sqrt(sq_err.sum(dim=-1) / denom)


@torch.no_grad()
def compute_anchor_rmsd(
    pred_bb: torch.Tensor,
    gt_bb: torch.Tensor,
    anchor_mask: torch.Tensor,
    eval_mask: torch.Tensor,
) -> torch.Tensor:
    """Superimpose on conserved anchor CA atoms, then measure backbone RMSD on eval_mask (e.g. CDRs)."""
    B, N, A, _ = pred_bb.shape
    R, t = kabsch_transform(pred_bb[:, :, 1, :], gt_bb[:, :, 1, :], mask=anchor_mask)
    aligned = apply_se3(pred_bb, R, t)
    atom_eval = eval_mask.unsqueeze(-1).expand(B, N, A).reshape(B, N * A)
    sq_err = ((aligned.reshape(B, N * A, 3) - gt_bb.reshape(B, N * A, 3)) ** 2).sum(dim=-1)
    sq_err = sq_err * atom_eval.float()
    denom = atom_eval.float().sum(dim=-1).clamp_min(1.0)
    return torch.sqrt(sq_err.sum(dim=-1) / denom)


@torch.no_grad()
def compute_fnat(
    pred_bb: torch.Tensor,
    gt_bb: torch.Tensor,
    chain_type: torch.Tensor,
    valid_mask: torch.Tensor,
    contact_cutoff: float = 8.0,
) -> torch.Tensor:
    """Compute backbone-level virtual-C_beta contact recovery (`cb_fnat` at 8.0 A, NOT full-atom CAPRI 5 A fnat)."""
    cb_pred = build_virtual_cb(pred_bb)  # [B, N, 3]
    cb_gt = build_virtual_cb(gt_bb)      # [B, N, 3]

    inter_chain = (chain_type.unsqueeze(2) != chain_type.unsqueeze(1))
    valid_pair = valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1) & inter_chain

    native_contacts = (torch.cdist(cb_gt, cb_gt) < contact_cutoff) & valid_pair
    pred_contacts = (torch.cdist(cb_pred, cb_pred) < contact_cutoff) & valid_pair

    recovered = (native_contacts & pred_contacts).float().sum(dim=(1, 2))
    total_native = native_contacts.float().sum(dim=(1, 2)).clamp_min(1.0)
    return recovered / total_native


def _so3_exp_batch(rotvec: torch.Tensor) -> torch.Tensor:
    """Rodrigues SO(3) exponential map `[..., 3] -> [..., 3, 3]` with finite zero-norm gradients."""
    x, y, z = rotvec.unbind(dim=-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(*rotvec.shape[:-1], 3, 3)
    eye = torch.eye(3, dtype=rotvec.dtype, device=rotvec.device)
    angle = torch.sqrt(rotvec.square().sum(dim=-1) + 1e-12)[..., None, None]
    import math
    return eye + torch.sinc(angle / math.pi) * skew + (
        0.5 * torch.sinc(angle / (2.0 * math.pi)).square()
    ) * (skew @ skew)


@torch.no_grad()
def compute_epitope_rigid_target(
    x0_clean: torch.Tensor,
    x1_gt: torch.Tensor,
    chain_type: torch.Tensor,
    gt_mask: torch.Tensor,
    cutoff: float = 10.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute epitope-anchored rigidly docked Ag target via Kabsch on `(chain_type==1) & gt_iface`."""
    B = x0_clean.shape[0]
    gt_iface = build_gt_interface_mask(x1_gt, chain_type, gt_mask, cutoff=cutoff)
    ep_mask = (chain_type == 1) & gt_mask & gt_iface
    ag_all = (chain_type == 1) & gt_mask
    for b in range(B):
        if int(ep_mask[b].sum().item()) < 4 and int(ag_all[b].sum().item()) >= 3:
            ep_mask[b] = ag_all[b]
    has_ag_rigid = ep_mask.sum(dim=-1) >= 3
    R_ag, t_ag = kabsch_transform(x0_clean[:, :, 1, :], x1_gt[:, :, 1, :], mask=ep_mask)
    x0_rot = apply_se3(x0_clean, R_ag, t_ag)
    ag_sel = (chain_type == 1)[:, :, None, None] & has_ag_rigid[:, None, None, None]
    x0_ag_docked = torch.where(ag_sel, x0_rot, x0_clean)
    return x0_ag_docked, has_ag_rigid, ep_mask


def compute_interface_fape_all5(
    pred_bb: torch.Tensor,
    target_bb: torch.Tensor,
    frame_mask: torch.Tensor,
    point_mask: torch.Tensor,
    clamp_dist: float = 10.0,
    length_scale: float = 10.0,
    eps: float = 1e-4,
    chain_type: Optional[torch.Tensor] = None,
    inter_chain_weight: float = 3.0,
    sample_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """All-5-atom `(N, CA, C, O, virtual-CB)` Frame-Aligned Point Error compacted on active residues."""
    B, N, _, _ = pred_bb.shape
    R_pred, t_pred = backbone_frames(pred_bb)
    R_tgt, t_tgt = backbone_frames(target_bb)
    cb_pred = build_virtual_cb(pred_bb).unsqueeze(-2)
    cb_tgt = build_virtual_cb(target_bb).unsqueeze(-2)
    pts_pred = torch.cat([pred_bb, cb_pred], dim=-2)  # [B, N, 5, 3]
    pts_tgt = torch.cat([target_bb, cb_tgt], dim=-2)  # [B, N, 5, 3]

    act = (frame_mask | point_mask)
    m_counts = act.sum(dim=1)
    m_max = max(1, int(m_counts.max().item()))
    dev = pred_bb.device

    idx_m = torch.zeros((B, m_max), dtype=torch.long, device=dev)
    fm_m = torch.zeros((B, m_max), dtype=torch.bool, device=dev)
    pm_m = torch.zeros((B, m_max), dtype=torch.bool, device=dev)
    ct_m = torch.zeros((B, m_max), dtype=torch.long, device=dev)
    for b in range(B):
        nz = torch.nonzero(act[b], as_tuple=False).squeeze(-1)
        k = min(nz.numel(), m_max)
        if k > 0:
            sel = nz[:k]
            idx_m[b, :k] = sel
            fm_m[b, :k] = frame_mask[b, sel]
            pm_m[b, :k] = point_mask[b, sel]
            if chain_type is not None:
                ct_m[b, :k] = chain_type[b, sel]

    b_idx = torch.arange(B, device=dev).unsqueeze(1)
    Rp = R_pred[b_idx, idx_m]    # [B, M, 3, 3]
    tp = t_pred[b_idx, idx_m]    # [B, M, 3]
    pp = pts_pred[b_idx, idx_m]  # [B, M, 5, 3]
    Rt = R_tgt[b_idx, idx_m]
    tt = t_tgt[b_idx, idx_m]
    pt = pts_tgt[b_idx, idx_m]

    diff_p = pp[:, None, :, :, :] - tp[:, :, None, None, :]
    loc_p = torch.einsum("bfpak,bfkc->bfpac", diff_p, Rp)
    diff_t = pt[:, None, :, :, :] - tt[:, :, None, None, :]
    loc_t = torch.einsum("bfpak,bfkc->bfpac", diff_t, Rt)

    err = torch.sqrt(((loc_p - loc_t) ** 2).sum(dim=-1) + eps)
    err = (torch.clamp(err, max=clamp_dist) / length_scale).mean(dim=-1)  # [B, M, M]

    pair_mask = fm_m.float().unsqueeze(2) * pm_m.float().unsqueeze(1)
    if chain_type is not None and inter_chain_weight != 1.0:
        inter = ct_m.unsqueeze(2) != ct_m.unsqueeze(1)
        pair_mask = pair_mask * torch.where(inter, pred_bb.new_tensor(float(inter_chain_weight)), pred_bb.new_tensor(1.0))
    if sample_weights is not None:
        pair_mask = pair_mask * sample_weights.to(dtype=pair_mask.dtype, device=dev).view(B, 1, 1)
    return (err * pair_mask).sum() / pair_mask.sum().clamp_min(1.0)


def compute_interchain_clash5_loss(
    pred_bb: torch.Tensor,
    chain_type: torch.Tensor,
    valid_mask: torch.Tensor,
    aatype: torch.Tensor,
    fine_mask: torch.Tensor,
    sample_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """5-atom inter-chain steric clash wall normalized by `max(N_iface, 1)` (NOT O(N^2))."""
    B = pred_bb.shape[0]
    dev = pred_bb.device
    atoms5 = torch.cat([pred_bb, build_virtual_cb(pred_bb).unsqueeze(-2)], dim=-2)  # [B, N, 5, 3]
    has_cb = valid_mask & (aatype != 5) & (aatype < 20)

    # Crystal-calibrated CrysA 5x5 threshold matrix for (N, CA, C, O, CB)
    T5 = pred_bb.new_full((5, 5), 2.95)
    T5[0, 3] = 2.55
    T5[3, 0] = 2.55
    T5[1, 1] = 3.55
    T5[4, :4] = 3.00
    T5[:4, 4] = 3.00
    T5[4, 4] = 3.20

    per_b = []
    for b in range(B):
        ab_m = (chain_type[b] == 0) & valid_mask[b]
        ag_m = (chain_type[b] == 1) & valid_mask[b]
        if (not ab_m.any()) or (not ag_m.any()):
            per_b.append(pred_bb.new_zeros(()))
            continue
        a_ab_all = atoms5[b, ab_m]  # [Na, 5, 3]
        a_ag_all = atoms5[b, ag_m]  # [Nb, 5, 3]
        with torch.no_grad():
            d_ca_pre = torch.cdist(a_ab_all[:, 1], a_ag_all[:, 1])
            near_ab = (d_ca_pre < 14.0).any(dim=1)
            near_ag = (d_ca_pre < 14.0).any(dim=0)
        if (not near_ab.any()) or (not near_ag.any()):
            per_b.append(pred_bb.new_zeros(()))
            continue
        a_ab = a_ab_all[near_ab]
        a_ag = a_ag_all[near_ag]
        na, nb = a_ab.shape[0], a_ag.shape[0]
        d = torch.sqrt(
            ((a_ab[:, None, :, None, :] - a_ag[None, :, None, :, :]).square().sum(dim=-1)) + 1e-12
        )  # [Na_near, Nb_near, 5, 5]
        cb_ab = has_cb[b, ab_m][near_ab]
        cb_ag = has_cb[b, ag_m][near_ag]
        row_ok = torch.ones((na, 5), dtype=torch.bool, device=dev)
        row_ok[:, 4] = cb_ab
        col_ok = torch.ones((nb, 5), dtype=torch.bool, device=dev)
        col_ok[:, 4] = cb_ag
        pm = row_ok[:, None, :, None] & col_ok[None, :, None, :]
        viol = F.relu(T5.view(1, 1, 5, 5) - d) * pm.float()
        n_iface = fine_mask[b].float().sum().clamp_min(1.0)
        per_b.append(viol.square().sum() / n_iface)

    stacked = torch.stack(per_b)
    if sample_weights is not None:
        sw = sample_weights.to(dtype=stacked.dtype, device=dev)
        return (stacked * sw).sum() / sw.sum().clamp_min(1.0)
    return stacked.mean()


@torch.no_grad()
def augment_antigen_se3(
    x0_clean: torch.Tensor,
    chain_type: torch.Tensor,
    valid_mask: torch.Tensor,
    prob: float = 0.80,
    rad_min: float = -0.8,
    rad_max: float = 0.5,
    tan_std: float = 1.2,
    rot_deg: float = 8.0,
    iface_cutoff: float = 12.0,
) -> torch.Tensor:
    """Apply bidirectional epitope-pivoted SE(3) rigid perturbation to antigen (`chain_type==1`)."""
    import math
    if prob <= 0.0:
        return x0_clean
    B, N, _, _ = x0_clean.shape
    dev = x0_clean.device
    out = x0_clean.clone()
    cb = build_virtual_cb(x0_clean)
    d_cb = torch.cdist(cb, cb)
    inter = chain_type.unsqueeze(2) != chain_type.unsqueeze(1)
    valid_pair = valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1) & inter
    min_inter = d_cb.masked_fill(~valid_pair, 1e6).min(dim=-1).values
    iface = (min_inter < iface_cutoff) & valid_mask

    rot_rad = rot_deg * (math.pi / 180.0)
    for b in range(B):
        if float(torch.rand((), device=dev).item()) >= prob:
            continue
        ab = (chain_type[b] == 0) & iface[b]
        ag = (chain_type[b] == 1) & iface[b]
        if not ab.any():
            ab = (chain_type[b] == 0) & valid_mask[b]
        if not ag.any():
            ag = (chain_type[b] == 1) & valid_mask[b]
        if (not ab.any()) or (not ag.any()):
            continue

        c_ab = x0_clean[b, ab, 1, :].mean(dim=0)
        p_ep = x0_clean[b, ag, 1, :].mean(dim=0)
        diff = p_ep - c_ab
        u_rad = diff / torch.sqrt(diff.square().sum() + 1e-12)

        delta_r = rad_min + (rad_max - rad_min) * float(torch.rand((), device=dev).item())
        g_tan = torch.randn(3, device=dev, dtype=x0_clean.dtype) * tan_std
        delta_t = delta_r * u_rad + (g_tan - (g_tan * u_rad).sum() * u_rad)

        omega = torch.randn(3, device=dev, dtype=x0_clean.dtype) * rot_rad
        R_aug = _so3_exp_batch(omega)

        ag_sel = (chain_type[b] == 1) & valid_mask[b]
        x_ag = out[b, ag_sel]  # [Nag, 4, 3]
        x_ag_rot = torch.matmul(x_ag - p_ep.view(1, 1, 3), R_aug.transpose(-2, -1)) + p_ep.view(1, 1, 3) + delta_t.view(1, 1, 3)
        out[b, ag_sel] = x_ag_rot
    return out


@torch.no_grad()
def sample_gt_basin_input(
    x0_clean: torch.Tensor,
    x1_gt: torch.Tensor,
    chain_type: torch.Tensor,
    cdr_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    gt_mask: torch.Tensor,
    peptide_bond_mask: Optional[torch.Tensor] = None,
    prob: float = 0.15,
    rigid_trans: float = 0.6,
    rigid_rot_deg: float = 4.0,
    flex_trans: float = 0.20,
    flex_rot_deg: float = 3.0,
) -> torch.Tensor:
    """Create covalent-valid near-native starting basin on complete-GT samples only."""
    import math
    if prob <= 0.0:
        return x0_clean
    from dhn_jit.geometry.residue_frame import apply_peptide_guidance, decode_residue_frame_update

    B = x0_clean.shape[0]
    dev = x0_clean.device
    full_gt = (gt_mask == valid_mask).all(dim=1)
    pick = full_gt & (torch.rand(B, device=dev) < prob)
    if not pick.any():
        return x0_clean

    gt_iface = build_gt_interface_mask(x1_gt, chain_type, gt_mask, cutoff=10.0) & valid_mask
    act = (gt_iface | cdr_mask) & valid_mask

    rot_f = flex_rot_deg * (math.pi / 180.0)
    upd = torch.cat([
        torch.randn((*x1_gt.shape[:2], 3), device=dev, dtype=x1_gt.dtype) * flex_trans,
        torch.randn((*x1_gt.shape[:2], 3), device=dev, dtype=x1_gt.dtype) * rot_f,
    ], dim=-1)
    perturbed = decode_residue_frame_update(x1_gt, x1_gt, upd, act, valid_mask, peptide_bond_mask)
    if peptide_bond_mask is not None:
        perturbed = apply_peptide_guidance(perturbed, act, valid_mask, peptide_bond_mask, 0.30)
        perturbed = apply_peptide_guidance(perturbed, act, valid_mask, peptide_bond_mask, 0.30)
        perturbed = decode_residue_frame_update(perturbed, x1_gt, torch.zeros_like(upd), act, valid_mask, peptide_bond_mask)

    perturbed = augment_antigen_se3(
        perturbed,
        chain_type=chain_type,
        valid_mask=valid_mask,
        prob=1.0,
        rad_min=-rigid_trans,
        rad_max=rigid_trans,
        tan_std=0.5 * rigid_trans,
        rot_deg=rigid_rot_deg,
        iface_cutoff=12.0,
    )
    return torch.where(pick[:, None, None, None], perturbed, x0_clean)
