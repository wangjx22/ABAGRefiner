"""Decode FlowAB-style residue frames to N, Cα, C, O coordinates."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from dhn_jit.geometry.se3 import backbone_frames


_N_CA = 1.458
_CA_C = 1.525
_C_O = 1.231
_N_CA_C = math.radians(111.2)
_CA_C_O = math.radians(120.8)
_EPS = 1e-6


def _rotation_exp(rotvec: torch.Tensor, eye: torch.Tensor) -> torch.Tensor:
    """SO(3) exponential map with the analytic limits at zero rotation."""
    x, y, z = rotvec.unbind(dim=-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1)
    skew = skew.reshape(*rotvec.shape[:-1], 3, 3)
    angle = torch.sqrt(rotvec.square().sum(dim=-1) + 1e-12)[..., None, None]
    return eye + torch.sinc(angle / math.pi) * skew + (
        0.5 * torch.sinc(angle / (2 * math.pi)).square()
    ) * (skew @ skew)


def decode_residue_frame_update(
    coords: torch.Tensor,
    reference: torch.Tensor,
    update: torch.Tensor,
    active_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    peptide_bond_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode [B, N, 6] local Cα translations (Å) and rotation vectors (rad).

    The reference (aligned decoy 0) supplies a frame if the current N/Cα/C
    positions are degenerate. True peptide bonds give the oxygen direction from
    the updated Cα_i/C_i and N_(i+1), including when N_(i+1) is frozen. At chain
    breaks or with no bond metadata, retain the local carbonyl azimuth.
    """
    active = (active_mask & valid_mask)[..., None, None]
    dtype = torch.float64 if coords.dtype == torch.float64 else torch.float32
    with torch.amp.autocast(device_type=coords.device.type, enabled=False):
        valid_atoms = valid_mask[..., None, None]
        bb = torch.where(valid_atoms, coords.to(dtype), 0.0)
        ref = torch.where(valid_atoms, reference.to(dtype), 0.0)
        eye = torch.eye(3, dtype=dtype, device=coords.device)
        base, ca = backbone_frames(bb)
        ref_base, _ = backbone_frames(ref)
        has_base = base[..., 2].square().sum(dim=-1) > 0.5
        has_ref = ref_base[..., 2].square().sum(dim=-1) > 0.5
        fallback = torch.where(has_ref[..., None, None], ref_base, eye)
        base = torch.where(has_base[..., None, None], base, fallback)
        # Restore orthogonality even if the Gram–Schmidt input was nearly collinear.
        axis_x = F.normalize(base[..., 0], dim=-1)
        axis_z = F.normalize(base[..., 2], dim=-1)
        base = torch.stack((axis_x, torch.linalg.cross(axis_z, axis_x), axis_z), dim=-1)

        shift, rotvec = update.to(dtype).split(3, dim=-1)
        ca = ca + (base @ shift.unsqueeze(-1)).squeeze(-1)
        frame = base @ _rotation_exp(rotvec, eye)
        axis_x, axis_y = frame[..., 0], frame[..., 1]
        c = ca + _CA_C * axis_x
        n = ca + _N_CA * (math.cos(_N_CA_C) * axis_x + math.sin(_N_CA_C) * axis_y)
        n_ca_c = torch.where(active, torch.stack((n, ca, c), dim=-2), bb[..., :3, :])

        # Azimuth of the source oxygen about the Cα–C bond, in the residue frame.
        source = torch.where(has_base[..., None, None], bb, ref)
        c_to_o = source[..., 3, :] - source[..., 2, :]
        azimuth = (base[..., 1:].transpose(-2, -1) @ c_to_o.unsqueeze(-1)).squeeze(-1)
        azimuth_valid = azimuth.norm(dim=-1, keepdim=True) > _EPS
        o_perp = (frame[..., 1:] @ F.normalize(azimuth, dim=-1, eps=_EPS).unsqueeze(-1)).squeeze(-1)
        o_perp = torch.where(azimuth_valid, o_perp, -axis_y)
        if peptide_bond_mask is not None:
            next_n = n_ca_c[:, 1:, 0] - c[:, :-1]
            axis = axis_x[:, :-1]
            # Place O on the opposite side of Cα–C from the next N, in the peptide plane.
            away_from_n = (next_n * axis).sum(dim=-1, keepdim=True) * axis - next_n
            bonded = peptide_bond_mask.bool() & valid_mask[:, :-1] & valid_mask[:, 1:]
            bonded = bonded[..., None] & (away_from_n.norm(dim=-1, keepdim=True) > _EPS)
            peptide_perp = torch.where(
                bonded, F.normalize(away_from_n, dim=-1, eps=_EPS), o_perp[:, :-1]
            )
            o_perp = torch.cat((peptide_perp, o_perp[:, -1:]), dim=1)

        o = c + _C_O * (-math.cos(_CA_C_O) * axis_x + math.sin(_CA_C_O) * o_perp)
        decoded = torch.cat((n_ca_c, o.unsqueeze(-2)), dim=-2).to(coords.dtype)
    return torch.where(active, decoded, coords)


def _trans_peptide_distances() -> tuple[float, float, float, float]:
    """FlowAB Appendix B targets using this decoder's N–Cα and Cα–C lengths."""
    cn = 1.32
    ca_c_n = math.radians(114.0)
    c_n_ca = math.radians(123.0)
    # In the trans plane, C_i=(0, 0), N_j=(cn, 0), with Cα atoms on opposite sides.
    left_x = _CA_C * math.cos(ca_c_n)
    left_y = _CA_C * math.sin(ca_c_n)
    right_x = cn - _N_CA * math.cos(c_n_ca)
    right_y = -_N_CA * math.sin(c_n_ca)
    return (
        math.hypot(left_x - right_x, left_y - right_y),
        cn,
        math.hypot(left_x - cn, left_y),
        math.hypot(right_x, right_y),
    )


_TRANS_PEPTIDE_DISTANCES = _trans_peptide_distances()


def apply_peptide_guidance(
    coords: torch.Tensor,
    active_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    peptide_bond_mask: torch.Tensor,
    step_size: float,
) -> torch.Tensor:
    """Take one step down the four-distance harmonic potential in frame coordinates.

    The net force moves Cα and the torque about Cα rotates the residue. A frozen
    neighbor can exert a force without moving. The state need not already have
    ideal intra-residue geometry because the correction itself is rigid.
    """
    if step_size == 0.0 or coords.size(1) < 2:
        return coords

    active = active_mask & valid_mask
    bonded = peptide_bond_mask.bool() & valid_mask[:, :-1] & valid_mask[:, 1:]
    bonded = bonded & (active[:, :-1] | active[:, 1:])
    pair_mask = bonded[..., None, None]
    ca = coords[..., 1:2, :]
    # Cα_i–Cα_j, C_i–N_j, Cα_i–N_j, C_i–Cα_j, with j=i+1.
    left = coords[:, :-1, [1, 2, 1, 2], :]
    right = coords[:, 1:, [1, 0, 0, 1], :]
    displacement = torch.where(pair_mask, left - right, 0.0)
    distance = displacement.norm(dim=-1, keepdim=True)
    target = coords.new_tensor(_TRANS_PEPTIDE_DISTANCES).unsqueeze(-1)
    # For E = 1/2 sum (d - target)^2, the right atom has the opposite force.
    force = -(distance - target) * displacement / distance.clamp_min(_EPS)
    left_arm = torch.where(pair_mask, left - ca[:, :-1], 0.0)
    right_arm = torch.where(pair_mask, right - ca[:, 1:], 0.0)
    net_force = force.sum(dim=-2)
    left_torque = torch.cross(left_arm, force, dim=-1).sum(dim=-2)
    right_torque = torch.cross(right_arm, -force, dim=-1).sum(dim=-2)
    translation = F.pad(net_force, (0, 0, 0, 1)) - F.pad(net_force, (0, 0, 1, 0))
    rotation = F.pad(left_torque, (0, 0, 0, 1)) + F.pad(right_torque, (0, 0, 1, 0))

    # Cap a single correction at 0.25 Å and 0.25 rad with one scale per residue.
    max_norm = torch.maximum(translation.norm(dim=-1), rotation.norm(dim=-1))
    limits = torch.finfo(max_norm.dtype)
    step_cap = 0.25 / max_norm.clamp_min(limits.tiny)
    scale = step_cap.clamp_max(min(step_size, limits.max)).unsqueeze(-1)
    rotvec = rotation * scale
    eye = torch.eye(3, dtype=coords.dtype, device=coords.device)
    rot = _rotation_exp(rotvec, eye)
    corrected = (coords - ca) @ rot.transpose(-2, -1) + ca + (translation * scale).unsqueeze(-2)
    update_mask = active & (F.pad(bonded, (0, 1)) | F.pad(bonded, (1, 0)))
    return torch.where(update_mask[..., None, None], corrected, coords)
