"""AllostericEquiRefiner: Interface-Outward Coupled Full-Structure SE(3)-Equivariant Refiner.

Implements three competing full-structure ("interface-first, coupled outward propagation" / "牵一发而动全身")
mechanisms unified behind a common multi-domain rigid + Zone-0 EquiFrame frontend (`--arch-mode`):
  1. `senm`:      Screened coupled-se(3) anisotropic elastic network over all N residues (Block-Jacobi PCG).
  2. `wavefront`: Progressive contact-shell SE(3)-equivariant kinematic-elastic wavefront GNN (`W=3` waves).
  3. `cpk_hinge`: Stem-hinged raised-cosine loop lever + inextensible Cα Newton-SHAKE + peptide-unit crankshaft ANM.

Key fixes over legacy FR-D1 (`FlexPhysicsFrameHead` + `decode_residue_frame_update`):
  - Exact step-0 input bond/angle preservation (`reconstruct_exact_rigid_frames`, zero idealization overwrite, cis-Pro safe).
  - Multi-subunit co-docking (`VH` anchor gauge + `VL` Fv-tilt + interface-masked `Ag` rigid pose).
  - Post-rigid analytical 5-atom CrysA clash refresh (`T5 = [3.06, 2.66, 3.61, 3.05, 3.30]`) before flexible waves.
  - Complete sequence de-identification outside Zone 0 (`shell_id >= 1` is 100% AA-blind; role-stratified Zone-0 dropout).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from dhn_jit.geometry.se3 import (
    _so3_exp_batch,
    backbone_frames,
    build_gt_interface_mask,
    build_virtual_cb,
)
from dhn_jit.models.equiframe_refiner import (
    EquiFrameBlock,
    RMSNorm,
    RigidAgEquiHead,
    _dihedral_cos_sin,
    _rbf,
    _safe_norm_vec,
)
from dhn_jit.models.nextgen_equi_modules import (
    FastPhysicalModulatorBank,
    GaussianImpulsePolicyHead,
    MetaLineSearchController,
    OpenDDEShapeCompModule,
    compute_self_supervised_phys_loss_per_sample,
)

# 5 coarse biophysical steric AA classes used to mask dropped Zone-0 tokens without destroying backbone steric prior:
# A C D E F G H I K L M N P Q R S T V W Y -> 0:GLY(5), 1:PRO(12), 2:SmallPolar(A,C,N,S,T), 3:Hydrophobic/Arom(F,I,L,M,V,W,Y), 4:Charged(D,E,H,K,R,Q)
_COARSE_AA_TABLE = [
    24, 24, 26, 26, 25,  # A, C, D, E, F
    22, 26, 25, 26, 25,  # G, H, I, K, L
    25, 24, 23, 26, 26,  # M, N, P, Q, R
    24, 24, 25, 25, 25,  # S, T, V, W, Y
    20, 21,              # UNK, PAD
]


def _norm_vec_tanh(v: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    n = torch.sqrt(v.square().sum(dim=-1, keepdim=True) + 1e-12)
    return v * (torch.tanh(n / scale) / n)


def reconstruct_exact_rigid_frames(
    coords: torch.Tensor,  # [B, N, 4, 3]
    u_world: torch.Tensor, # [B, N, 3] CA shift in world frame
    theta_w: torch.Tensor, # [B, N, 3] rotation vector in world frame
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Apply per-residue rigid SE(3) transforms `(u_world, theta_w)` preserving EXACT intra-residue geometry.

    Unlike `decode_residue_frame_update`, setting `u_world == 0, theta_w == 0` recovers `coords` identically
    (`||out - coords||_inf < 1e-7 A`) for both canonical residues and strained/cis-Pro conformations.
    """
    with torch.amp.autocast(device_type=coords.device.type, enabled=False):
        c32 = coords.float()
        ca = c32[:, :, 1:2, :]  # [B, N, 1, 3]
        lever = c32 - ca        # [B, N, 4, 3]
        R_inc = _so3_exp_batch(theta_w.float())  # [B, N, 3, 3]
        rot_lever = torch.einsum("bnac,bnxc->bnax", lever, R_inc)
        out = ca + rot_lever + u_world.float().unsqueeze(-2)
        return torch.where(valid_mask[:, :, None, None], out, c32)


def apply_relative_peptide_closure(
    coords: torch.Tensor,       # [B, N, 4, 3]
    ref_coords: torch.Tensor,   # [B, N, 4, 3] (typically x_macro)
    peptide_bond_mask: Optional[torch.Tensor],
    valid_mask: torch.Tensor,
    step_size: torch.Tensor | float = 0.25,
    n_steps: int = 2,
) -> torch.Tensor:
    """Reference-relative harmonic 4-distance rigid-residue closure (`C-N, CA-N, C-CA, CA-CA`).

    Preserves decoy/AF3 trans (`~3.80 A`) AND cis-Pro (`~2.95 A`) peptide geometry identically at `coords == ref_coords`.
    """
    if peptide_bond_mask is None or coords.shape[1] < 2:
        return coords
    with torch.amp.autocast(device_type=coords.device.type, enabled=False):
        c = coords.float()
        ref = ref_coords.float()
        bonded = peptide_bond_mask.bool() & valid_mask[:, :-1] & valid_mask[:, 1:]
        if not bonded.any():
            return c
        ref_l = ref[:, :-1, [1, 2, 1, 2], :]  # CA_i, C_i, CA_i, C_i
        ref_r = ref[:, 1:, [1, 0, 0, 1], :]   # CA_j, N_j, N_j, CA_j
        tgt = torch.sqrt((ref_l - ref_r).square().sum(dim=-1, keepdim=True) + 1e-12).detach()

        pair_m = bonded[..., None, None]
        eye = torch.eye(3, dtype=torch.float32, device=c.device)
        ss = step_size if torch.is_tensor(step_size) else c.new_tensor(float(step_size))
        for _ in range(max(1, int(n_steps))):
            ca = c[:, :, 1:2, :]
            left = c[:, :-1, [1, 2, 1, 2], :]
            right = c[:, 1:, [1, 0, 0, 1], :]
            disp = torch.where(pair_m, left - right, 0.0)
            dist = torch.sqrt(disp.square().sum(dim=-1, keepdim=True) + 1e-12)
            force = -(dist - tgt) * disp / dist.clamp_min(1e-5)
            arm_l = torch.where(pair_m, left - ca[:, :-1], 0.0)
            arm_r = torch.where(pair_m, right - ca[:, 1:], 0.0)
            net_f = force.sum(dim=-2)
            trq_l = torch.linalg.cross(arm_l, force, dim=-1).sum(dim=-2)
            trq_r = torch.linalg.cross(arm_r, -force, dim=-1).sum(dim=-2)
            trans = F.pad(net_f, (0, 0, 0, 1)) - F.pad(net_f, (0, 0, 1, 0))
            rotv = F.pad(trq_l, (0, 0, 0, 1)) + F.pad(trq_r, (0, 0, 1, 0))
            # Soft norm cap at 0.25 A / 0.25 rad scaled by learned step_size
            mn = torch.maximum(
                torch.sqrt(trans.square().sum(dim=-1) + 1e-12),
                torch.sqrt(rotv.square().sum(dim=-1) + 1e-12),
            )
            sc = (ss * (0.25 / mn).clamp_max(1.0)).unsqueeze(-1)
            rot_m = _so3_exp_batch(rotv * sc)
            corr = torch.einsum("bnac,bnxc->bnax", c - ca, rot_m) + ca + (trans * sc).unsqueeze(-2)
            upd_m = valid_mask & (F.pad(bonded, (0, 1)) | F.pad(bonded, (1, 0)))
            c = torch.where(upd_m[:, :, None, None], corr, c)
        return c


@torch.no_grad()
def infer_subchains_and_roles(
    coords: torch.Tensor,               # [B, N, 4, 3]
    chain_type: torch.Tensor,           # [B, N]
    cdr_mask: torch.Tensor,             # [B, N]
    valid_mask: torch.Tensor,           # [B, N]
    peptide_bond_mask: Optional[torch.Tensor],
    chain_ids: Optional[Sequence[Sequence[str]]] = None,
) -> Dict[str, torch.Tensor]:
    """Deterministically partition Ab/Ag subchains (`VH=0, VL=1, Ag=2`) and 7 structural roles."""
    B, N, _, _ = coords.shape
    dev = coords.device
    sub_role = torch.full((B, N), 2, dtype=torch.long, device=dev)  # 0=VH(anchor), 1=VL, 2=Ag
    subunit_id = torch.zeros((B, N), dtype=torch.long, device=dev)
    role7 = torch.zeros((B, N), dtype=torch.long, device=dev)
    has_vl = torch.zeros((B, 1), dtype=torch.float32, device=dev)
    multi_ag = torch.zeros((B, 1), dtype=torch.float32, device=dev)

    ca = coords[:, :, 1, :].float()
    cb = build_virtual_cb(coords.float())
    d_cb = torch.cdist(cb, cb, compute_mode="donot_use_mm_for_euclid_dist")
    inter = (chain_type.unsqueeze(2) != chain_type.unsqueeze(1)) & valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1)
    d_inter_cb = d_cb.masked_fill(~inter, 1e6).amin(dim=-1)

    for b in range(B):
        vb = valid_mask[b]
        n_res = int(vb.sum().item())
        if n_res <= 0:
            continue
        # Partition contiguous residues into polypeptide chains
        segs: List[Tuple[int, int, int]] = []  # (start, end_excl, ct)
        if chain_ids is not None and len(chain_ids[b]) >= n_res:
            cids_b = chain_ids[b]
            s0 = 0
            for i in range(1, n_res + 1):
                split = (i == n_res) or (cids_b[i] != cids_b[s0]) or (int(chain_type[b, i].item()) != int(chain_type[b, s0].item()))
                if split:
                    segs.append((s0, i, int(chain_type[b, s0].item())))
                    s0 = i
        else:
            s0 = 0
            for i in range(1, n_res + 1):
                if i == n_res:
                    segs.append((s0, i, int(chain_type[b, s0].item())))
                    break
                same_ct = int(chain_type[b, i].item()) == int(chain_type[b, s0].item())
                pb_ok = True if peptide_bond_mask is None else bool(peptide_bond_mask[b, i - 1].item())
                ca_gap = float((ca[b, i] - ca[b, i - 1]).norm().item())
                if (not same_ct) or ((not pb_ok) and (ca_gap > 12.0)):
                    segs.append((s0, i, int(chain_type[b, s0].item())))
                    s0 = i

        ab_segs = [(s, e) for (s, e, t) in segs if t == 0]
        ag_segs = [(s, e) for (s, e, t) in segs if t == 1]

        # Canonical VH gauge: longest Ab segment (tie-break first Ab segment)
        if len(ab_segs) >= 1:
            vh_idx = max(range(len(ab_segs)), key=lambda idx: (ab_segs[idx][1] - ab_segs[idx][0], -idx))
        else:
            vh_idx = -1

        next_unit = 1
        for idx, (s, e) in enumerate(ab_segs):
            if idx == vh_idx:
                sub_role[b, s:e] = 0
                subunit_id[b, s:e] = 0
            else:
                sub_role[b, s:e] = 1
                subunit_id[b, s:e] = next_unit
                next_unit += 1
                has_vl[b, 0] = 1.0

        for idx, (s, e) in enumerate(ag_segs):
            sub_role[b, s:e] = 2
            subunit_id[b, s:e] = next_unit + idx
        if len(ag_segs) > 1:
            multi_ag[b, 0] = 1.0

        # Identify CDR islands on each Ab chain -> C-most island = CDR3
        cdr3_mask_b = torch.zeros(N, dtype=torch.bool, device=dev)
        cdrl3_mask_b = torch.zeros(N, dtype=torch.bool, device=dev)
        cdr12_mask_b = torch.zeros(N, dtype=torch.bool, device=dev)
        for idx, (s, e) in enumerate(ab_segs):
            runs: List[Tuple[int, int]] = []
            rs = None
            for pos in range(s, e + 1):
                in_c = (pos < e) and bool(cdr_mask[b, pos].item()) and bool(vb[pos].item())
                if in_c and rs is None:
                    rs = pos
                elif (not in_c) and rs is not None:
                    runs.append((rs, pos))
                    rs = None
            if runs:
                c3_s, c3_e = runs[-1]
                if idx == vh_idx:
                    cdr3_mask_b[c3_s:c3_e] = True
                else:
                    cdrl3_mask_b[c3_s:c3_e] = True
                for o_s, o_e in runs[:-1]:
                    cdr12_mask_b[o_s:o_e] = True

        # Assign 7 roles:
        # 0=Ab_FW, 1=CDR-H3, 2=CDR-H1/2, 3=CDR-L3, 4=CDR-L1/2+Vernier/Stem, 5=Ag_Epitope(<=10A), 6=Ag_Scaffold
        any_cdr_b = cdr_mask[b] & vb & (chain_type[b] == 0)
        stem_1d = F.max_pool1d(any_cdr_b.float().view(1, 1, N), kernel_size=5, stride=1, padding=2).view(N) > 0.5
        cdr3_any = cdr3_mask_b | cdrl3_mask_b
        if cdr3_any.any():
            d_c3 = torch.cdist(cb[b], cb[b, cdr3_any], compute_mode="donot_use_mm_for_euclid_dist").amin(dim=-1)
        else:
            d_c3 = torch.full((N,), 1e6, device=dev)
        vernier_b = vb & (chain_type[b] == 0) & (~any_cdr_b) & (stem_1d | (d_c3 < 6.0))

        r_b = torch.where(chain_type[b] == 0, torch.zeros_like(role7[b]), torch.full_like(role7[b], 6))
        ag_epi_b = vb & (chain_type[b] == 1) & (d_inter_cb[b] <= 10.0)
        r_b = torch.where(ag_epi_b, torch.full_like(r_b, 5), r_b)
        r_b = torch.where(vernier_b | ((sub_role[b] == 1) & cdr12_mask_b), torch.full_like(r_b, 4), r_b)
        r_b = torch.where((sub_role[b] == 0) & cdr12_mask_b, torch.full_like(r_b, 2), r_b)
        r_b = torch.where(cdrl3_mask_b, torch.full_like(r_b, 3), r_b)
        r_b = torch.where(cdr3_mask_b, torch.full_like(r_b, 1), r_b)
        role7[b] = r_b

    # Continuous distance from active binding locus (d_locus) & smooth shell compliance prior
    has_cdr3 = (role7 == 1) | (role7 == 3)
    d_cdr = torch.full((B, N), 1e6, device=dev)
    for b in range(B):
        cm = valid_mask[b] & (cdr_mask[b] | has_cdr3[b]) & (chain_type[b] == 0)
        if cm.any():
            d_cdr[b] = torch.cdist(ca[b], ca[b, cm], compute_mode="donot_use_mm_for_euclid_dist").amin(dim=-1)
    d_locus_ab = torch.clamp(torch.minimum(d_inter_cb - 8.0, d_cdr - 3.5), min=0.0)
    d_locus_ag = torch.clamp(d_inter_cb - 8.0, min=0.0)
    d_locus = torch.where(chain_type == 0, d_locus_ab, d_locus_ag)
    d_locus = torch.where((cdr_mask & (chain_type == 0)) | (d_inter_cb <= 8.0), torch.zeros_like(d_locus), d_locus)
    d_locus = torch.where(valid_mask, d_locus.clamp_max(60.0), torch.full_like(d_locus, 60.0))

    shell_id = torch.full((B, N), 3, dtype=torch.long, device=dev)
    shell_id = torch.where(d_locus <= 22.0, torch.full_like(shell_id, 2), shell_id)
    shell_id = torch.where(d_locus <= 10.0, torch.full_like(shell_id, 1), shell_id)
    is_z0_cand = valid_mask & ((d_inter_cb <= 12.0) | (cdr_mask & (chain_type == 0)) | (role7 == 4))
    shell_id = torch.where(is_z0_cand, torch.zeros_like(shell_id), shell_id)

    # Smooth compliance profile gamma0 in [0.05, 1.0]
    lam = torch.where(chain_type == 0, coords.new_tensor(8.0), coords.new_tensor(9.0))
    gamma_decay = 0.05 + 0.75 * torch.exp(-d_locus / lam)
    gamma0 = torch.where(role7 == 1, coords.new_tensor(1.0), gamma_decay)
    gamma0 = torch.where((role7 == 2) | (role7 == 3) | (role7 == 5), torch.maximum(gamma0, coords.new_tensor(0.85)), gamma0)
    gamma0 = torch.where(role7 == 4, torch.maximum(gamma0, coords.new_tensor(0.60)), gamma0)
    gamma0 = gamma0 * valid_mask.float()

    # Extract contiguous loop segments (CDRs + epitope loops) for Mode 3 raised-cosine arch hinges
    loop_arch = torch.zeros((B, N), dtype=torch.float32, device=dev)
    loop_seg_id = torch.full((B, N), -1, dtype=torch.long, device=dev)
    loop_stem_l = torch.zeros((B, N), dtype=torch.long, device=dev)
    loop_stem_r = torch.zeros((B, N), dtype=torch.long, device=dev)
    for b in range(B):
        vb = valid_mask[b]
        n_res = int(vb.sum().item())
        active_loop = vb & (((chain_type[b] == 0) & cdr_mask[b]) | ((chain_type[b] == 1) & (d_inter_cb[b] <= 7.5)))
        seg_cnt = 0
        s = None
        for pos in range(n_res + 1):
            same_unit = (pos < n_res) and (s is None or int(subunit_id[b, pos].item()) == int(subunit_id[b, s].item()))
            ok = (pos < n_res) and bool(active_loop[pos].item()) and same_unit
            if ok and s is None:
                s = pos
            elif (not ok) and s is not None:
                length = pos - s
                if length >= 3:
                    sl = max(0, s - 1) if (s > 0 and subunit_id[b, s - 1] == subunit_id[b, s]) else s
                    sr = min(n_res - 1, pos) if (pos < n_res and subunit_id[b, pos] == subunit_id[b, pos - 1]) else (pos - 1)
                    span = max(2, sr - sl)
                    for idx_p in range(s, pos):
                        tau = float(idx_p - sl) / float(span)
                        loop_arch[b, idx_p] = math.sin(math.pi * tau) ** 2
                        loop_seg_id[b, idx_p] = seg_cnt
                        loop_stem_l[b, idx_p] = sl
                        loop_stem_r[b, idx_p] = sr
                    seg_cnt += 1
                s = pos if (pos < n_res and bool(active_loop[pos].item())) else None

    return {
        "sub_role": sub_role,
        "subunit_id": subunit_id,
        "role7": role7,
        "has_vl": has_vl,
        "multi_ag": multi_ag,
        "d_inter_cb": d_inter_cb,
        "d_locus": d_locus,
        "shell_id": shell_id,
        "gamma0": gamma0,
        "loop_arch": loop_arch,
        "loop_seg_id": loop_seg_id,
        "loop_stem_l": loop_stem_l,
        "loop_stem_r": loop_stem_r,
    }


def compute_post_rigid_clash_local(
    coords: torch.Tensor,     # [B, N, 4, 3]
    chain_type: torch.Tensor, # [B, N]
    valid_mask: torch.Tensor, # [B, N]
    aatype: torch.Tensor,     # [B, N]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fast differentiable 5-atom CrysA post-rigid refresh: returns `(ff_clash16 [B, N, 16], f_clash_w [B, N, 4, 3])`.

    Uses crystal-calibrated threshold matrix T5 = [3.06 BB, 2.66 N-O, 3.61 CA, 2.80 CB-BB, 3.15 CB-CB].
    """
    B, N = coords.shape[:2]
    dev = coords.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        with torch.enable_grad():
            x_req = coords.detach().float().clone().requires_grad_(True)
            atoms5 = torch.cat([x_req, build_virtual_cb(x_req).unsqueeze(-2)], dim=-2)
            has_cb = valid_mask & (aatype != 5) & (aatype < 20)

            T5 = x_req.new_full((5, 5), 3.06)
            T5[0, 3] = 2.66
            T5[3, 0] = 2.66
            T5[1, 1] = 3.61
            T5[4, :4] = 2.80
            T5[:4, 4] = 2.80
            T5[4, 4] = 3.15

            no_mask = torch.zeros((4, 4), dtype=torch.bool, device=dev)
            no_mask[0, 3] = True
            no_mask[3, 0] = True
            bb_th = torch.where(no_mask, x_req.new_tensor(2.65), x_req.new_tensor(3.05)).view(1, 1, 4, 4)

            c5_res = x_req.new_zeros((B, N))
            bb30_res = x_req.new_zeros((B, N))
            ca36_res = x_req.new_zeros((B, N))
            cb36_res = x_req.new_zeros((B, N))
            e_tot = x_req.new_zeros(())

            for b in range(B):
                ab_i = torch.nonzero((chain_type[b] == 0) & valid_mask[b], as_tuple=False).squeeze(-1)
                ag_i = torch.nonzero((chain_type[b] == 1) & valid_mask[b], as_tuple=False).squeeze(-1)
                if ab_i.numel() == 0 or ag_i.numel() == 0:
                    continue
                with torch.no_grad():
                    d_pre = torch.cdist(atoms5[b, ab_i, 1].detach(), atoms5[b, ag_i, 1].detach(), compute_mode="donot_use_mm_for_euclid_dist")
                    n_ab = (d_pre < 14.0).any(dim=1)
                    n_ag = (d_pre < 14.0).any(dim=0)
                if (not n_ab.any()) or (not n_ag.any()):
                    continue
                sub_ab = ab_i[n_ab]
                sub_ag = ag_i[n_ag]
                a_ab = atoms5[b, sub_ab]
                a_ag = atoms5[b, sub_ag]
                d = torch.sqrt(((a_ab[:, None, :, None, :] - a_ag[None, :, None, :, :]).square().sum(dim=-1)) + 1e-12)
                r_ok = torch.ones((sub_ab.numel(), 5), dtype=torch.bool, device=dev)
                r_ok[:, 4] = has_cb[b, sub_ab]
                c_ok = torch.ones((sub_ag.numel(), 5), dtype=torch.bool, device=dev)
                c_ok[:, 4] = has_cb[b, sub_ag]
                pm = r_ok[:, None, :, None] & c_ok[None, :, None, :]
                viol_sq = (F.relu(T5.view(1, 1, 5, 5) - d) * pm.float()).square()
                e_tot = e_tot + 0.5 * viol_sq.sum()

                with torch.no_grad():
                    c5_res[b, sub_ab] = viol_sq.sum(dim=(1, 2, 3))
                    c5_res[b, sub_ag] = viol_sq.sum(dim=(0, 2, 3))
                    bb_h = d[:, :, :4, :4].detach() < bb_th
                    bb30_res[b, sub_ab] = bb_h.float().sum(dim=(1, 2, 3))
                    bb30_res[b, sub_ag] = bb_h.float().sum(dim=(0, 2, 3))
                    ca_h = (d[:, :, 1, 1].detach() < 3.60).float()
                    ca36_res[b, sub_ab] = ca_h.sum(dim=1)
                    ca36_res[b, sub_ag] = ca_h.sum(dim=0)
                    cb_h = ((d[:, :, 4, 4].detach() < 3.60) & (r_ok[:, 4:5] & c_ok[:, 4:5].T)).float()
                    cb36_res[b, sub_ab] = cb_h.sum(dim=1)
                    cb36_res[b, sub_ag] = cb_h.sum(dim=0)

            if e_tot.requires_grad:
                f_w = -torch.autograd.grad(e_tot, x_req)[0].detach()
            else:
                f_w = torch.zeros_like(x_req)

        R_full, _ = backbone_frames(coords.detach().float())
        f_loc = torch.einsum("bnax,bnxc->bnac", f_w, R_full).reshape(B, N, 12)
        stats = torch.stack([c5_res, bb30_res, ca36_res, cb36_res], dim=-1)
        return torch.cat([f_loc, stats], dim=-1), f_w


def _solve_tridiagonal_pcr_f64(
    a: torch.Tensor, # [B, M] lower diag (a[:, 0] == 0)
    b: torch.Tensor, # [B, M] main diag (> 0)
    c: torch.Tensor, # [B, M] upper diag (c[:, -1] == 0)
    d: torch.Tensor, # [B, M] or [B, M, D] RHS
) -> torch.Tensor:
    """Fully vectorized Parallel Cyclic Reduction (PCR) for SPD tridiagonal systems in fp64 (zero residue loops)."""
    B, M = b.shape
    if M == 0:
        return d
    if M == 1:
        den = b.clamp_min(1e-8)
        return d / (den.unsqueeze(-1) if d.ndim == 3 else den)

    vec_rhs = (d.ndim == 3)
    rhs = d if vec_rhs else d.unsqueeze(-1)
    a = a.clone(); b = b.clone(); c = c.clone(); rhs = rhs.clone()
    a[:, 0] = 0.0
    c[:, -1] = 0.0
    n_steps = max(1, (M - 1).bit_length())
    stride = 1
    for _ in range(n_steps):
        # Pad with zeros by `stride` on left and right
        a_L = F.pad(a[:, :-stride], (stride, 0)) if stride < M else torch.zeros_like(a)
        b_L = F.pad(b[:, :-stride], (stride, 0), value=1.0) if stride < M else torch.ones_like(b)
        c_L = F.pad(c[:, :-stride], (stride, 0)) if stride < M else torch.zeros_like(c)
        r_L = F.pad(rhs[:, :-stride], (0, 0, stride, 0)) if stride < M else torch.zeros_like(rhs)

        a_R = F.pad(a[:, stride:], (0, stride)) if stride < M else torch.zeros_like(a)
        b_R = F.pad(b[:, stride:], (0, stride), value=1.0) if stride < M else torch.ones_like(b)
        c_R = F.pad(c[:, stride:], (0, stride)) if stride < M else torch.zeros_like(c)
        r_R = F.pad(rhs[:, stride:], (0, 0, 0, stride)) if stride < M else torch.zeros_like(rhs)

        # Mask out-of-range left/right neighbors cleanly
        idx = torch.arange(M, device=b.device).unsqueeze(0)
        has_L = (idx >= stride)
        has_R = (idx + stride < M)
        k1 = torch.where(has_L, a / b_L.clamp_min(1e-12), torch.zeros_like(a))
        k2 = torch.where(has_R, c / b_R.clamp_min(1e-12), torch.zeros_like(c))

        b_new = b - k1 * c_L - k2 * a_R
        rhs_new = rhs - k1.unsqueeze(-1) * r_L - k2.unsqueeze(-1) * r_R
        a_new = -k1 * a_L
        c_new = -k2 * c_R
        a, b, c, rhs = a_new, b_new, c_new, rhs_new
        stride *= 2
        if stride >= M:
            break
    out = rhs / b.clamp_min(1e-12).unsqueeze(-1)
    return out if vec_rhs else out.squeeze(-1)


class MultiDomainPhysicsRigidHead(nn.Module):
    """Multi-subunit rigid physics head: `VH` gauge + `VL` Fv-tilt + interface-masked `Ag` co-docking."""

    def __init__(
        self,
        dim: int,
        edge_dim: int,
        ag_max_trans: float = 1.0,
        ag_max_rot_deg: float = 4.0,
        vl_max_trans: float = 0.25,
        vl_max_rot_deg: float = 2.0,
        ag_net_gate_bias: float = -3.5,
        ag_raw_bias_init: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        self.ag_max_trans = float(ag_max_trans)
        self.ag_max_rot = float(ag_max_rot_deg * math.pi / 180.0)
        self.vl_max_trans = float(vl_max_trans)
        self.vl_max_rot = float(vl_max_rot_deg * math.pi / 180.0)
        self.ag_net_gate_bias = float(ag_net_gate_bias)

        self.neural_ag = RigidAgEquiHead(dim=dim, edge_dim=edge_dim, max_trans=ag_max_trans * 0.75, max_rot_deg=ag_max_rot_deg * 0.75)
        self.norm_h = RMSNorm(dim)
        self.piv_ag = nn.Linear(dim, 1)
        bias_init = list(ag_raw_bias_init) if ag_raw_bias_init is not None else [-5.2, -5.4, -4.9, -6.4, -6.6, -6.2]
        self.raw_bias_ag = nn.Parameter(torch.tensor(bias_init, dtype=torch.float32))
        self.gate_ag = nn.Sequential(nn.Linear(dim + 4, dim // 2), nn.SiLU(), nn.Linear(dim // 2, 7))
        nn.init.normal_(self.gate_ag[-1].weight, std=0.001)
        nn.init.zeros_(self.gate_ag[-1].bias)

        # Light-chain (VL) Fv-tilt physics + neural spring head (masked by has_vl)
        self.piv_vl = nn.Linear(dim, 1)
        self.vl_edge_mlp = nn.Sequential(nn.Linear(2 * dim + edge_dim, 64), nn.SiLU(), nn.Linear(64, 2))
        nn.init.normal_(self.vl_edge_mlp[-1].weight, std=0.002)
        nn.init.zeros_(self.vl_edge_mlp[-1].bias)
        self.raw_bias_vl = nn.Parameter(torch.tensor([-5.8, -5.8, -5.8, -6.2, -6.2, -6.2], dtype=torch.float32))
        self.gate_vl = nn.Sequential(nn.Linear(dim + 3, 48), nn.SiLU(), nn.Linear(48, 7))
        nn.init.normal_(self.gate_vl[-1].weight, std=0.001)
        nn.init.zeros_(self.gate_vl[-1].bias)

    def forward(
        self,
        h: torch.Tensor,            # [B, M, D]
        e: torch.Tensor,            # [B, M, K, D_e]
        coords: torch.Tensor,       # [B, N, 4, 3]
        force_feat: torch.Tensor,   # [B, N, 46]
        chain_type: torch.Tensor,   # [B, N]
        sub_role: torch.Tensor,     # [B, N] 0=VH, 1=VL, 2=Ag
        has_vl: torch.Tensor,       # [B, 1]
        d_inter_cb: torch.Tensor,   # [B, N]
        valid_mask: torch.Tensor,   # [B, N]
        idx_pkt: torch.Tensor,      # [B, M]
        nbr_idx: torch.Tensor,      # [B, M, K]
        nbr_valid: torch.Tensor,    # [B, M, K]
        nbr_inter: torch.Tensor,    # [B, M, K]
        ct_pkt: torch.Tensor,       # [B, M]
        sr_pkt: torch.Tensor,       # [B, M]
        val_pkt: torch.Tensor,      # [B, M]
        R_pkt: torch.Tensor,        # [B, M, 3, 3]
        t_pkt: torch.Tensor,        # [B, M, 3]
        mod_dict: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Predict bounded multi-subunit SE(3) rigid updates for Ag and VL under a VH gauge."""
        B = coords.shape[0]
        _, dt_net, om_net = self.neural_ag(
            h=h, e=e, coords=coords, chain_type=chain_type, valid_mask=valid_mask,
            nbr_idx=nbr_idx, nbr_valid=nbr_valid, nbr_inter=nbr_inter,
            ct_pkt=ct_pkt, val_pkt=val_pkt, R_pkt=R_pkt, t_pkt=t_pkt,
        )
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            c32 = coords.float()
            ff32 = force_feat.float()
            R_full, _ = backbone_frames(c32)
            hn32 = self.norm_h(h).float()
            b_idx = torch.arange(B, device=h.device).unsqueeze(1)

            # Cosine cutoff weighting w_if(d) = 0 outside 14 A -> eliminates distal monomer MPNN noise!
            u_if = ((d_inter_cb - 10.0) / 4.0).clamp(0.0, 1.0)
            w_if = 0.5 * (1.0 + torch.cos(math.pi * u_if)) * valid_mask.float()  # [B, N]
            w_if_pkt = w_if[b_idx, idx_pkt]

            f_cpx_w = torch.einsum("bnac,bnxc->bnax", ff32[..., 6:18].reshape(B, -1, 4, 3), R_full)
            f_dlb_w = torch.einsum("bnac,bnxc->bnax", ff32[..., 18:30].reshape(B, -1, 4, 3), R_full)
            f_cl_w = torch.einsum("bnac,bnxc->bnax", ff32[..., 30:42].reshape(B, -1, 4, 3), R_full)

            # 1. Interface-masked Antigen rigid co-docking
            ag_full = (chain_type == 1) & valid_mask
            ag_pkt = (ct_pkt == 1) & val_pkt
            has_ag = ag_pkt.any(dim=-1, keepdim=True)
            w_piv_ag = torch.softmax(self.piv_ag(hn32).squeeze(-1).masked_fill(~ag_pkt, -1e9), dim=-1) * has_ag.float()
            p_ag = (w_piv_ag.unsqueeze(-1) * t_pkt).sum(dim=1)

            ag_w_m = (ag_full.float() * w_if).unsqueeze(-1)
            net_f_cpx = (f_cpx_w.sum(dim=2) * ag_w_m).sum(dim=1)
            net_f_dlb = (f_dlb_w.sum(dim=2) * ag_w_m).sum(dim=1)
            net_f_cl = (f_cl_w.sum(dim=2) * (ag_full.float().unsqueeze(-1))).sum(dim=1)

            r_ag = t_pkt - p_ag.unsqueeze(1)
            r_rms_ag = torch.sqrt((w_piv_ag * r_ag.square().sum(dim=-1)).sum(dim=1, keepdim=True) + 1.0)
            ag_p_w = (ag_pkt.float() * w_if_pkt).unsqueeze(-1)
            ag_p_raw = ag_pkt.float().unsqueeze(-1)
            tau_cpx_ag = _norm_vec_tanh((torch.linalg.cross(r_ag, f_cpx_w[b_idx, idx_pkt].sum(dim=2) * ag_p_w, dim=-1) / r_rms_ag.unsqueeze(-1)).sum(dim=1), 10.0)
            tau_dlb_ag = _norm_vec_tanh((torch.linalg.cross(r_ag, f_dlb_w[b_idx, idx_pkt].sum(dim=2) * ag_p_w, dim=-1) / r_rms_ag.unsqueeze(-1)).sum(dim=1), 5.0)
            tau_cl_ag = _norm_vec_tanh((torch.linalg.cross(r_ag, f_cl_w[b_idx, idx_pkt].sum(dim=2) * ag_p_raw, dim=-1) / r_rms_ag.unsqueeze(-1)).sum(dim=1), 5.0)

            v_pkt_f = val_pkt.float().unsqueeze(-1)
            h_pool = (hn32 * v_pkt_f).sum(dim=1) / v_pkt_f.sum(dim=1).clamp_min(1.0)
            cl_tot = (ff32[..., 42] * valid_mask.float()).sum(dim=1, keepdim=True) * 0.5
            g_in_ag = torch.cat([
                h_pool,
                torch.log1p(net_f_cpx.norm(dim=-1, keepdim=True)),
                torch.log1p(net_f_dlb.norm(dim=-1, keepdim=True)),
                torch.log1p(net_f_cl.norm(dim=-1, keepdim=True)),
                torch.log1p(cl_tot.clamp_min(0.0)),
            ], dim=-1)
            g_ag = self.gate_ag(g_in_ag)
            a_ag = F.softplus(self.raw_bias_ag.unsqueeze(0) + g_ag[:, :6]) * torch.sigmoid(g_ag[:, :6])
            if mod_dict is not None:
                a_ag = a_ag * mod_dict["ag_rig_gain"]
            gamma_ag = torch.sigmoid(g_ag[:, 6:7] + self.ag_net_gate_bias)
            dt_ag_raw = a_ag[:, 0:1] * _norm_vec_tanh(net_f_dlb, 5.0) + a_ag[:, 1:2] * _norm_vec_tanh(net_f_cpx, 10.0) + a_ag[:, 2:3] * _norm_vec_tanh(net_f_cl, 5.0) + gamma_ag * dt_net
            om_ag_raw = (a_ag[:, 3:4] * tau_dlb_ag + a_ag[:, 4:5] * tau_cpx_ag + a_ag[:, 5:6] * tau_cl_ag) * 0.1 + gamma_ag * om_net
            if mod_dict is not None:
                dt_ag_raw = dt_ag_raw * mod_dict["glob_rig_gain"][:, 0:1]
                om_ag_raw = om_ag_raw * mod_dict["glob_rig_gain"][:, 1:2]
            dt_ag = _safe_norm_vec(dt_ag_raw, self.ag_max_trans)
            om_ag = _safe_norm_vec(om_ag_raw, self.ag_max_rot)

            # 2. VL relative Fv-tilt rigid head (always evaluated as tensor graph with has_vl mask -> DDP safe)
            vl_full = (sub_role == 1) & valid_mask
            vl_pkt = (sr_pkt == 1) & val_pkt
            has_vl_pkt = vl_pkt.any(dim=-1, keepdim=True)
            w_piv_vl = torch.softmax(self.piv_vl(hn32).squeeze(-1).masked_fill(~vl_pkt, -1e9), dim=-1) * has_vl_pkt.float()
            p_vl = (w_piv_vl.unsqueeze(-1) * t_pkt).sum(dim=1)
            h_vl = (hn32 * vl_pkt.float().unsqueeze(-1)).sum(dim=1) / vl_pkt.float().sum(dim=1, keepdim=True).clamp_min(1.0)

            vl_w_m = (vl_full.float() * torch.clamp(w_if + 0.15, max=1.0)).unsqueeze(-1)
            vl_f_dlb = (f_dlb_w.sum(dim=2) * (vl_full.float() * w_if).unsqueeze(-1)).sum(dim=1)
            vl_f_cpx = (f_cpx_w.sum(dim=2) * vl_w_m).sum(dim=1)
            vl_f_cl = (f_cl_w.sum(dim=2) * vl_full.float().unsqueeze(-1)).sum(dim=1)

            r_vl = t_pkt - p_vl.unsqueeze(1)
            r_rms_vl = torch.sqrt((w_piv_vl * r_vl.square().sum(dim=-1)).sum(dim=1, keepdim=True) + 1.0)
            vl_pw = vl_pkt.float().unsqueeze(-1)
            tau_dlb_vl = _norm_vec_tanh((torch.linalg.cross(r_vl, f_dlb_w[b_idx, idx_pkt].sum(dim=2) * vl_pw, dim=-1) / r_rms_vl.unsqueeze(-1)).sum(dim=1), 5.0)
            tau_cpx_vl = _norm_vec_tanh((torch.linalg.cross(r_vl, f_cpx_w[b_idx, idx_pkt].sum(dim=2) * vl_pw, dim=-1) / r_rms_vl.unsqueeze(-1)).sum(dim=1), 10.0)
            tau_cl_vl = _norm_vec_tanh((torch.linalg.cross(r_vl, f_cl_w[b_idx, idx_pkt].sum(dim=2) * vl_pw, dim=-1) / r_rms_vl.unsqueeze(-1)).sum(dim=1), 5.0)

            # Pairwise neural spring across VL -> (VH or Ag) Fv/interface edges
            M = h.shape[1]
            K = nbr_idx.shape[-1]
            b3 = torch.arange(B, device=h.device)[:, None, None]
            sr_j = sr_pkt[b3, nbr_idx]
            vl_src = (sr_pkt == 1).unsqueeze(-1) & (sr_j != 1) & nbr_valid
            tj = t_pkt[b3, nbr_idx]
            u_ij = (tj - t_pkt.unsqueeze(2)) / torch.sqrt((tj - t_pkt.unsqueeze(2)).square().sum(dim=-1, keepdim=True) + 1e-8)
            hj = hn32[b3, nbr_idx]
            hi_e = hn32.unsqueeze(2).expand(B, M, K, hn32.shape[-1])
            vl_pair = self.vl_edge_mlp(torch.cat([hi_e, hj, e.float()], dim=-1)) * vl_src.unsqueeze(-1).float()
            n_vl_e = vl_src.float().sum(dim=(1, 2)).clamp_min(1.0)
            dt_vl_net = (vl_pair[..., 0:1] * u_ij).sum(dim=(1, 2)) / n_vl_e.unsqueeze(-1)
            om_vl_net = (torch.linalg.cross(r_vl.unsqueeze(2), vl_pair[..., 1:2] * u_ij, dim=-1) / r_rms_vl.unsqueeze(-1).unsqueeze(-1)).sum(dim=(1, 2)) / n_vl_e.unsqueeze(-1)

            g_vl = self.gate_vl(torch.cat([
                h_vl,
                torch.log1p(vl_f_cpx.norm(dim=-1, keepdim=True)),
                torch.log1p(vl_f_dlb.norm(dim=-1, keepdim=True)),
                torch.log1p(vl_f_cl.norm(dim=-1, keepdim=True)),
            ], dim=-1))
            a_vl = F.softplus(self.raw_bias_vl.unsqueeze(0) + g_vl[:, :6]) * torch.sigmoid(g_vl[:, :6])
            gam_vl = torch.sigmoid(g_vl[:, 6:7] - 3.5)
            dt_vl_raw = a_vl[:, 0:1] * _norm_vec_tanh(vl_f_dlb, 5.0) + a_vl[:, 1:2] * _norm_vec_tanh(vl_f_cpx, 10.0) + a_vl[:, 2:3] * _norm_vec_tanh(vl_f_cl, 5.0) + gam_vl * dt_vl_net
            om_vl_raw = (a_vl[:, 3:4] * tau_dlb_vl + a_vl[:, 4:5] * tau_cpx_vl + a_vl[:, 5:6] * tau_cl_vl) * 0.1 + gam_vl * om_vl_net
            if mod_dict is not None:
                dt_vl_raw = dt_vl_raw * mod_dict["vl_rig_gain"][:, 0:1]
                om_vl_raw = om_vl_raw * mod_dict["vl_rig_gain"][:, 1:2]
            dt_vl = _safe_norm_vec(dt_vl_raw, self.vl_max_trans) * has_vl
            om_vl = _safe_norm_vec(om_vl_raw, self.vl_max_rot) * has_vl

            # Apply rigid transforms cleanly: VL -> sub_role==1, Ag -> chain_type==1, VH stays at reference gauge
            R_ag = _so3_exp_batch(om_ag)
            x_ag = torch.einsum("bnac,bxc->bnax", c32 - p_ag[:, None, None, :], R_ag) + (p_ag + dt_ag)[:, None, None, :]
            # Wait: check row-vector matrix convention: (v @ R^T): sum_c v[..., c] * R_ag[..., x, c] == einsum("bnac,bxc->bnax", v, R_ag)! Correct.

            R_vl = _so3_exp_batch(om_vl)
            x_vl = torch.einsum("bnac,bxc->bnax", c32 - p_vl[:, None, None, :], R_vl) + (p_vl + dt_vl)[:, None, None, :]

            x_macro = torch.where(ag_full[:, :, None, None], x_ag, torch.where(vl_full[:, :, None, None], x_vl, c32))

        pivots = {"p_ag": p_ag, "p_vl": p_vl, "dt_ag": dt_ag, "om_ag": om_ag, "dt_vl": dt_vl, "om_vl": om_vl}
        return x_macro, dt_ag, om_ag, dt_vl, pivots


class Zone0ImpulseSeedHead(nn.Module):
    """Sequence-deidentified Zone-0 active local impulse generator `(f_drive_w, tau_drive_w)` + scalar seed."""

    def __init__(self, dim: int, use_arch_hinge: bool = False, smooth_z0_cap: bool = False) -> None:
        super().__init__()
        self.use_arch_hinge = bool(use_arch_hinge)
        self.smooth_z0_cap = bool(smooth_z0_cap)
        self.clash_refresh_proj = nn.Sequential(
            nn.Linear(16, 48),
            nn.SiLU(),
            nn.Linear(48, dim),
        )
        self.norm_h = RMSNorm(dim)
        # De-identified role + gly/pro features instead of standard 18 antigen AAs
        self.role_emb = nn.Embedding(7, 16)
        self.gp_emb = nn.Embedding(3, 8)  # 0=other, 1=GLY, 2=PRO
        self.mlp = nn.Sequential(
            nn.Linear(dim + 24, dim),
            nn.SiLU(),
            nn.Linear(dim, 13),  # dt_loc(3), dw_loc(3), alpha_phys(6), gate(1)
        )
        nn.init.normal_(self.mlp[-1].weight, std=0.002)
        nn.init.zeros_(self.mlp[-1].bias)
        self.raw_step_bias = nn.Parameter(torch.tensor([-6.8, -7.0, -6.2, -7.4, -7.6, -6.8], dtype=torch.float32))

        if self.use_arch_hinge:
            self.hinge_mlp = nn.Sequential(nn.Linear(dim + 16, 64), nn.SiLU(), nn.Linear(64, 6))
            nn.init.normal_(self.hinge_mlp[-1].weight, std=0.002)
            nn.init.zeros_(self.hinge_mlp[-1].bias)
            self.hinge_scale = nn.Parameter(torch.tensor(-5.2, dtype=torch.float32))

    def forward(
        self,
        h_z0: torch.Tensor,            # [B, M, D]
        ff_z0: torch.Tensor,           # [B, M, 46]
        ff_clash_post_z0: torch.Tensor,# [B, M, 16]
        coords_macro: torch.Tensor,    # [B, N, 4, 3]
        aatype: torch.Tensor,          # [B, N]
        role7: torch.Tensor,           # [B, N]
        idx_z0: torch.Tensor,          # [B, M]
        val_z0: torch.Tensor,          # [B, M]
        loop_arch: torch.Tensor,       # [B, N]
        loop_seg_id: torch.Tensor,     # [B, N]
        loop_stem_l: torch.Tensor,     # [B, N]
        loop_stem_r: torch.Tensor,     # [B, N]
        mod_dict: Optional[Dict[str, torch.Tensor]] = None,
        noise_z0_loc: Optional[torch.Tensor] = None,   # [B, M, 6] optional RL exploration noise
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate role-bounded local translation/rotation impulses over active Zone-0 residues."""
        B, N, _, _ = coords_macro.shape
        dev = coords_macro.device
        b_idx = torch.arange(B, device=dev).unsqueeze(1)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            c32 = coords_macro.float()
            R_full, t_full = backbone_frames(c32)
            r_loc = torch.einsum("bnax,bnxc->bnac", c32 - t_full.unsqueeze(2), R_full)  # [B, N, 4, 3]
            r_p = r_loc[b_idx, idx_z0]

            h_inj = h_z0.float() + 0.2 * self.clash_refresh_proj(
                torch.cat([torch.asinh(ff_clash_post_z0[..., :12]), torch.log1p(ff_clash_post_z0[..., 12:16].clamp_min(0.0))], dim=-1)
            ).float()

            aa_p = aatype[b_idx, idx_z0]
            gp_p = torch.where(aa_p == 5, torch.ones_like(aa_p), torch.where(aa_p == 12, torch.full_like(aa_p, 2), torch.zeros_like(aa_p)))
            role_p = role7[b_idx, idx_z0]

            def _lt(fl12: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                fl4 = fl12.reshape(B, -1, 4, 3)
                return _norm_vec_tanh(fl4.sum(dim=2), 5.0), _norm_vec_tanh(torch.linalg.cross(r_p, fl4, dim=-1).sum(dim=2), 5.0)

            fc_t, fc_w = _lt(ff_z0[..., 6:18])
            fd_t, fd_w = _lt(ff_z0[..., 18:30])
            # Use post-rigid refreshed clash force!
            fl_t, fl_w = _lt(ff_clash_post_z0[..., :12])

            raw = self.mlp(torch.cat([self.norm_h(h_inj), self.role_emb(role_p), self.gp_emb(gp_p)], dim=-1))
            dt_net = raw[..., 0:3]
            dw_net = raw[..., 3:6]
            alpha = F.softplus(self.raw_step_bias.view(1, 1, 6) + raw[..., 6:12]) * torch.sigmoid(raw[..., 6:12])
            if mod_dict is not None:
                alpha = alpha * mod_dict["z0_phys_gain"].unsqueeze(1)
            gate = torch.sigmoid(raw[..., 12:13] - 0.5)

            dt_phys = alpha[..., 0:1] * fd_t + alpha[..., 1:2] * fc_t + alpha[..., 2:3] * fl_t
            dw_phys = (alpha[..., 3:4] * fd_w + alpha[..., 4:5] * fc_w + alpha[..., 5:6] * fl_w) * 0.15

            # Role-aware trust caps: CDR-H3 highest, CDR-L3/1-2/Epitope medium, Vernier lower
            cap_t = torch.where(role_p == 1, c32.new_tensor(0.75), torch.where((role_p == 2) | (role_p == 3) | (role_p == 5), c32.new_tensor(0.50), c32.new_tensor(0.32))).unsqueeze(-1)
            cap_w = torch.where(role_p == 1, c32.new_tensor(10.0 * math.pi / 180.0), torch.where((role_p == 2) | (role_p == 3) | (role_p == 5), c32.new_tensor(7.0 * math.pi / 180.0), c32.new_tensor(4.5 * math.pi / 180.0))).unsqueeze(-1)
            if mod_dict is not None:
                cap_t = cap_t * mod_dict["z0_cap_gain"].unsqueeze(-1)
                cap_w = cap_w * mod_dict["z0_cap_gain"].unsqueeze(-1)

            dt_loc_raw = gate * (dt_phys + 0.15 * dt_net)
            dw_loc_raw = gate * (dw_phys + 0.15 * dw_net)
            if noise_z0_loc is not None:
                dt_loc_raw = dt_loc_raw + noise_z0_loc[..., :3]
                dw_loc_raw = dw_loc_raw + noise_z0_loc[..., 3:6]
            if self.smooth_z0_cap:
                n_dt = torch.sqrt(dt_loc_raw.square().sum(dim=-1, keepdim=True) + 1e-12)
                dt_loc = dt_loc_raw * (cap_t * torch.tanh(n_dt / cap_t.clamp_min(1e-4)) / n_dt)
                n_dw = torch.sqrt(dw_loc_raw.square().sum(dim=-1, keepdim=True) + 1e-12)
                dw_loc = dw_loc_raw * (cap_w * torch.tanh(n_dw / cap_w.clamp_min(1e-4)) / n_dw)
            else:
                dt_loc = _safe_norm_vec(dt_loc_raw, 1.0)
                dt_loc = torch.minimum(dt_loc.norm(dim=-1, keepdim=True), cap_t) * dt_loc / dt_loc.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                dw_loc = _safe_norm_vec(dw_loc_raw, 0.25)
                dw_loc = torch.minimum(dw_loc.norm(dim=-1, keepdim=True), cap_w) * dw_loc / dw_loc.norm(dim=-1, keepdim=True).clamp_min(1e-8)

            dt_loc = dt_loc * val_z0.unsqueeze(-1).float()
            dw_loc = dw_loc * val_z0.unsqueeze(-1).float()

            R_z0 = R_full[b_idx, idx_z0]
            f_w_z0 = torch.einsum("bmk,bmxk->bmx", dt_loc, R_z0)
            t_w_z0 = torch.einsum("bmk,bmxk->bmx", dw_loc, R_z0)
            f_drive_w = c32.new_zeros((B, N, 3))
            tau_drive_w = c32.new_zeros((B, N, 3))
            f_drive_w[b_idx, idx_z0] = f_w_z0
            tau_drive_w[b_idx, idx_z0] = t_w_z0

            # Optional raised-cosine stem-hinged arch impulse for Mode 3 (cpk_hinge)
            if self.use_arch_hinge:
                h_full = c32.new_zeros((B, N, h_inj.shape[-1]))
                h_full[b_idx, idx_z0] = h_inj
                h_seg_in = torch.cat([h_full, self.role_emb(role7)], dim=-1)
                sc_h_base = F.softplus(self.hinge_scale) * torch.sigmoid(self.hinge_scale)
                for b in range(B):
                    sc_h = sc_h_base * (mod_dict["hinge_gain"][b, 0] if mod_dict is not None else 1.0)
                    sids = loop_seg_id[b]
                    max_seg = int(sids.max().item())
                    for sid in range(max_seg + 1):
                        m = (sids == sid)
                        if not m.any():
                            continue
                        pos = torch.nonzero(m, as_tuple=False).squeeze(-1)
                        sl = int(loop_stem_l[b, pos[0]].item())
                        sr = int(loop_stem_r[b, pos[0]].item())
                        piv = 0.5 * (t_full[b, sl] + t_full[b, sr])
                        # Segment-local frame built from stem direction & mean residue frame
                        h_pool_seg = h_seg_in[b, pos].mean(dim=0)
                        raw_arch = sc_h * self.hinge_mlp(h_pool_seg)  # (6)
                        dt_h_loc = raw_arch[:3]
                        om_h_loc = raw_arch[3:] * 0.2
                        # Mean local frame of loop residues (SO(3) equivariant)
                        R_mean_raw = R_full[b, pos].mean(dim=0)
                        U_s, _, Vh_s = torch.linalg.svd(R_mean_raw)
                        d_s = torch.sign(torch.linalg.det(U_s @ Vh_s))
                        d_s = torch.where(d_s == 0, torch.ones_like(d_s), d_s)
                        R_seg = (U_s * torch.stack([torch.ones_like(d_s), torch.ones_like(d_s), d_s]).unsqueeze(0)) @ Vh_s
                        dt_h_w = R_seg @ dt_h_loc
                        om_h_w = R_seg @ om_h_loc
                        lever_pos = t_full[b, pos] - piv.unsqueeze(0)
                        arch_w = loop_arch[b, pos].unsqueeze(-1)
                        f_hinge = arch_w * (dt_h_w.unsqueeze(0) + torch.linalg.cross(om_h_w.unsqueeze(0), lever_pos, dim=-1))
                        f_drive_w[b, pos] = f_drive_w[b, pos] + f_hinge
                        tau_drive_w[b, pos] = tau_drive_w[b, pos] + arch_w * om_h_w.unsqueeze(0)
            if mod_dict is not None:
                f_drive_w = f_drive_w * mod_dict["glob_flex_gain"][:, 0:1].unsqueeze(-1)
                tau_drive_w = tau_drive_w * mod_dict["glob_flex_gain"][:, 1:2].unsqueeze(-1)
            if self.use_arch_hinge or (mod_dict is not None):
                dt_loc_out = torch.einsum("bmx,bmxk->bmk", f_drive_w[b_idx, idx_z0], R_z0)
                dw_loc_out = torch.einsum("bmx,bmxk->bmk", tau_drive_w[b_idx, idx_z0], R_z0)
                u_loc_z0 = torch.cat([dt_loc_out, dw_loc_out], dim=-1)
            else:
                u_loc_z0 = torch.cat([dt_loc, dw_loc], dim=-1)
        return f_drive_w, tau_drive_w, u_loc_z0, h_inj, torch.einsum("bnac,bnxc->bnax", r_loc, R_full)


class _SENMSolver(nn.Module):
    """Mode 1: Screened coupled-se(3) elastic network solved via 12 Block-Jacobi PCG steps across all N."""

    def __init__(self, k_intra_3d: int = 16, r_cut: float = 12.0, n_pcg: int = 12) -> None:
        super().__init__()
        self.k_intra_3d = int(k_intra_3d)
        self.r_cut = float(r_cut)
        self.n_pcg = int(n_pcg)
        self.raw_k_cn = nn.Parameter(torch.tensor(3.8, dtype=torch.float32))    # ~45
        self.raw_k_ang = nn.Parameter(torch.tensor(2.3, dtype=torch.float32))   # ~10
        self.raw_k_3d = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))    # ~4.7
        self.raw_k_hb = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))    # +2.7 H-bond boost
        self.raw_k_rot = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.raw_mu0 = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))
        self.pep_guide_eta = nn.Parameter(torch.tensor(-0.5, dtype=torch.float32))

    def forward(
        self,
        coords: torch.Tensor,        # [B, N, 4, 3]
        chain_type: torch.Tensor,    # [B, N]
        valid_mask: torch.Tensor,    # [B, N]
        pb_mask: Optional[torch.Tensor],
        gamma0: torch.Tensor,        # [B, N]
        f_drive_w: torch.Tensor,     # [B, N, 3]
        tau_drive_w: torch.Tensor,   # [B, N, 3]
        mod_dict: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Solve the screened SPD elastic network via 12 PCG steps and apply exact peptide closure."""
        B, N, _, _ = coords.shape
        dev = coords.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            c32 = coords.float()
            ca = c32[:, :, 1, :]
            n_at = c32[:, :, 0, :]
            c_at = c32[:, :, 2, :]
            o_at = c32[:, :, 3, :]
            rc = c_at - ca  # [B, N, 3] C_i - CA_i
            rn = n_at - ca  # [B, N, 3] N_i - CA_i

            k_cn = F.softplus(self.raw_k_cn)
            k_ang = F.softplus(self.raw_k_ang)
            k_3d = F.softplus(self.raw_k_3d)
            k_hb = F.softplus(self.raw_k_hb)
            k_rot = F.softplus(self.raw_k_rot) * 2.25
            mu0 = F.softplus(self.raw_mu0).clamp_min(0.2)
            if mod_dict is not None:
                sk = mod_dict["senm_k_gain"]  # [B, 6]
                k_cn = k_cn * sk[:, 0].view(B, 1, 1)
                k_ang = k_ang * sk[:, 1].view(B, 1, 1)
                k_3d = k_3d * sk[:, 2].view(B, 1, 1)
                k_hb = k_hb * sk[:, 3].view(B, 1, 1)
                k_rot = k_rot * sk[:, 4].view(B, 1, 1)
                mu0 = (mu0 * sk[:, 5]).clamp_min(0.15).view(B, 1)

            if N > 1 and pb_mask is not None:
                pb = (pb_mask.bool() & valid_mask[:, :-1] & valid_mask[:, 1:] & (chain_type[:, :-1] == chain_type[:, 1:])).float()
            else:
                pb = c32.new_zeros((B, max(0, N - 1)))

            # Build sparse intra-partner 3D elastic neighbors (no Ab-Ag cross drag!)
            with torch.no_grad():
                d_ca = torch.cdist(ca.detach(), ca.detach(), compute_mode="donot_use_mm_for_euclid_dist")
                same_p = (chain_type.unsqueeze(2) == chain_type.unsqueeze(1)) & valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1)
                idx_seq = torch.arange(N, device=dev)
                non_adj = (idx_seq.unsqueeze(1) - idx_seq.unsqueeze(0)).abs() >= 2
                cand = same_p & non_adj.unsqueeze(0) & (d_ca < self.r_cut)
                k3d = min(self.k_intra_3d, max(1, N - 1))
                neg_v, nbr = torch.topk(-d_ca.masked_fill(~cand, 1e6), k=k3d, dim=-1)
                d_nbr = (-neg_v).clamp_max(self.r_cut)
                nbr_ok = (-neg_v) < self.r_cut
                nbr = torch.where(nbr_ok, nbr, 0)

                b_idx = torch.arange(B, device=dev)[:, None, None]
                d_no = torch.sqrt((n_at.unsqueeze(2) - o_at[b_idx, nbr]).square().sum(dim=-1) + 1e-8)
                d_on = torch.sqrt((o_at.unsqueeze(2) - n_at[b_idx, nbr]).square().sum(dim=-1) + 1e-8)
                is_hb = ((d_no < 3.55) | (d_on < 3.55)) & nbr_ok

            b_idx = torch.arange(B, device=dev)[:, None, None]
            diff_3d = ca[b_idx, nbr] - ca.unsqueeze(2)
            u_3d = diff_3d / torch.sqrt(diff_3d.square().sum(dim=-1, keepdim=True) + 1e-8)
            w_3d = (
                (k_3d + k_hb * is_hb.float())
                * torch.exp(-(d_nbr / 7.0).square())
                * 0.5
                * (1.0 + torch.cos(math.pi * (d_nbr / self.r_cut)))
                * nbr_ok.float()
            )  # [B, N, K]
            # Symmetrize effective energy weight by summing undirected view via half-weights on both ends

            mu_i = torch.where(valid_mask, mu0 / gamma0.clamp_min(0.05), c32.new_tensor(10.0))  # [B, N]

            def _apply_A(u: torch.Tensor, th: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                # 1. Tether screening
                Au = mu_i.unsqueeze(-1) * u
                Ath = (mu_i * 2.25).unsqueeze(-1) * th

                # 2. Symmetric 3D intra-partner radial + weak isotropic + rotational coupling
                du = u.unsqueeze(2) - u[b_idx, nbr]  # [B, N, K, 3]
                proj = (du * u_3d).sum(dim=-1, keepdim=True) * u_3d
                f_3d = (w_3d.unsqueeze(-1) * (0.8 * proj + 0.25 * du)).sum(dim=2)
                dth = th.unsqueeze(2) - th[b_idx, nbr]
                t_3d = ((w_3d * k_rot).unsqueeze(-1) * dth).sum(dim=2)
                Au = Au + f_3d
                Ath = Ath + t_3d
                # Transpose (gather) term for exact SPD symmetry: scatter -w*(...) onto nbr
                Au = Au.scatter_add(1, nbr.reshape(B, N * k3d, 1).expand(-1, -1, 3), -(w_3d.unsqueeze(-1) * (0.8 * proj + 0.25 * du)).reshape(B, N * k3d, 3))
                Ath = Ath.scatter_add(1, nbr.reshape(B, N * k3d, 1).expand(-1, -1, 3), -((w_3d * k_rot).unsqueeze(-1) * dth).reshape(B, N * k3d, 3))

                # 3. Peptide C_i - N_{i+1} lever-arm spring + 1-3 angle terms
                if N > 1 and pb.any():
                    dx_c = u[:, :-1] + torch.linalg.cross(th[:, :-1], rc[:, :-1], dim=-1)
                    dx_n = u[:, 1:] + torch.linalg.cross(th[:, 1:], rn[:, 1:], dim=-1)
                    gap = (dx_c - dx_n) * pb.unsqueeze(-1)
                    # Gradient wrt (u_i, th_i) is (+gap, rc_i x gap); wrt (u_{i+1}, th_{i+1}) is (-gap, -rn_{i+1} x gap)
                    g_cn_u = k_cn * gap
                    g_cn_tl = k_cn * torch.linalg.cross(rc[:, :-1], gap, dim=-1)
                    g_cn_tr = -k_cn * torch.linalg.cross(rn[:, 1:], gap, dim=-1)

                    # Subtle 1-3 CA-N and C-CA stiffness to prevent sharp bond-angle bending
                    e_can = (ca[:, :-1] - n_at[:, 1:]) / torch.sqrt((ca[:, :-1] - n_at[:, 1:]).square().sum(dim=-1, keepdim=True) + 1e-8)
                    d_can = ((u[:, :-1] - dx_n) * e_can).sum(dim=-1, keepdim=True) * e_can * (k_ang * pb.unsqueeze(-1))
                    e_cca = (c_at[:, :-1] - ca[:, 1:]) / torch.sqrt((c_at[:, :-1] - ca[:, 1:]).square().sum(dim=-1, keepdim=True) + 1e-8)
                    d_cca = ((dx_c - u[:, 1:]) * e_cca).sum(dim=-1, keepdim=True) * e_cca * (k_ang * pb.unsqueeze(-1))

                    Au[:, :-1] = Au[:, :-1] + g_cn_u + d_can + d_cca
                    Au[:, 1:] = Au[:, 1:] - g_cn_u - d_can - d_cca
                    Ath[:, :-1] = Ath[:, :-1] + g_cn_tl + torch.linalg.cross(rc[:, :-1], d_cca, dim=-1)
                    Ath[:, 1:] = Ath[:, 1:] + g_cn_tr - torch.linalg.cross(rn[:, 1:], d_can, dim=-1)

                return Au * valid_mask.unsqueeze(-1).float(), Ath * valid_mask.unsqueeze(-1).float()

            # Diagonal preconditioner M_inv (inverse scalar diagonal bound per residue for u and theta)
            diag_3d = w_3d.sum(dim=2)
            diag_3d_t = c32.new_zeros((B, N)).scatter_add(1, nbr.reshape(B, N * k3d), w_3d.reshape(B, N * k3d))
            pb_pad_l = F.pad(pb, (0, 1))
            pb_pad_r = F.pad(pb, (1, 0))
            k_cn_d = k_cn.squeeze(-1) if k_cn.ndim == 3 else k_cn
            k_ang_d = k_ang.squeeze(-1) if k_ang.ndim == 3 else k_ang
            k_rot_d = k_rot.squeeze(-1) if k_rot.ndim == 3 else k_rot
            d_u = (mu_i + diag_3d + diag_3d_t + (k_cn_d + 2.0 * k_ang_d) * (pb_pad_l + pb_pad_r)).clamp_min(1e-3)
            d_th = (mu_i * 2.25 + k_rot_d * (diag_3d + diag_3d_t) + 2.3 * (k_cn_d + k_ang_d) * (pb_pad_l + pb_pad_r)).clamp_min(1e-3)

            # Preconditioned Conjugate Gradient (exact SPD solve, zero in-place autograd hazard)
            u = torch.zeros_like(f_drive_w)
            th = torch.zeros_like(tau_drive_w)
            r_u = f_drive_w * valid_mask.unsqueeze(-1).float()
            r_th = tau_drive_w * valid_mask.unsqueeze(-1).float()
            z_u = r_u / d_u.unsqueeze(-1)
            z_th = r_th / d_th.unsqueeze(-1)
            p_u, p_th = z_u, z_th
            rz = (r_u * z_u).sum(dim=(1, 2)) + (r_th * z_th).sum(dim=(1, 2))

            for _ in range(self.n_pcg):
                Ap_u, Ap_th = _apply_A(p_u, p_th)
                denom = ((p_u * Ap_u).sum(dim=(1, 2)) + (p_th * Ap_th).sum(dim=(1, 2))).clamp_min(1e-12)
                alpha_cg = (rz / denom).view(B, 1, 1)
                u = u + alpha_cg * p_u
                th = th + alpha_cg * p_th
                r_u = r_u - alpha_cg * Ap_u
                r_th = r_th - alpha_cg * Ap_th
                z_u = r_u / d_u.unsqueeze(-1)
                z_th = r_th / d_th.unsqueeze(-1)
                rz_new = (r_u * z_u).sum(dim=(1, 2)) + (r_th * z_th).sum(dim=(1, 2))
                beta_cg = (rz_new / rz.clamp_min(1e-12)).view(B, 1, 1)
                p_u = z_u + beta_cg * p_u
                p_th = z_th + beta_cg * p_th
                rz = rz_new

            # Uniform per-complex trust scaling preserves continuous peptide connectivity everywhere!
            u_cap = 0.55 * mod_dict["senm_cap_gain"] if mod_dict is not None else 0.55
            th_cap = (8.0 * math.pi / 180.0) * mod_dict["senm_cap_gain"] if mod_dict is not None else (8.0 * math.pi / 180.0)
            rho = torch.sqrt((u.square().sum(dim=-1) / (u_cap ** 2)) + (th.square().sum(dim=-1) / (th_cap ** 2)) + 1e-12)
            rho_max = rho.amax(dim=1, keepdim=True).clamp_min(1e-6)
            sc = (torch.tanh(rho_max) / rho_max).unsqueeze(-1)
            u = u * sc
            th = th * sc

            out = reconstruct_exact_rigid_frames(c32, u, th, valid_mask)
            out = apply_relative_peptide_closure(
                out, c32, pb_mask, valid_mask, step_size=0.25 * torch.sigmoid(self.pep_guide_eta), n_steps=2
            )
            return out


class _EquiWavefrontLayer(nn.Module):
    """Exact zero-rigid-strain SE(3)-equivariant kinematic-elastic wave propagation layer."""

    def __init__(self, node_dim: int = 48, edge_dim: int = 24, n_waves: int = 3) -> None:
        super().__init__()
        self.n_waves = int(n_waves)
        self.wave_step_emb = nn.Embedding(n_waves, node_dim)
        self.norm_s = RMSNorm(node_dim)
        self.norm_e = RMSNorm(edge_dim)
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * node_dim + edge_dim + 6, 48),
            nn.SiLU(),
            nn.Linear(48, edge_dim + 3),  # edge_res, k_tr, k_rot, k_pep_trq
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(node_dim + 6 + edge_dim, 64),
            nn.SiLU(),
            nn.Linear(64, node_dim + 6),  # ds, corr_t_loc(3), corr_w_loc(3)
        )
        nn.init.normal_(self.node_mlp[-1].weight, std=0.002)
        nn.init.zeros_(self.node_mlp[-1].bias)
        self.beta_logit = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def forward(
        self,
        coords: torch.Tensor,          # [B, N, 4, 3]
        s0: torch.Tensor,              # [B, N, Ds]
        e0: torch.Tensor,              # [B, N, K, De]
        u0_loc: torch.Tensor,          # [B, N, 6]
        is_z0: torch.Tensor,           # [B, N] bool
        nbr_idx: torch.Tensor,         # [B, N, K]
        nbr_ok: torch.Tensor,          # [B, N, K]
        is_pep: torch.Tensor,          # [B, N, K] bool
        is_fv: torch.Tensor,           # [B, N, K] bool
        valid_mask: torch.Tensor,      # [B, N]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Propagate local-frame impulses outward across the full complex over multi-step kinematic waves."""
        B, N, K = nbr_idx.shape
        dev = coords.device
        R_full, t_full = backbone_frames(coords.float())
        b_idx = torch.arange(B, device=dev)[:, None, None]
        dt_ij_w = t_full[b_idx, nbr_idx] - t_full.unsqueeze(2)
        r_ij_loc = torch.einsum("bnkx,bnxc->bnkc", dt_ij_w, R_full)

        s = s0
        e = e0
        dt_loc = u0_loc[..., :3]
        dw_loc = u0_loc[..., 3:6]
        beta = torch.sigmoid(self.beta_logit) * is_z0.float().unsqueeze(-1)

        for w in range(self.n_waves):
            sn = self.norm_s(s + self.wave_step_emb(torch.full((B, N), w, dtype=torch.long, device=dev)))
            en = self.norm_e(e)
            dx_w = torch.einsum("bnc,bnxc->bnx", dt_loc, R_full)
            om_w = torch.einsum("bnc,bnxc->bnx", dw_loc, R_full)

            dx_j = dx_w[b_idx, nbr_idx]
            om_j = om_w[b_idx, nbr_idx]
            # Exact symmetric midpoint kinematic strain (identically 0 under ANY domain rigid transform!)
            om_mid = 0.5 * (om_w.unsqueeze(2) + om_j)
            strain_x_w = (dx_j - dx_w.unsqueeze(2)) - torch.linalg.cross(om_mid, dt_ij_w, dim=-1)
            strain_x_loc = torch.einsum("bnkx,bnxc->bnkc", strain_x_w, R_full)
            strain_w_loc = torch.einsum("bnkx,bnxc->bnkc", om_j - om_w.unsqueeze(2), R_full)

            sx_n = torch.sqrt(strain_x_loc.square().sum(dim=-1, keepdim=True) + 1e-8)
            sw_n = torch.sqrt(strain_w_loc.square().sum(dim=-1, keepdim=True) + 1e-8)
            dot_arm = (r_ij_loc * strain_x_loc).sum(dim=-1, keepdim=True) / (torch.sqrt(r_ij_loc.square().sum(dim=-1, keepdim=True) + 1.0) * sx_n.clamp_min(1e-3))

            sj = sn[b_idx, nbr_idx]
            si = sn.unsqueeze(2).expand_as(sj)
            edge_in = torch.cat([
                si, sj, en, sx_n, sw_n, dot_arm,
                is_pep.float().unsqueeze(-1), is_fv.float().unsqueeze(-1),
                torch.full_like(sx_n, float(w) / max(1, self.n_waves - 1)),
            ], dim=-1)
            edge_out = self.edge_mlp(edge_in)
            e = (e + 0.2 * edge_out[..., : e.shape[-1]]) * nbr_ok.unsqueeze(-1).float()
            k_tr = F.softplus(edge_out[..., -3:-2] + 1.5 * is_pep.float().unsqueeze(-1)) * nbr_ok.unsqueeze(-1).float()
            k_rot = F.softplus(edge_out[..., -2:-1] + 0.5 * is_pep.float().unsqueeze(-1)) * nbr_ok.unsqueeze(-1).float()
            k_pep = F.softplus(edge_out[..., -1:]) * is_pep.unsqueeze(-1).float()

            msg_x = (k_tr * strain_x_loc).sum(dim=2) / (1.0 + k_tr.sum(dim=2))
            pep_trq = torch.linalg.cross(r_ij_loc, strain_x_loc, dim=-1) / 3.8
            msg_w = (k_rot * strain_w_loc + k_pep * pep_trq).sum(dim=2) / (1.0 + k_rot.sum(dim=2))

            e_agg = (e * (k_tr / (1.0 + k_tr.sum(dim=2, keepdim=True)))).sum(dim=2)
            n_out = self.node_mlp(torch.cat([sn, msg_x, msg_w, e_agg], dim=-1))
            s = (s + 0.2 * n_out[..., : s.shape[-1]]) * valid_mask.unsqueeze(-1).float()
            dt_next = beta * u0_loc[..., :3] + (1.0 - beta) * dt_loc + msg_x + 0.05 * n_out[..., -6:-3]
            dw_next = beta * u0_loc[..., 3:6] + (1.0 - beta) * dw_loc + msg_w + 0.02 * n_out[..., -3:]
            dt_loc = dt_next * valid_mask.unsqueeze(-1).float()
            dw_loc = dw_next * valid_mask.unsqueeze(-1).float()

        return torch.cat([dt_loc, dw_loc], dim=-1), s


class _WavefrontSolver(nn.Module):
    """Mode 2: Contact-shell outward kinematic-elastic wavefront across full complex + monotone attenuation."""

    def __init__(self, node_dim: int = 48, edge_dim: int = 24, k_full: int = 16, n_waves: int = 3) -> None:
        super().__init__()
        self.k_full = int(k_full)
        self.z0_to_wave = nn.Linear(128, node_dim)
        self.shell_emb = nn.Embedding(4, 8)
        self.sub_emb = nn.Embedding(3, 8)
        self.role_emb = nn.Embedding(7, 8)
        # Sequence-blind N-node invariants: geom_blind(32D) + shell(8) + sub(8) + role(8) = 56D
        self.full_node_in = nn.Sequential(nn.Linear(56, node_dim), RMSNorm(node_dim), nn.SiLU())
        # Sequence-blind edge invariants: rbf(4*16=64) + dir_i(3) + dir_j(3) + R_rel(9) + flags/sep(19) = 98D
        self.full_edge_in = nn.Sequential(nn.Linear(98, 48), nn.SiLU(), nn.Linear(48, edge_dim), RMSNorm(edge_dim))
        self.wave = _EquiWavefrontLayer(node_dim=node_dim, edge_dim=edge_dim, n_waves=n_waves)
        self.atten_mlp = nn.Sequential(nn.Linear(node_dim + 8, 32), nn.SiLU(), nn.Linear(32, 3))
        nn.init.normal_(self.atten_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.atten_mlp[-1].bias)
        self.pep_guide_eta = nn.Parameter(torch.tensor(-0.5, dtype=torch.float32))

    @torch.no_grad()
    def _build_seq_blind_full_graph(
        self,
        coords: torch.Tensor,
        geom_blind32: torch.Tensor,
        shell_id: torch.Tensor,
        sub_role: torch.Tensor,
        role7: torch.Tensor,
        chain_type: torch.Tensor,
        valid_mask: torch.Tensor,
        pb_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, _, _ = coords.shape
        dev = coords.device
        R_full, t_full = backbone_frames(coords.float())
        cb = build_virtual_cb(coords.float())
        atoms5 = torch.cat([coords.float(), cb.unsqueeze(-2)], dim=-2)

        d_ca = torch.cdist(t_full, t_full, compute_mode="donot_use_mm_for_euclid_dist")
        d_cb = torch.cdist(cb, cb, compute_mode="donot_use_mm_for_euclid_dist")
        eye = torch.eye(N, dtype=torch.bool, device=dev).unsqueeze(0)
        vp = valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1) & (~eye)

        # 2 covalent + 10 intra-chain (<16A) + 4 same-partner inter-subchain (e.g. VH-VL, <14A)
        idx_1d = torch.arange(N, device=dev)
        cov_l = (idx_1d - 1).clamp_min(0).unsqueeze(0).expand(B, N)
        cov_r = (idx_1d + 1).clamp_max(max(0, N - 1)).unsqueeze(0).expand(B, N)
        if N > 1 and pb_mask is not None:
            pb_f = pb_mask.bool() & valid_mask[:, :-1] & valid_mask[:, 1:]
            ok_cl = F.pad(pb_f, (1, 0), value=False)
            ok_cr = F.pad(pb_f, (0, 1), value=False)
        else:
            ok_cl = torch.zeros((B, N), dtype=torch.bool, device=dev)
            ok_cr = torch.zeros((B, N), dtype=torch.bool, device=dev)
        cov_l = torch.where(ok_cl, cov_l, 0); cov_r = torch.where(ok_cr, cov_r, 0)

        same_sub = vp & (chain_type.unsqueeze(2) == chain_type.unsqueeze(1)) & (sub_role.unsqueeze(2) == sub_role.unsqueeze(1)) & (d_ca < 16.0)
        ki = min(10, max(1, N - 1))
        vi, idxi = torch.topk(-d_ca.masked_fill(~same_sub, 1e6), k=ki, dim=-1)
        oki = (-vi) < 16.0
        idxi = torch.where(oki, idxi, 0)

        # Cross-subchain within SAME partner (VH <-> VL Fv interface, zero Ab-Ag cleft drag)
        fv_sub = vp & (chain_type.unsqueeze(2) == chain_type.unsqueeze(1)) & (sub_role.unsqueeze(2) != sub_role.unsqueeze(1)) & (d_cb < 14.0)
        kf = min(4, max(1, N - 1))
        vf, idxf = torch.topk(-d_cb.masked_fill(~fv_sub, 1e6), k=kf, dim=-1)
        okf = (-vf) < 14.0
        idxf = torch.where(okf, idxf, 0)

        nbr_idx = torch.cat([cov_l.unsqueeze(-1), cov_r.unsqueeze(-1), idxi, idxf], dim=-1)
        nbr_ok = torch.cat([ok_cl.unsqueeze(-1), ok_cr.unsqueeze(-1), oki, okf], dim=-1)
        is_pep = torch.cat([ok_cl.unsqueeze(-1), ok_cr.unsqueeze(-1), torch.zeros_like(oki), torch.zeros_like(okf)], dim=-1)
        is_fv = torch.cat([torch.zeros_like(ok_cl).unsqueeze(-1), torch.zeros_like(ok_cr).unsqueeze(-1), torch.zeros_like(oki), okf], dim=-1)

        K = nbr_idx.shape[-1]
        b_idx = torch.arange(B, device=dev)[:, None, None]
        aj = atoms5[b_idx, nbr_idx]; ai = atoms5.unsqueeze(2)
        Rj = R_full[b_idx, nbr_idx]; tj = t_full[b_idx, nbr_idx]
        _pd = lambda p, q: torch.sqrt((p - q).square().sum(dim=-1) + 1e-12)
        d4 = torch.stack([
            _pd(ai[..., 1, :], aj[..., 1, :]),
            _pd(ai[..., 4, :], aj[..., 4, :]),
            _pd(ai[..., 0, :], aj[..., 3, :]),
            _pd(ai[..., 3, :], aj[..., 0, :]),
        ], dim=-1)
        rbf4 = _rbf(d4.clamp_max(18.0), 2.0, 18.0, 16).reshape(B, N, K, 64)
        u_ij = (tj - t_full.unsqueeze(2)) / torch.sqrt((tj - t_full.unsqueeze(2)).square().sum(dim=-1, keepdim=True) + 1e-8)
        dir_i = torch.einsum("bnkx,bnxc->bnkc", u_ij, R_full)
        dir_j = torch.einsum("bnkx,bnkxc->bnkc", -u_ij, Rj)
        R_rel = torch.matmul(R_full.unsqueeze(2).transpose(-2, -1), Rj).reshape(B, N, K, 9)
        sep = (nbr_idx - torch.arange(N, device=dev).view(1, N, 1)).float() * (~is_fv).float()
        sep_clip = (sep.clamp(-32.0, 32.0) / 32.0).unsqueeze(-1)
        sep_rbf = _rbf(torch.log1p(sep.abs()).clamp_max(4.5), 0.0, 4.5, 16) * (~is_fv).float().unsqueeze(-1)
        edge_raw = torch.cat([rbf4, dir_i, dir_j, R_rel, is_pep.float().unsqueeze(-1), is_fv.float().unsqueeze(-1), sep_clip, sep_rbf], dim=-1)
        edge_raw = edge_raw * nbr_ok.unsqueeze(-1).float()
        return edge_raw, nbr_idx, nbr_ok, is_pep, is_fv, R_full

    def forward(
        self,
        coords: torch.Tensor,
        geom_blind32: torch.Tensor,
        h_inj_z0: torch.Tensor,
        u_loc_z0: torch.Tensor,
        idx_z0: torch.Tensor,
        val_z0: torch.Tensor,
        shell_id: torch.Tensor,
        sub_role: torch.Tensor,
        role7: torch.Tensor,
        d_locus: torch.Tensor,
        chain_type: torch.Tensor,
        valid_mask: torch.Tensor,
        pb_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Propagate Zone-0 impulses via the sequence-blind wavefront solver and close peptide bonds."""
        B, N = coords.shape[:2]
        dev = coords.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            edge_raw, nbr_idx, nbr_ok, is_pep, is_fv, R_full = self._build_seq_blind_full_graph(
                coords, geom_blind32, shell_id, sub_role, role7, chain_type, valid_mask, pb_mask
            )
            node_raw = torch.cat([geom_blind32, self.shell_emb(shell_id), self.sub_emb(sub_role), self.role_emb(role7)], dim=-1)
            s0 = self.full_node_in(node_raw)
            b_idx = torch.arange(B, device=dev).unsqueeze(1)
            s_z0 = self.z0_to_wave(h_inj_z0) * val_z0.unsqueeze(-1).float()
            s0 = s0.index_copy(1, idx_z0[0], s0[b_idx, idx_z0] + s_z0) if B == 1 else s0.scatter_add(1, idx_z0.unsqueeze(-1).expand_as(s_z0), s_z0)

            u0_loc = coords.new_zeros((B, N, 6), dtype=torch.float32)
            u0_loc[b_idx, idx_z0] = u_loc_z0.float()
            is_z0 = torch.zeros((B, N), dtype=torch.bool, device=dev)
            is_z0[b_idx, idx_z0] = val_z0

            e0 = self.full_edge_in(edge_raw) * nbr_ok.unsqueeze(-1).float()
            u_w_loc, s_w = self.wave(coords, s0, e0, u0_loc, is_z0, nbr_idx, nbr_ok, is_pep, is_fv, valid_mask)

            # Monotone outward attenuation envelope with non-zero coherent distal floor
            r_oh = F.one_hot(role7, num_classes=7).float()
            att = self.atten_mlp(torch.cat([s_w, r_oh, torch.log1p(d_locus).unsqueeze(-1)], dim=-1))
            lam_i = 6.0 + 14.0 * torch.sigmoid(att[..., 0])
            a_floor = 0.02 + 0.10 * torch.sigmoid(att[..., 1])
            gate_i = torch.sigmoid(att[..., 2] + 0.5)
            alpha_i = gate_i * (a_floor + (1.0 - a_floor) * torch.exp(-d_locus / lam_i))
            alpha_i = torch.where(is_z0, gate_i, alpha_i) * valid_mask.float()

            u_fin = u_w_loc * alpha_i.unsqueeze(-1)
            # Bounded trust region preserves smooth continuity across shells
            dt_w = torch.einsum("bnc,bnxc->bnx", _safe_norm_vec(u_fin[..., :3], 0.65), R_full)
            dw_w = torch.einsum("bnc,bnxc->bnx", _safe_norm_vec(u_fin[..., 3:6], 10.0 * math.pi / 180.0), R_full)
            out = reconstruct_exact_rigid_frames(coords.float(), dt_w, dw_w, valid_mask)
            out = apply_relative_peptide_closure(
                out, coords.float(), pb_mask, valid_mask, step_size=0.25 * torch.sigmoid(self.pep_guide_eta), n_steps=2
            )
            return out


class _CPKHingeSolver(nn.Module):
    """Mode 3: Screened 3N Cα-ANM -> Exact Inextensible Virtual-Bond Newton-SHAKE -> Rigid Peptide-Unit Crankshaft."""

    def __init__(self, k_intra_3d: int = 16, r_cut: float = 12.0, n_pcg: int = 12) -> None:
        super().__init__()
        self.k_intra_3d = int(k_intra_3d)
        self.r_cut = float(r_cut)
        self.n_pcg = int(n_pcg)
        self.raw_k_vb = nn.Parameter(torch.tensor(3.0, dtype=torch.float32))
        self.raw_k_3d = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self.raw_k_hb = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.raw_mu0 = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))
        self.raw_k_theta = nn.Parameter(torch.tensor(3.2, dtype=torch.float32))
        self.raw_mu_theta = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def forward(
        self,
        coords: torch.Tensor,        # [B, N, 4, 3]
        chain_type: torch.Tensor,    # [B, N]
        valid_mask: torch.Tensor,    # [B, N]
        pb_mask: Optional[torch.Tensor],
        gamma0: torch.Tensor,        # [B, N]
        f_drive_w: torch.Tensor,     # [B, N, 3]
        tau_drive_w: torch.Tensor,   # [B, N, 3]
    ) -> torch.Tensor:
        """Solve 3N CA-ANM relaxation followed by Newton-SHAKE virtual-bond and crankshaft projection."""
        B, N, _, _ = coords.shape
        dev = coords.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            c32 = coords.float()
            ca0 = c32[:, :, 1, :]
            n0 = c32[:, :, 0, :]
            c_0 = c32[:, :, 2, :]
            o0 = c32[:, :, 3, :]

            if N > 1 and pb_mask is not None:
                pb = (pb_mask.bool() & valid_mask[:, :-1] & valid_mask[:, 1:] & (chain_type[:, :-1] == chain_type[:, 1:]))
            else:
                pb = torch.zeros((B, max(0, N - 1)), dtype=torch.bool, device=dev)
            pb_f = pb.float()

            # Step 1: 3N Screened Cα-ANM PCG relaxation
            k_vb = F.softplus(self.raw_k_vb)
            k_3d = F.softplus(self.raw_k_3d)
            k_hb = F.softplus(self.raw_k_hb)
            mu0 = F.softplus(self.raw_mu0).clamp_min(0.2)

            with torch.no_grad():
                d_ca = torch.cdist(ca0.detach(), ca0.detach(), compute_mode="donot_use_mm_for_euclid_dist")
                same_p = (chain_type.unsqueeze(2) == chain_type.unsqueeze(1)) & valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1)
                idx_seq = torch.arange(N, device=dev)
                cand = same_p & ((idx_seq.unsqueeze(1) - idx_seq.unsqueeze(0)).abs() >= 2).unsqueeze(0) & (d_ca < self.r_cut)
                k3d = min(self.k_intra_3d, max(1, N - 1))
                neg_v, nbr = torch.topk(-d_ca.masked_fill(~cand, 1e6), k=k3d, dim=-1)
                d_nbr = (-neg_v).clamp_max(self.r_cut)
                nbr_ok = (-neg_v) < self.r_cut
                nbr = torch.where(nbr_ok, nbr, 0)
                b_idx = torch.arange(B, device=dev)[:, None, None]
                d_no = torch.sqrt((n0.unsqueeze(2) - o0[b_idx, nbr]).square().sum(dim=-1) + 1e-8)
                d_on = torch.sqrt((o0.unsqueeze(2) - n0[b_idx, nbr]).square().sum(dim=-1) + 1e-8)
                is_hb = ((d_no < 3.55) | (d_on < 3.55)) & nbr_ok

            b_idx = torch.arange(B, device=dev)[:, None, None]
            diff_3d = ca0[b_idx, nbr] - ca0.unsqueeze(2)
            u_3d = diff_3d / torch.sqrt(diff_3d.square().sum(dim=-1, keepdim=True) + 1e-8)
            w_3d = (k_3d + k_hb * is_hb.float()) * torch.exp(-(d_nbr / 7.0).square()) * 0.5 * (1.0 + torch.cos(math.pi * (d_nbr / self.r_cut))) * nbr_ok.float()
            mu_i = torch.where(valid_mask, mu0 / gamma0.clamp_min(0.05), c32.new_tensor(10.0))

            b0 = ca0[:, 1:] - ca0[:, :-1] if N > 1 else c32.new_zeros((B, 0, 3))
            b0_norm = torch.sqrt(b0.square().sum(dim=-1, keepdim=True) + 1e-12)
            b0_hat = b0 / b0_norm.clamp_min(1e-6)

            def _apply_3n(u: torch.Tensor) -> torch.Tensor:
                Au = mu_i.unsqueeze(-1) * u
                du = u.unsqueeze(2) - u[b_idx, nbr]
                proj = (du * u_3d).sum(dim=-1, keepdim=True) * u_3d
                msg = w_3d.unsqueeze(-1) * (0.8 * proj + 0.25 * du)
                Au = Au + msg.sum(dim=2)
                Au = Au.scatter_add(1, nbr.reshape(B, N * k3d, 1).expand(-1, -1, 3), -msg.reshape(B, N * k3d, 3))
                if N > 1 and pb.any():
                    dv = (u[:, 1:] - u[:, :-1])
                    f_vb = (dv * b0_hat).sum(dim=-1, keepdim=True) * b0_hat * (k_vb * pb_f.unsqueeze(-1))
                    Au[:, :-1] = Au[:, :-1] - f_vb
                    Au[:, 1:] = Au[:, 1:] + f_vb
                return Au * valid_mask.unsqueeze(-1).float()

            d_3d_t = c32.new_zeros((B, N)).scatter_add(1, nbr.reshape(B, N * k3d), w_3d.reshape(B, N * k3d))
            diag_u = (mu_i + w_3d.sum(dim=2) + d_3d_t + k_vb * (F.pad(pb_f, (0, 1)) + F.pad(pb_f, (1, 0)))).clamp_min(1e-3)
            u_ca = torch.zeros_like(f_drive_w)
            r_u = f_drive_w * valid_mask.unsqueeze(-1).float()
            z_u = r_u / diag_u.unsqueeze(-1)
            p_u = z_u
            rz = (r_u * z_u).sum(dim=(1, 2))
            for _ in range(self.n_pcg):
                Ap = _apply_3n(p_u)
                a_cg = (rz / ((p_u * Ap).sum(dim=(1, 2))).clamp_min(1e-12)).view(B, 1, 1)
                u_ca = u_ca + a_cg * p_u
                r_u = r_u - a_cg * Ap
                z_u = r_u / diag_u.unsqueeze(-1)
                rz_n = (r_u * z_u).sum(dim=(1, 2))
                p_u = z_u + (rz_n / rz.clamp_min(1e-12)).view(B, 1, 1) * p_u
                rz = rz_n

            u_cap = 0.60
            u_rmax = torch.sqrt(u_ca.square().sum(dim=-1) + 1e-12).amax(dim=1, keepdim=True).clamp_min(1e-6)
            u_ca = u_ca * (u_cap * torch.tanh(u_rmax / u_cap) / u_rmax).unsqueeze(-1)
            t_star = ca0 + u_ca

            if N < 2 or (not pb.any()):
                return reconstruct_exact_rigid_frames(c32, u_ca, tau_drive_w * 0.05, valid_mask)

            # Step 2: Exact Inextensible Virtual-Bond Newton-SHAKE via tridiagonal PCR in fp64
            t_sh = t_star.double()
            b0_64 = b0.double()
            b0_sq = b0_64.square().sum(dim=-1)
            pb_64 = pb_f.double()
            gam_64 = torch.where(valid_mask, gamma0.double().clamp_min(0.05), c32.new_tensor(0.0, dtype=torch.float64))
            for _ in range(3):
                b_cur = t_sh[:, 1:] - t_sh[:, :-1]
                res_e = 0.5 * (b_cur.square().sum(dim=-1) - b0_sq) * pb_64
                diag_s = (gam_64[:, :-1] + gam_64[:, 1:]) * b_cur.square().sum(dim=-1) * pb_64 + (1.0 - pb_64) + 1e-6
                if N > 2:
                    off_dot = -(gam_64[:, 1:-1] * (b_cur[:, :-1] * b_cur[:, 1:]).sum(dim=-1) * pb_64[:, :-1] * pb_64[:, 1:])
                    low_s = F.pad(off_dot, (1, 0), value=0.0)
                    upp_s = F.pad(off_dot, (0, 1), value=0.0)
                else:
                    low_s = torch.zeros_like(diag_s)
                    upp_s = torch.zeros_like(diag_s)
                lam_s = _solve_tridiagonal_pcr_f64(low_s, diag_s, upp_s, res_e) * pb_64
                step_l = F.pad(lam_s.unsqueeze(-1) * b_cur, (0, 0, 0, 1))
                step_r = F.pad(lam_s.unsqueeze(-1) * b_cur, (0, 0, 1, 0))
                t_sh = t_sh + gam_64.unsqueeze(-1) * (step_l - step_r)
            t_new = t_sh.float()

            # Step 3: Parallel transport of each 5-atom peptide unit Pi_i = (CA_i, C_i, O_i, N_{i+1}, CA_{i+1})
            b_new = t_new[:, 1:] - t_new[:, :-1]
            b_new_hat = b_new / torch.sqrt(b_new.square().sum(dim=-1, keepdim=True) + 1e-12).clamp_min(1e-6)
            b_old_hat = b0_hat

            k_tr = torch.linalg.cross(b_old_hat, b_new_hat, dim=-1)  # [B, N-1, 3]
            c_tr = (b_old_hat * b_new_hat).sum(dim=-1, keepdim=True)
            kx, ky, kz = k_tr.unbind(dim=-1)
            z = torch.zeros_like(kx)
            K_skew = torch.stack([z, -kz, ky, kz, z, -kx, -ky, kx, z], dim=-1).reshape(B, N - 1, 3, 3)
            eye3 = torch.eye(3, dtype=torch.float32, device=dev).view(1, 1, 3, 3)
            denom_tr = (1.0 + c_tr).clamp_min(1e-4).unsqueeze(-1)
            R_align = eye3 + K_skew + (K_skew @ K_skew) / denom_tr
            R_align = torch.where(pb[:, :, None, None], R_align, eye3.expand_as(R_align))

            # Transported intra-residue bond vectors: N_i from Pi_{i-1} and C_i from Pi_i
            rc_0 = c_0[:, :-1] - ca0[:, :-1]   # C_i - CA_i
            ro_0 = o0[:, :-1] - ca0[:, :-1]    # O_i - CA_i
            rn_0 = n0[:, 1:] - ca0[:, :-1]     # N_{i+1} - CA_i
            rn_self0 = n0[:, 1:] - ca0[:, 1:]  # N_{i+1} - CA_{i+1} (vector from CA_{i+1} to N_{i+1})

            rc_al = torch.einsum("bnc,bnxc->bnx", rc_0, R_align)
            rn_al = torch.einsum("bnc,bnxc->bnx", rn_self0, R_align)

            # Coupled tridiagonal crankshaft/backrub angles delta_theta_i preserving angle(N_i-CA_i-C_i) at junctions!
            if N > 2:
                uc = rc_al[:, 1:] / torch.sqrt(rc_al[:, 1:].square().sum(dim=-1, keepdim=True) + 1e-12).clamp_min(1e-6)   # i in 1..N-2
                un = rn_al[:, :-1] / torch.sqrt(rn_al[:, :-1].square().sum(dim=-1, keepdim=True) + 1e-12).clamp_min(1e-6)
                uc0 = rc_0[:, 1:] / torch.sqrt(rc_0[:, 1:].square().sum(dim=-1, keepdim=True) + 1e-12).clamp_min(1e-6)
                un0 = rn_self0[:, :-1] / torch.sqrt(rn_self0[:, :-1].square().sum(dim=-1, keepdim=True) + 1e-12).clamp_min(1e-6)
                dc_al = (un * uc).sum(dim=-1) - (un0 * uc0).sum(dim=-1)
                gL = (torch.linalg.cross(b_new_hat[:, :-1], un, dim=-1) * uc).sum(dim=-1)
                gR = (un * torch.linalg.cross(b_new_hat[:, 1:], uc, dim=-1)).sum(dim=-1)
                pb_junc = (pb[:, :-1] & pb[:, 1:]).double()

                k_th = F.softplus(self.raw_k_theta).double()
                mu_th = F.softplus(self.raw_mu_theta).clamp_min(0.1).double()
                g_pep = 0.5 * (gamma0[:, :-1].double() + gamma0[:, 1:].double()).clamp_min(0.05)

                tau_crank = ((tau_drive_w[:, :-1] + tau_drive_w[:, 1:]) * 0.5 * b_new_hat).sum(dim=-1).double()
                diag_cr = (mu_th / g_pep) * pb_64 + (1.0 - pb_64)
                diag_cr[:, :-1] = diag_cr[:, :-1] + k_th * (gL.double() ** 2) * pb_junc
                diag_cr[:, 1:] = diag_cr[:, 1:] + k_th * (gR.double() ** 2) * pb_junc
                off_cr = k_th * gL.double() * gR.double() * pb_junc
                rhs_cr = tau_crank * pb_64
                rhs_cr[:, :-1] = rhs_cr[:, :-1] - k_th * gL.double() * dc_al.double() * pb_junc
                rhs_cr[:, 1:] = rhs_cr[:, 1:] - k_th * gR.double() * dc_al.double() * pb_junc

                dth = _solve_tridiagonal_pcr_f64(F.pad(off_cr, (1, 0)), diag_cr, F.pad(off_cr, (0, 1)), rhs_cr) * pb_64
                th_max = 10.0 * math.pi / 180.0
                dth = (th_max * torch.tanh(dth / th_max)).float()
            else:
                dth = c32.new_zeros((B, N - 1))

            Q_pep = torch.matmul(_so3_exp_batch(dth.unsqueeze(-1) * b_new_hat), R_align)  # [B, N-1, 3, 3]
            c_out = torch.einsum("bnc,bnxc->bnx", rc_0, Q_pep) + t_new[:, :-1]
            o_out = torch.einsum("bnc,bnxc->bnx", ro_0, Q_pep) + t_new[:, :-1]
            n_out_r = torch.einsum("bnc,bnxc->bnx", rn_0, Q_pep) + t_new[:, :-1]

            # Assemble all N residues cleanly (keeping N-term N_i with Q_pep[i] and C-term C_i,O_i with Q_pep[i-1])
            n_final = n0 + (t_new - ca0)
            c_final = c_0 + (t_new - ca0)
            o_final = o0 + (t_new - ca0)

            n_final = torch.cat([n_final[:, :1], torch.where(pb.unsqueeze(-1), n_out_r, n_final[:, 1:])], dim=1)
            c_final = torch.cat([torch.where(pb.unsqueeze(-1), c_out, c_final[:, :-1]), c_final[:, -1:]], dim=1)
            o_final = torch.cat([torch.where(pb.unsqueeze(-1), o_out, o_final[:, :-1]), o_final[:, -1:]], dim=1)

            # Rotate N-terminal N where pb[i]==1 & (~pb[i-1]), and C-terminal (C,O) where pb[i-1]==1 & (~pb[i])
            pb_l = F.pad(pb, (1, 0), value=False)
            pb_r = F.pad(pb, (0, 1), value=False)
            is_nterm = (~pb_l) & pb_r & valid_mask
            is_cterm = pb_l & (~pb_r) & valid_mask
            if is_nterm[:, :-1].any():
                rn_nt = torch.einsum("bnc,bnxc->bnx", n0[:, :-1] - ca0[:, :-1], Q_pep) + t_new[:, :-1]
                n_final[:, :-1] = torch.where(is_nterm[:, :-1].unsqueeze(-1), rn_nt, n_final[:, :-1])
            if is_cterm[:, 1:].any():
                rc_ct = torch.einsum("bnc,bnxc->bnx", c_0[:, 1:] - ca0[:, 1:], Q_pep) + t_new[:, 1:]
                ro_ct = torch.einsum("bnc,bnxc->bnx", o0[:, 1:] - ca0[:, 1:], Q_pep) + t_new[:, 1:]
                c_final[:, 1:] = torch.where(is_cterm[:, 1:].unsqueeze(-1), rc_ct, c_final[:, 1:])
                o_final[:, 1:] = torch.where(is_cterm[:, 1:].unsqueeze(-1), ro_ct, o_final[:, 1:])

            out = torch.stack([n_final, t_new, c_final, o_final], dim=-2)
            return torch.where(valid_mask[:, :, None, None], out, c32)


class AllostericEquiRefiner(nn.Module):
    """Full-Structure Interface-Outward Coupled SE(3)-Equivariant Refiner (`FR-E` series)."""

    backbone_parameterization = "allosteric_se3"

    def __init__(
        self,
        arch_mode: str = "senm",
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
        decouple_stage1: bool = False,
        use_eq_gate: bool = False,
        use_opendde_sc: bool = False,
        use_meta_linesearch: bool = False,
        use_fast_modulators: bool = False,
        tta_steps: int = 0,
        use_policy_head: bool = False,
        ipa_rel_agg: bool = False,
        smooth_z0_cap: bool = False,
        strict_zero_init_b1_m2: bool = False,
    ) -> None:
        super().__init__()
        assert arch_mode in ("senm", "wavefront", "cpk_hinge", "wavefront_hinge", "senm_hinge"), f"Unknown arch_mode={arch_mode!r}"
        self.arch_mode = str(arch_mode)
        self.decouple_stage1 = bool(decouple_stage1)
        self.use_eq_gate = bool(use_eq_gate)
        self.use_opendde_sc = bool(use_opendde_sc)
        self.use_meta_linesearch = bool(use_meta_linesearch)
        self.use_fast_modulators = bool(use_fast_modulators)
        self.tta_steps = int(tta_steps)
        self.use_policy_head = bool(use_policy_head)
        self.hidden_size = int(hidden_size)
        self.depth = int(depth)
        self.edge_dim = int(edge_dim)
        self.num_recycles = int(num_recycles)
        self.k_intra = int(k_intra)
        self.k_inter = int(k_inter)
        self.pocket_cutoff = float(pocket_cutoff)
        self.pocket_max_nodes = int(pocket_max_nodes)

        self.register_buffer("coarse_aa_table", torch.tensor(_COARSE_AA_TABLE, dtype=torch.long), persistent=False)

        # Zone-0 embeddings (vocab=27 includes 22..26 coarse biophysical steric classes)
        self.aa_embed = nn.Embedding(27, 32)
        self.sub_embed = nn.Embedding(3, 16)
        self.role_embed = nn.Embedding(7, 16)
        self.recyc_embed = nn.Embedding(max(1, num_recycles), 16)

        # Zone-0 Node Invariants: 80D embeddings + 32D geom + 30D phys = 142D
        self.node_in = nn.Sequential(nn.Linear(142, hidden_size), RMSNorm(hidden_size), nn.SiLU())
        self.recyc_h_proj = nn.Sequential(RMSNorm(hidden_size), nn.Linear(hidden_size, hidden_size))
        nn.init.normal_(self.recyc_h_proj[1].weight, std=0.02)
        nn.init.zeros_(self.recyc_h_proj[1].bias)

        # Zone-0 Edge Invariants: 129D + 3 domain/CDR3 flags = 132D
        self.edge_in = nn.Sequential(nn.Linear(132, 96), nn.SiLU(), nn.Linear(96, edge_dim), RMSNorm(edge_dim))

        self.blocks = nn.ModuleList([
            EquiFrameBlock(
                dim=hidden_size, num_heads=num_heads, edge_dim=edge_dim, mlp_ratio=mlp_ratio,
                attn_drop=attn_drop, drop=drop, drop_path=drop_path * (i / max(1, depth - 1)),
                layer_scale_init=0.2, use_sparse_ipa=True, ipa_num_points=4,
                ipa_rel_agg=ipa_rel_agg,
            )
            for i in range(depth)
        ])

        use_hinge_r2 = arch_mode in ("wavefront_hinge", "senm_hinge")
        eff_gate_bias = float(ag_net_gate_bias) if ag_net_gate_bias is not None else (-1.6 if use_hinge_r2 else -3.5)
        eff_raw_bias = [-4.2, -4.4, -3.9, -5.2, -5.4, -5.0] if use_hinge_r2 else None
        self.rigid_head = MultiDomainPhysicsRigidHead(
            dim=hidden_size, edge_dim=edge_dim,
            ag_max_trans=ag_max_trans, ag_max_rot_deg=ag_max_rot_deg,
            vl_max_trans=vl_max_trans, vl_max_rot_deg=vl_max_rot_deg,
            ag_net_gate_bias=eff_gate_bias, ag_raw_bias_init=eff_raw_bias,
        )
        self.seed_head = Zone0ImpulseSeedHead(
            dim=hidden_size,
            use_arch_hinge=(arch_mode in ("cpk_hinge", "wavefront_hinge", "senm_hinge")),
            smooth_z0_cap=smooth_z0_cap,
        )

        if "senm" in arch_mode:
            self.prop_solver = _SENMSolver()
        elif "wavefront" in arch_mode:
            self.prop_solver = _WavefrontSolver()
        else:
            self.prop_solver = _CPKHingeSolver()

        if self.use_eq_gate:
            self.eq_h_norm = RMSNorm(hidden_size)
            self.eq_rig_mlp = nn.Sequential(nn.Linear(hidden_size + 5, 48), nn.SiLU(), nn.Linear(48, 1))
            self.eq_flex_mlp = nn.Sequential(nn.Linear(hidden_size + 5, 48), nn.SiLU(), nn.Linear(48, 1))
            for mlp in (self.eq_rig_mlp, self.eq_flex_mlp):
                nn.init.normal_(mlp[-1].weight, std=0.01)
                nn.init.zeros_(mlp[-1].bias)

        if self.use_opendde_sc:
            self.opendde_sc = OpenDDEShapeCompModule(hidden_size=hidden_size, edge_dim=edge_dim, strict_zero_init=strict_zero_init_b1_m2)
        if self.use_meta_linesearch:
            self.meta_ls = MetaLineSearchController(hidden_size=hidden_size, strict_zero_init=strict_zero_init_b1_m2)
        if self.use_fast_modulators:
            self.fast_mod = FastPhysicalModulatorBank()
        if self.use_policy_head:
            self.policy_head = GaussianImpulsePolicyHead()

    @torch.no_grad()
    def _select_zone0(
        self,
        d_inter_cb: torch.Tensor,
        cdr_mask: torch.Tensor,
        role7: torch.Tensor,
        sub_role: torch.Tensor,
        chain_type: torch.Tensor,
        valid_mask: torch.Tensor,
        coords: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N = d_inter_cb.shape
        dev = coords.device
        cb = build_virtual_cb(coords.float())
        # Detect top-24 VH-VL Fv contact pairs so VL Fv hinge has context even when distant from Ag
        fv_near = torch.zeros((B, N), dtype=torch.bool, device=dev)
        has_fv = ((sub_role == 0) & valid_mask).any(dim=-1) & ((sub_role == 1) & valid_mask).any(dim=-1)
        for b in range(B):
            if has_fv[b]:
                m0 = (sub_role[b] == 0) & valid_mask[b]
                m1 = (sub_role[b] == 1) & valid_mask[b]
                d_hl = torch.cdist(cb[b, m0], cb[b, m1], compute_mode="donot_use_mm_for_euclid_dist")
                i0 = torch.nonzero(m0, as_tuple=False).squeeze(-1)
                i1 = torch.nonzero(m1, as_tuple=False).squeeze(-1)
                fv_near[b, i0[d_hl.amin(dim=1) < 9.0]] = True
                fv_near[b, i1[d_hl.amin(dim=0) < 9.0]] = True

        pkt_lists: List[torch.Tensor] = []
        for b in range(B):
            vb = valid_mask[b]
            sel = vb & ((d_inter_cb[b] <= self.pocket_cutoff) | (cdr_mask[b] & (chain_type[b] == 0)) | (role7[b] == 4) | fv_near[b])
            for ct_val in (0, 1):
                cm = vb & (chain_type[b] == ct_val)
                cnt = int(cm.sum().item())
                if cnt > 0:
                    top = torch.topk(d_inter_cb[b].masked_fill(~cm, 1e7), k=min(28, cnt), largest=False).indices
                    sel[top] = True
            nz = torch.nonzero(sel, as_tuple=False).squeeze(-1)
            if nz.numel() > self.pocket_max_nodes:
                pri = torch.where((role7[b, nz] == 1) | (role7[b, nz] == 3), -1000.0, torch.where((cdr_mask[b, nz] & (chain_type[b, nz] == 0)) | (role7[b, nz] == 5), -500.0, 0.0))
                rank_sc = pri + d_inter_cb[b, nz]
                keep = torch.topk(rank_sc, k=self.pocket_max_nodes, largest=False).indices
                nz = nz[keep].sort().values
            pkt_lists.append(nz)

        M = max(1, max(int(p.numel()) for p in pkt_lists))
        idx_z0 = torch.zeros((B, M), dtype=torch.long, device=dev)
        val_z0 = torch.zeros((B, M), dtype=torch.bool, device=dev)
        for b, nz in enumerate(pkt_lists):
            m = int(nz.numel())
            if m > 0:
                idx_z0[b, :m] = nz
                val_z0[b, :m] = True
        return idx_z0, val_z0

    @torch.no_grad()
    def _compute_full_geom_blind32(
        self,
        coords: torch.Tensor,
        d_inter_cb: torch.Tensor,
        d_locus: torch.Tensor,
        chain_type: torch.Tensor,
        role7: torch.Tensor,
        valid_mask: torch.Tensor,
        pb_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Strictly sequence-blind 32D geometric invariants across all N residues."""
        B, N = coords.shape[:2]
        n_at, ca, c_at = coords[:, :, 0].float(), coords[:, :, 1].float(), coords[:, :, 2].float()
        cb = build_virtual_cb(coords.float())

        cos_phi = coords.new_zeros((B, N)); sin_phi = coords.new_zeros((B, N))
        cos_psi = coords.new_zeros((B, N)); sin_psi = coords.new_zeros((B, N))
        cos_omg = coords.new_ones((B, N));  sin_omg = coords.new_zeros((B, N))
        if N > 1:
            pb_f = valid_mask[:, :-1] & valid_mask[:, 1:] if pb_mask is None else (pb_mask.bool() & valid_mask[:, :-1] & valid_mask[:, 1:])
            c_ph, s_ph = _dihedral_cos_sin(c_at[:, :-1], n_at[:, 1:], ca[:, 1:], c_at[:, 1:])
            cos_phi[:, 1:] = torch.where(pb_f, c_ph, cos_phi[:, 1:])
            sin_phi[:, 1:] = torch.where(pb_f, s_ph, sin_phi[:, 1:])
            c_ps, s_ps = _dihedral_cos_sin(n_at[:, :-1], ca[:, :-1], c_at[:, :-1], n_at[:, 1:])
            cos_psi[:, :-1] = torch.where(pb_f, c_ps, cos_psi[:, :-1])
            sin_psi[:, :-1] = torch.where(pb_f, s_ps, sin_psi[:, :-1])
            c_om, s_om = _dihedral_cos_sin(ca[:, :-1], c_at[:, :-1], n_at[:, 1:], ca[:, 1:])
            cos_omg[:, :-1] = torch.where(pb_f, c_om, cos_omg[:, :-1])
            sin_omg[:, :-1] = torch.where(pb_f, s_om, sin_omg[:, :-1])

        d_nca = (torch.sqrt((n_at - ca).square().sum(dim=-1) + 1e-12) - 1.458) * 10.0
        d_cac = (torch.sqrt((c_at - ca).square().sum(dim=-1) + 1e-12) - 1.525) * 10.0
        dot_cbn = ((cb - ca) * (n_at - ca)).sum(dim=-1)

        d_ca = torch.cdist(ca, ca, compute_mode="donot_use_mm_for_euclid_dist")
        same_c = (chain_type.unsqueeze(2) == chain_type.unsqueeze(1)) & valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1)
        diff_c = (chain_type.unsqueeze(2) != chain_type.unsqueeze(1)) & valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1)
        intra_cnt = ((d_ca < 10.0) & same_c).float().sum(dim=-1) / 20.0
        inter_8 = ((d_ca < 8.0) & diff_c).float().sum(dim=-1) / 8.0
        inter_12 = ((d_ca < 12.0) & diff_c).float().sum(dim=-1) / 16.0

        geom32 = torch.cat([
            torch.stack([
                cos_phi, sin_phi, cos_psi, sin_psi, cos_omg, sin_omg,
                d_nca, d_cac, dot_cbn, intra_cnt, inter_8, inter_12,
                torch.log1p(d_locus), (role7 == 1).float(), (role7 == 3).float(), (role7 == 5).float(),
            ], dim=-1),
            _rbf(d_inter_cb.clamp_max(20.0), 2.0, 18.0, 16),
        ], dim=-1)
        return geom32 * valid_mask.unsqueeze(-1).float()

    @torch.no_grad()
    def _build_z0_edges(
        self,
        coords_pkt: torch.Tensor,
        ct_pkt: torch.Tensor,
        sr_pkt: torch.Tensor,
        r7_pkt: torch.Tensor,
        val_pkt: torch.Tensor,
        idx_pkt: torch.Tensor,
        pb_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, M, _, _ = coords_pkt.shape
        dev = coords_pkt.device
        R_pkt, t_pkt = backbone_frames(coords_pkt.float())
        cb_pkt = build_virtual_cb(coords_pkt.float())
        atoms5 = torch.cat([coords_pkt.float(), cb_pkt.unsqueeze(-2)], dim=-2)

        d_ca = torch.cdist(t_pkt, t_pkt, compute_mode="donot_use_mm_for_euclid_dist")
        eye = torch.eye(M, dtype=torch.bool, device=dev).unsqueeze(0)
        vp = val_pkt.unsqueeze(2) & val_pkt.unsqueeze(1)
        same = vp & (ct_pkt.unsqueeze(2) == ct_pkt.unsqueeze(1)) & (~eye)
        diff = vp & (ct_pkt.unsqueeze(2) != ct_pkt.unsqueeze(1)) & (d_ca < 20.0)

        ki = min(self.k_intra, M)
        kx = min(self.k_inter, M)
        vi, idxi = torch.topk(-d_ca.masked_fill(~same, 1e6), k=ki, dim=-1)
        oki = (-vi) < 1e5
        vx, idxx = torch.topk(-d_ca.masked_fill(~diff, 1e6), k=kx, dim=-1)
        okx = (-vx) < 20.0

        nbr_idx = torch.cat([idxi, idxx], dim=-1)
        nbr_valid = torch.cat([oki, okx], dim=-1)
        nbr_inter = torch.cat([torch.zeros_like(oki), okx], dim=-1)
        nbr_idx = torch.where(nbr_valid, nbr_idx, 0)

        b_idx = torch.arange(B, device=dev)[:, None, None]
        aj = atoms5[b_idx, nbr_idx]; ai = atoms5.unsqueeze(2)
        Rj = R_pkt[b_idx, nbr_idx]; tj = t_pkt[b_idx, nbr_idx]
        _pd = lambda p, q: torch.sqrt((p - q).square().sum(dim=-1) + 1e-12)
        d_pair = torch.stack([
            _pd(ai[..., 1, :], aj[..., 1, :]), _pd(ai[..., 4, :], aj[..., 4, :]),
            _pd(ai[..., 0, :], aj[..., 3, :]), _pd(ai[..., 3, :], aj[..., 0, :]),
            _pd(ai[..., 1, :], aj[..., 4, :]), _pd(ai[..., 4, :], aj[..., 1, :]),
        ], dim=-1)
        rbf6 = _rbf(d_pair.clamp_max(20.0), 2.0, 18.0, 16).reshape(B, M, ki + kx, 96)

        u_ij = (tj - t_pkt.unsqueeze(2)) / torch.sqrt((tj - t_pkt.unsqueeze(2)).square().sum(dim=-1, keepdim=True) + 1e-8)
        dir_i = torch.einsum("bmkx,bmxc->bmkc", u_ij, R_pkt)
        dir_j = torch.einsum("bmkx,bmkxc->bmkc", -u_ij, Rj)
        R_rel = torch.matmul(R_pkt.unsqueeze(2).transpose(-2, -1), Rj).reshape(B, M, ki + kx, 9)

        sep = (idx_pkt[b_idx, nbr_idx] - idx_pkt.unsqueeze(2)).float()
        is_inter_f = nbr_inter.float().unsqueeze(-1)
        is_pep = ((~nbr_inter) & nbr_valid & (sep.abs() == 1.0))
        if pb_mask is not None and pb_mask.shape[1] > 0:
            mo = torch.minimum(idx_pkt.unsqueeze(2), idx_pkt[b_idx, nbr_idx]).clamp_max(pb_mask.shape[1] - 1)
            is_pep = is_pep & pb_mask[b_idx, mo].bool()
        sep_clip = (sep.clamp(-32.0, 32.0) / 32.0).unsqueeze(-1) * (~nbr_inter).float().unsqueeze(-1)
        sep_rbf = _rbf(torch.log1p(sep.abs()).clamp_max(4.5), 0.0, 4.5, 15) * (~nbr_inter).float().unsqueeze(-1)

        sr_j = sr_pkt[b_idx, nbr_idx]
        r7_j = r7_pkt[b_idx, nbr_idx]
        is_vh_vl = ((~nbr_inter) & (sr_pkt.unsqueeze(-1) != sr_j)).float().unsqueeze(-1)
        same_sub = ((sr_pkt.unsqueeze(-1) == sr_j) & (~nbr_inter)).float().unsqueeze(-1)
        any_cdr3 = (((r7_pkt == 1) | (r7_pkt == 3)).unsqueeze(-1) | ((r7_j == 1) | (r7_j == 3))).float().unsqueeze(-1)

        edge_raw = torch.cat([rbf6, dir_i, dir_j, R_rel, is_inter_f, is_pep.float().unsqueeze(-1), sep_clip, sep_rbf, is_vh_vl, same_sub, any_cdr3], dim=-1)
        return edge_raw * nbr_valid.unsqueeze(-1).float(), nbr_idx, nbr_valid, nbr_inter, R_pkt, t_pkt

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
    ) -> Dict[str, Any]:
        B = x_cur.shape[0]
        dev = x_cur.device
        b_idx = torch.arange(B, device=dev).unsqueeze(1)
        sub_role, role7 = meta["sub_role"], meta["role7"]
        d_inter_cb, gamma0 = meta["d_inter_cb"], meta["gamma0"]

        # Stage 1: Multi-Domain Rigid Co-Docking (VH gauge + VL Fv tilt + Ag epitope rigid)
        x_macro, dt_ag, om_ag, dt_vl, piv_info = self.rigid_head(
            h=h, e=e, coords=x_cur, force_feat=ff_cur, chain_type=chain_type,
            sub_role=sub_role, has_vl=meta["has_vl"], d_inter_cb=d_inter_cb,
            valid_mask=valid_mask, idx_pkt=idx_z0, nbr_idx=nbr_idx, nbr_valid=nbr_valid,
            nbr_inter=nbr_inter, ct_pkt=ct_pkt, sr_pkt=sr_pkt, val_pkt=val_z0,
            R_pkt=R_pkt, t_pkt=t_pkt, mod_dict=mod_dict,
        )
        om_vl = piv_info["om_vl"]

        # Optional EquilibriumTrustGate for Stage 1 (strictly SE(3)-invariant physical damping)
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
                if mod_dict is not None:
                    rig_logit = rig_logit + mod_dict["eq_rig_shift"]
                g_eq_rig = torch.sigmoid(rig_logit)
                if ls_ctrl is not None:
                    g_eq_rig = (g_eq_rig * ls_ctrl["scale_rig"]).clamp(0.0, 1.5)
                dt_ag = dt_ag * g_eq_rig
                om_ag = om_ag * g_eq_rig
                dt_vl = dt_vl * g_eq_rig
                om_vl = om_vl * g_eq_rig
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
            if ag_noise_6 is not None:
                dt_ag = _safe_norm_vec(dt_ag + ag_noise_6[:, :3], self.rigid_head.ag_max_trans)
                om_ag = _safe_norm_vec(om_ag + ag_noise_6[:, 3:6], self.rigid_head.ag_max_rot)
                p_ag_c = piv_info["p_ag"]
                R_ag_g = _so3_exp_batch(om_ag)
                x_ag_g = torch.einsum("bnac,bxc->bnax", x_cur.float() - p_ag_c[:, None, None, :], R_ag_g) + (p_ag_c + dt_ag)[:, None, None, :]
                ag_full_m = (chain_type == 1) & valid_mask
                x_macro = torch.where(ag_full_m[:, :, None, None], x_ag_g, x_macro)

        # Optional gradient decoupling: Stage 2 refines strictly on top of realized post-rigid pose x_macro_s2
        x_macro_s2 = x_macro if keep_s1_grad else (x_macro.detach() if self.decouple_stage1 else x_macro)

        # Online fast post-rigid analytical CrysA clash refresh on x_macro_s2
        ff_clash_post, _ = compute_post_rigid_clash_local(x_macro_s2, chain_type, valid_mask, aatype)
        ff_clash_post_z0 = ff_clash_post[b_idx, idx_z0]

        # Active Zone-0 impulse & scalar seed
        f_drive_w, tau_drive_w, u_loc_z0, h_inj_z0, _ = self.seed_head(
            h_z0=h, ff_z0=ff_z0, ff_clash_post_z0=ff_clash_post_z0,
            coords_macro=x_macro_s2, aatype=aatype, role7=role7, idx_z0=idx_z0, val_z0=val_z0,
            loop_arch=meta["loop_arch"], loop_seg_id=meta["loop_seg_id"],
            loop_stem_l=meta["loop_stem_l"], loop_stem_r=meta["loop_stem_r"],
            mod_dict=mod_dict, noise_z0_loc=z0_noise_6,
        )

        # Optional EquilibriumTrustGate for Stage 2 flexible drive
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
                if mod_dict is not None:
                    flex_logit = flex_logit + mod_dict["eq_flex_shift"]
                g_eq_flex = torch.sigmoid(flex_logit)
                if ls_ctrl is not None:
                    g_eq_flex = (g_eq_flex * ls_ctrl["scale_flex"]).clamp(0.0, 1.5)
                f_drive_w = f_drive_w * g_eq_flex.unsqueeze(-1)
                tau_drive_w = tau_drive_w * g_eq_flex.unsqueeze(-1)
                u_loc_z0 = u_loc_z0 * g_eq_flex.unsqueeze(-1)
        else:
            g_eq_flex = x_cur.new_ones((B, 1), dtype=torch.float32)

        gamma0_eff = gamma0
        if self.use_opendde_sc:
            gamma0_eff = self.opendde_sc.modulate_gamma0(gamma0_eff, ff_cur, role7, valid_mask)
        if ls_ctrl is not None:
            gamma0_eff = gamma0_eff / ls_ctrl["scale_tether"]
        if mod_dict is not None:
            role_g = mod_dict["role7_comp_gain"].gather(1, role7.clamp(0, 6))
            gamma0_eff = (gamma0_eff * role_g).clamp(0.03, 1.5)

        # Stage 2: Full-Structure Interface-Outward Coupled Propagation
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
    ) -> Dict[str, Any]:
        B = x_cur.shape[0]
        dev = x_cur.device
        meta = infer_subchains_and_roles(x_cur, chain_type, cdr_mask, valid_mask, peptide_bond_mask, chain_ids=chain_ids)
        sub_role, role7 = meta["sub_role"], meta["role7"]
        d_inter_cb, d_locus = meta["d_inter_cb"], meta["d_locus"]

        idx_z0, val_z0 = self._select_zone0(d_inter_cb, cdr_mask, role7, sub_role, chain_type, valid_mask, x_cur)
        b_idx = torch.arange(B, device=dev).unsqueeze(1)

        # Optional Meta-Learned Line-Search Feedback & Geodesic Backtracking on rec >= 1
        ls_ctrl = None
        dh_fb = None
        if self.use_meta_linesearch and rec > 0 and (x_prev is not None) and (ff_prev is not None):
            dh_fb, ls_ctrl = self.meta_ls.compute_feedback_and_controls(
                x_prev=x_prev, ff_prev=ff_prev, x_cur=x_cur, ff_cur=ff_cur,
                d_inter_cb=d_inter_cb, chain_type=chain_type, aatype=aatype,
                valid_mask=valid_mask, idx_z0=idx_z0, val_z0=val_z0,
            )
            # Apply differentiable SE(3) geodesic backtrack on x_cur before Recycle 1!
            x_cur = self.meta_ls.geodesic_backtrack_coords(x_prev, x_cur, ls_ctrl["beta_bt"], valid_mask)
            meta = infer_subchains_and_roles(x_cur, chain_type, cdr_mask, valid_mask, peptide_bond_mask, chain_ids=chain_ids)
            sub_role, role7 = meta["sub_role"], meta["role7"]
            d_inter_cb, d_locus = meta["d_inter_cb"], meta["d_locus"]

        # Role-stratified asymmetric Zone-0 AA masking -> half UNK(20), half 5-class coarse steric token(22..26)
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

        edge_raw, nbr_idx, nbr_valid, nbr_inter, R_pkt, t_pkt = self._build_z0_edges(
            x_cur[b_idx, idx_z0], ct_pkt, sr_pkt, r7_pkt, val_z0, idx_z0, peptide_bond_mask
        )
        e = self.edge_in(edge_raw)
        if self.use_opendde_sc:
            dh_sc, de_sc, _ = self.opendde_sc.compute_node_edge_residuals(
                x_cur, chain_type, valid_mask, idx_z0, val_z0, nbr_idx, nbr_valid, nbr_inter, R_pkt, t_pkt
            )
            h = (h + dh_sc) * val_z0.unsqueeze(-1).float()
            e = (e + de_sc) * nbr_valid.unsqueeze(-1).float()

        for blk in self.blocks:
            h, e = blk(h=h, e=e, nbr_idx=nbr_idx, nbr_valid=nbr_valid, val_pkt=val_z0, R_pkt=R_pkt, t_pkt=t_pkt)
            h = h * val_z0.unsqueeze(-1).float()

        return {
            "x_cur": x_cur, "meta": meta, "h": h, "e": e, "ff_z0": ff_z0,
            "idx_z0": idx_z0, "val_z0": val_z0, "nbr_idx": nbr_idx, "nbr_valid": nbr_valid,
            "nbr_inter": nbr_inter, "ct_pkt": ct_pkt, "sr_pkt": sr_pkt, "R_pkt": R_pkt, "t_pkt": t_pkt,
            "ls_ctrl": ls_ctrl,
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
        """Run K-recycle full-structure interface-outward refinement."""
        B, N, _, _ = x0.shape
        dev = x0.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            x_cur = x0.float()
            vf = valid_mask.float().unsqueeze(-1)
            center = (x_cur[:, :, 1, :] * vf).sum(dim=1, keepdim=True) / vf.sum(dim=1, keepdim=True).clamp_min(1.0)
            x_cur = torch.where(valid_mask[:, :, None, None], x_cur - center.unsqueeze(2), x_cur.new_zeros(()))

        # Full-complex previous Zone-0 hidden memory so dynamic Zone-0 updates preserve aligned residue states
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
                chain_ids=chain_ids,
            )
            x_work = tr["x_cur"]
            meta = tr["meta"]
            h, e = tr["h"], tr["e"]

            mod_dict = None
            l_self_before = None
            l_self_after = None
            if self.use_fast_modulators and (self.tta_steps >= 1) and (rec == self.num_recycles - 1):
                # First-Order Meta-SGD / FOMAML inner-loop test-time physical adaptation (100% label-free!)
                with torch.enable_grad():
                    phi_leaf = self.fast_mod.phi0.detach().unsqueeze(0).expand(B, -1).clone().requires_grad_(True)
                    for _tstep in range(self.tta_steps):
                        md_try = self.fast_mod.unpack(phi_leaf)
                        dec_try = self._decode_stage1_stage2(
                            h=h.detach(), e=e.detach(), x_cur=x_work.detach(), ff_cur=ff_cur.detach(),
                            ff_z0=tr["ff_z0"].detach(), aatype=aatype, chain_type=chain_type,
                            cdr_mask=cdr_mask, valid_mask=valid_mask, peptide_bond_mask=peptide_bond_mask,
                            meta=meta, idx_z0=tr["idx_z0"], val_z0=tr["val_z0"],
                            nbr_idx=tr["nbr_idx"], nbr_valid=tr["nbr_valid"], nbr_inter=tr["nbr_inter"],
                            ct_pkt=tr["ct_pkt"], sr_pkt=tr["sr_pkt"], R_pkt=tr["R_pkt"], t_pkt=tr["t_pkt"],
                            chain_ids=chain_ids, ls_ctrl=(None if tr["ls_ctrl"] is None else {k: v.detach() for k, v in tr["ls_ctrl"].items()}),
                            mod_dict=md_try, keep_s1_grad=True,
                        )
                        ls_per_b = compute_self_supervised_phys_loss_per_sample(
                            dec_try["x_next"], x_work.detach(), chain_type, cdr_mask,
                            meta["d_locus"], aatype, valid_mask, peptide_bond_mask,
                        )
                        if l_self_before is None:
                            l_self_before = float(ls_per_b.detach().mean().item())
                        g_phi = torch.autograd.grad(ls_per_b.sum(), phi_leaf, create_graph=False)[0]
                        g_phi = torch.nan_to_num(g_phi, nan=0.0, posinf=0.0, neginf=0.0).clamp(-2.0, 2.0)
                        if _tstep < self.tta_steps - 1:
                            phi_leaf = (phi_leaf - self.fast_mod.get_inner_lr().detach().unsqueeze(0) * g_phi).detach().requires_grad_(True)
                    # Differentiable outer connection to (phi0, log_inner_lr) during training; exact adapted phi during eval
                    phi_adapted = self.fast_mod.phi0.unsqueeze(0) - self.fast_mod.get_inner_lr().unsqueeze(0) * g_phi.detach()
                mod_dict = self.fast_mod.unpack(phi_adapted)

            dec = self._decode_stage1_stage2(
                h=h, e=e, x_cur=x_work, ff_cur=ff_cur, ff_z0=tr["ff_z0"],
                aatype=aatype, chain_type=chain_type, cdr_mask=cdr_mask, valid_mask=valid_mask,
                peptide_bond_mask=peptide_bond_mask, meta=meta, idx_z0=tr["idx_z0"], val_z0=tr["val_z0"],
                nbr_idx=tr["nbr_idx"], nbr_valid=tr["nbr_valid"], nbr_inter=tr["nbr_inter"],
                ct_pkt=tr["ct_pkt"], sr_pkt=tr["sr_pkt"], R_pkt=tr["R_pkt"], t_pkt=tr["t_pkt"],
                chain_ids=chain_ids, ls_ctrl=tr["ls_ctrl"], mod_dict=mod_dict,
            )
            x_next = dec["x_next"]
            x_macro = dec["x_macro"]
            x_macro_s2 = dec["x_macro_s2"]
            piv_info = dec["piv_info"]

            if l_self_before is not None:
                with torch.no_grad():
                    l_self_after = float(compute_self_supervised_phys_loss_per_sample(
                        x_next.detach(), x_work.detach(), chain_type, cdr_mask,
                        meta["d_locus"], aatype, valid_mask, peptide_bond_mask,
                    ).mean().item())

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
            if l_self_before is not None:
                rec_dict["l_self_before"] = l_self_before
                rec_dict["l_self_after"] = l_self_after
            recycle_outputs.append(rec_dict)

            x_prev = x_cur.detach()
            ff_prev = ff_cur.detach()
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
        ref_model: Optional["AllostericEquiRefiner"] = None,
    ) -> Dict[str, Any]:
        """Shared-trunk G-trajectory stochastic rollout on the final recycle for GT-GRPO & Trajectory-DPO."""
        assert self.use_policy_head, "forward_rl_group requires use_policy_head=True"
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

        # Run early recycles deterministically with no_grad to anchor trunk cleanly
        for rec in range(self.num_recycles - 1):
            with torch.no_grad():
                ff_cur = init_force_feat if (rec == 0 and init_force_feat is not None) else force_fn(x_cur.detach())
                tr = self._run_trunk_recycle(
                    rec=rec, x_cur=x_cur, ff_cur=ff_cur, h_prev_full=h_prev_full,
                    x_prev=x_prev, ff_prev=ff_prev, aatype=aatype, chain_type=chain_type,
                    cdr_mask=cdr_mask, valid_mask=valid_mask, peptide_bond_mask=peptide_bond_mask,
                    chain_ids=chain_ids,
                )
                dec0 = self._decode_stage1_stage2(
                    h=tr["h"], e=tr["e"], x_cur=tr["x_cur"], ff_cur=ff_cur, ff_z0=tr["ff_z0"],
                    aatype=aatype, chain_type=chain_type, cdr_mask=cdr_mask, valid_mask=valid_mask,
                    peptide_bond_mask=peptide_bond_mask, meta=tr["meta"], idx_z0=tr["idx_z0"], val_z0=tr["val_z0"],
                    nbr_idx=tr["nbr_idx"], nbr_valid=tr["nbr_valid"], nbr_inter=tr["nbr_inter"],
                    ct_pkt=tr["ct_pkt"], sr_pkt=tr["sr_pkt"], R_pkt=tr["R_pkt"], t_pkt=tr["t_pkt"],
                    chain_ids=chain_ids, ls_ctrl=tr["ls_ctrl"],
                )
                x_prev = x_cur.detach()
                ff_prev = ff_cur.detach()
                h_prev_full = x_cur.new_zeros((B, N, self.hidden_size))
                h_prev_full[b_idx, tr["idx_z0"]] = tr["h"]
                x_cur = dec0["x_next"].detach()

        # Final recycle: compute trunk ONCE, then roll out deterministic mean + G stochastic trajectories!
        rec_f = self.num_recycles - 1
        ff_cur = init_force_feat if (rec_f == 0 and init_force_feat is not None) else force_fn(x_cur.detach())
        tr = self._run_trunk_recycle(
            rec=rec_f, x_cur=x_cur, ff_cur=ff_cur, h_prev_full=h_prev_full,
            x_prev=x_prev, ff_prev=ff_prev, aatype=aatype, chain_type=chain_type,
            cdr_mask=cdr_mask, valid_mask=valid_mask, peptide_bond_mask=peptide_bond_mask,
            chain_ids=chain_ids,
        )
        x_work = tr["x_cur"]
        meta = tr["meta"]
        h, e = tr["h"], tr["e"]
        dec_mu = self._decode_stage1_stage2(
            h=h, e=e, x_cur=x_work, ff_cur=ff_cur, ff_z0=tr["ff_z0"],
            aatype=aatype, chain_type=chain_type, cdr_mask=cdr_mask, valid_mask=valid_mask,
            peptide_bond_mask=peptide_bond_mask, meta=meta, idx_z0=tr["idx_z0"], val_z0=tr["val_z0"],
            nbr_idx=tr["nbr_idx"], nbr_valid=tr["nbr_valid"], nbr_inter=tr["nbr_inter"],
            ct_pkt=tr["ct_pkt"], sr_pkt=tr["sr_pkt"], R_pkt=tr["R_pkt"], t_pkt=tr["t_pkt"],
            chain_ids=chain_ids, ls_ctrl=tr["ls_ctrl"],
        )

        # Compute reference policy means/stds if ref_model provided
        mu_ag = torch.cat([dec_mu["dt_ag_mu"], dec_mu["om_ag_mu"]], dim=-1)    # [B, 6]
        mu_z0 = dec_mu["u_loc_z0"]                                              # [B, M, 6]
        role_p = meta["role7"][b_idx, tr["idx_z0"]]                             # [B, M]
        std_ag = self.policy_head.get_ag_std().unsqueeze(0).expand(B, -1)       # [B, 6]
        std_z0 = self.policy_head.get_z0_std(role_p)                            # [B, M, 6]
        val_z0_m = tr["val_z0"].unsqueeze(-1).expand(-1, -1, 6)

        if ref_model is not None:
            with torch.no_grad():
                tr_r = ref_model._run_trunk_recycle(
                    rec=rec_f, x_cur=x_cur, ff_cur=ff_cur, h_prev_full=h_prev_full,
                    x_prev=x_prev, ff_prev=ff_prev, aatype=aatype, chain_type=chain_type,
                    cdr_mask=cdr_mask, valid_mask=valid_mask, peptide_bond_mask=peptide_bond_mask,
                    chain_ids=chain_ids,
                )
                dec_r = ref_model._decode_stage1_stage2(
                    h=tr_r["h"], e=tr_r["e"], x_cur=tr_r["x_cur"], ff_cur=ff_cur, ff_z0=tr_r["ff_z0"],
                    aatype=aatype, chain_type=chain_type, cdr_mask=cdr_mask, valid_mask=valid_mask,
                    peptide_bond_mask=peptide_bond_mask, meta=tr_r["meta"], idx_z0=tr_r["idx_z0"], val_z0=tr_r["val_z0"],
                    nbr_idx=tr_r["nbr_idx"], nbr_valid=tr_r["nbr_valid"], nbr_inter=tr_r["nbr_inter"],
                    ct_pkt=tr_r["ct_pkt"], sr_pkt=tr_r["sr_pkt"], R_pkt=tr_r["R_pkt"], t_pkt=tr_r["t_pkt"],
                    chain_ids=chain_ids, ls_ctrl=tr_r["ls_ctrl"],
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

        # Sample G trajectories (include g=0 as deterministic mean anchor for low-variance baseline!)
        coords_g_list = []
        logp_g_list = []
        logp_ref_list = []
        M_z0 = tr["idx_z0"].shape[1]
        for g_i in range(G):
            with torch.no_grad():
                if g_i == 0:
                    eps_ag = torch.zeros_like(mu_ag)
                    eps_z0 = torch.zeros_like(mu_z0)
                else:
                    eps_ag = torch.randn_like(mu_ag) * std_ag.detach()
                    eps_z0 = torch.randn_like(mu_z0) * std_z0.detach() * tr["val_z0"].float().unsqueeze(-1)
                act_ag = mu_ag.detach() + eps_ag
                act_z0 = mu_z0.detach() + eps_z0
                dec_g = self._decode_stage1_stage2(
                    h=h.detach(), e=e.detach(), x_cur=x_work.detach(), ff_cur=ff_cur.detach(),
                    ff_z0=tr["ff_z0"].detach(), aatype=aatype, chain_type=chain_type,
                    cdr_mask=cdr_mask, valid_mask=valid_mask, peptide_bond_mask=peptide_bond_mask,
                    meta=meta, idx_z0=tr["idx_z0"], val_z0=tr["val_z0"],
                    nbr_idx=tr["nbr_idx"], nbr_valid=tr["nbr_valid"], nbr_inter=tr["nbr_inter"],
                    ct_pkt=tr["ct_pkt"], sr_pkt=tr["sr_pkt"], R_pkt=tr["R_pkt"], t_pkt=tr["t_pkt"],
                    chain_ids=chain_ids, ls_ctrl=(None if tr["ls_ctrl"] is None else {k: v.detach() for k, v in tr["ls_ctrl"].items()}),
                    ag_noise_6=eps_ag, z0_noise_6=eps_z0,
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
            "coords_bg": torch.stack(coords_g_list, dim=1),        # [B, G, N, 4, 3]
            "logp_bg": torch.stack(logp_g_list, dim=1),            # [B, G]
            "logp_ref_bg": torch.stack(logp_ref_list, dim=1),      # [B, G]
            "kl_b": kl_b,                                          # [B]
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
