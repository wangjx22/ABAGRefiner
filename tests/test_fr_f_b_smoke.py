"""Smoke tests for SynergyEquiRefiner (FR-F_B): parameter count, SE(3)-equivariance, peptide closure, and eval() determinism."""
from __future__ import annotations

import math
import torch

from dhn_jit.models.synergy_equi_refiner import SynergyEquiRefiner


def _make_synthetic_complex(
    B: int = 1,
    N_ab: int = 24,
    N_ag: int = 16,
    has_vl: bool = True,
    seed: int = 42,
):
    g = torch.Generator().manual_seed(seed)
    N = N_ab + N_ag
    # Idealized backbone chain along x-axis with realistic C-N ~ 1.33 A
    x0 = torch.zeros((B, N, 4, 3), dtype=torch.float32)
    for b in range(B):
        for i in range(N):
            is_ag = i >= N_ab
            base_x = (i - N_ab) * 3.8 if is_ag else i * 3.8
            base_y = 6.5 if is_ag else 0.0
            base_z = 0.4 * math.sin(i * 0.5)
            center = torch.tensor([base_x, base_y, base_z])
            # N, CA, C, O offsets
            x0[b, i, 0] = center + torch.tensor([-1.20, 0.25, 0.0])
            x0[b, i, 1] = center + torch.tensor([0.00, 0.00, 0.0])
            x0[b, i, 2] = center + torch.tensor([1.45, 0.15, 0.0])
            x0[b, i, 3] = center + torch.tensor([2.00, 1.20, 0.0])
        x0[b] += 0.03 * torch.randn((N, 4, 3), generator=g)

    aatype = torch.randint(0, 20, (B, N), generator=g)
    chain_type = torch.zeros((B, N), dtype=torch.long)
    chain_type[:, N_ab:] = 1

    cdr_mask = torch.zeros((B, N), dtype=torch.bool)
    cdr_mask[:, 8:14] = True
    fine_mask = cdr_mask.clone()
    valid_mask = torch.ones((B, N), dtype=torch.bool)

    peptide_bond_mask = torch.ones((B, N - 1), dtype=torch.bool)
    peptide_bond_mask[:, N_ab - 1] = False
    if has_vl:
        peptide_bond_mask[:, (N_ab // 2) - 1] = False
        chain_ids = [["H"] * (N_ab // 2) + ["L"] * (N_ab - N_ab // 2) + ["A"] * N_ag for _ in range(B)]
    else:
        chain_ids = [["H"] * N_ab + ["A"] * N_ag for _ in range(B)]

    return {
        "x0": x0,
        "aatype": aatype,
        "chain_type": chain_type,
        "cdr_mask": cdr_mask,
        "fine_mask": fine_mask,
        "valid_mask": valid_mask,
        "peptide_bond_mask": peptide_bond_mask,
        "chain_ids": chain_ids,
    }


def _dummy_force_fn(x: torch.Tensor) -> torch.Tensor:
    """Strictly SE(3)-invariant 46D zero force stub for unit testing."""
    B, N, _, _ = x.shape
    return x.new_zeros((B, N, 46))


def _random_rotation(seed: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn((3, 3), generator=g))
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def test_fr_f_b_instantiation_and_param_count():
    """Verify FR-F_B instantiates cleanly with ~986.2K parameters."""
    model = SynergyEquiRefiner(clean_b_fixes=True, num_recycles=2)
    n_params = sum(p.numel() for p in model.parameters())
    assert 980_000 < n_params < 995_000, f"Unexpected param count: {n_params}"


def test_fr_f_b_se3_equivariance_and_peptide_conservation():
    """Verify strict SE(3) equivariance (<5e-3 A) and C-N peptide conservation (<=2e-3 A) on a Fab complex."""
    model = SynergyEquiRefiner(clean_b_fixes=True, num_recycles=2).eval()
    batch = _make_synthetic_complex(B=1, has_vl=True, seed=11)

    with torch.enable_grad():
        out1, _ = model(**batch, force_fn=_dummy_force_fn)

    Q = _random_rotation(seed=99)
    d = torch.tensor([12.5, -7.3, 4.1])
    batch_rot = dict(batch)
    batch_rot["x0"] = batch["x0"] @ Q.T + d

    with torch.enable_grad():
        out2, _ = model(**batch_rot, force_fn=_dummy_force_fn)

    expected = out1 @ Q.T + d
    se3_err = (out2 - expected).abs().max().item()
    assert se3_err < 5e-3, f"SE(3) equivariance error too large: {se3_err}"

    pb = batch["peptide_bond_mask"]
    d_cn_in = torch.linalg.norm(batch["x0"][:, :-1, 2] - batch["x0"][:, 1:, 0], dim=-1)[pb]
    d_cn_out = torch.linalg.norm(out1[:, :-1, 2] - out1[:, 1:, 0], dim=-1)[pb]
    cn_rmse = torch.sqrt(((d_cn_out - d_cn_in) ** 2).mean()).item()
    assert cn_rmse <= 0.002, f"Peptide bond drift exceeded 0.002 A: {cn_rmse}"


def test_fr_f_b_vhh_determinism_and_no_state_mutation():
    """Verify deterministic eval() output and zero persistent weight mutation during Meta-SGD TTA on VHH."""
    model = SynergyEquiRefiner(clean_b_fixes=True, num_recycles=2).eval()
    snap = {k: v.detach().clone() for k, v in model.state_dict().items()}
    batch = _make_synthetic_complex(B=1, has_vl=False, seed=23)

    out_a, _ = model(**batch, force_fn=_dummy_force_fn)
    out_b, _ = model(**batch, force_fn=_dummy_force_fn)

    det_err = (out_a - out_b).abs().max().item()
    assert det_err < 1e-4, f"Non-deterministic eval() output: {det_err}"
    for k, v in model.state_dict().items():
        assert torch.equal(v, snap[k]), f"eval() mutated parameter {k}"
