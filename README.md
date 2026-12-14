# ABAGRefiner (`SynergyEquiRefiner` / `FR-F_B`)

**Precision-Balanced Allosteric $\mathrm{SE}(3)$-Equivariant Refinement for Antibody–Antigen Complexes.**

`ABAGRefiner` packages the flagship **`FR-F_B`** model (`SynergyEquiRefiner`, **986.2K parameters**, `clean_b_fixes=True`), along with its training, automated 5-gate audit, and unified evaluation suite.

---

## Core Architecture

`SynergyEquiRefiner` refines a 4-atom $(\mathrm{N}, \mathrm{C}_\alpha, \mathrm{C}, \mathrm{O})$ antibody–antigen backbone over $R=2$ weight-shared outer recycles:

1. **Pocket-Scoped $\mathrm{SE}(3)$ Trunk + $K_1$ Conditioning (`EquiFrameBlock`)**:
   Operates on an active Zone-0 pocket ($M \le 224$ residues covering the $12\,\text{\AA}$ interface, CDR loops, Vernier framework, and VH–VL contacts) with translation-invariant relative-point SparseIPA, zero-initialized AdaLN conditioning, and a Newton's-3rd-law symmetric Top-32 interface pair-triangle.
2. **Decoupled Stage-1 Rigid Co-Docking**:
   Fixes $\mathrm{VH}$ as the reference gauge, predicts bounded $\mathrm{SE}(3)$ updates for $\mathrm{VL}$ and the antigen, and detaches gradients (`decouple_stage1=True`) before Stage-2.
3. **Stage-2 Screened Elastic Network (`_SENMSolver`) + Peptide Closure**:
   Injects localized impulses into a strictly symmetric positive-definite (SPD) anisotropic elastic network solved via 12 differentiable PCG iterations, followed by exact frame reconstruction and relative peptide-bond closure ($|\Delta d_{\mathrm{CN}}| \le 0.00041\,\text{\AA}$).
4. **Label-Free 36D Meta-SGD Test-Time Adaptation ($M_3$)**:
   Adapts 36 bounded physical modulators over 2 inner steps on a strictly label-free, $\mathrm{SE}(3)$-invariant physical energy funnel during both training and `eval()` without mutating persistent weights.
5. **Precision-Balanced Anti-Goodhart Objective ($\mathcal{L}_{\mathrm{DockQ}_{F_1}}$)**:
   Replaces recall-only $F_{\mathrm{nat}}$ with `0.85 F1 + 0.15 Recall` to prevent contact-squeezing collapse.

---

## Verified Benchmark Summary

| Benchmark / Policy | $\Delta\mathrm{DockQ}$ | $\Delta\mathrm{DockQ}_{F_1}$ | $\Delta\mathrm{Prec}$ | $\mathrm{BB30}$ ($\downarrow$) | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Locked Test(519)** (`raw_1.0`, 3-seed) | $+0.00294 \pm 0.00172$ | $+0.00364 \pm 0.00038$ | $+0.0040 \pm 0.0053$ | $0.400 \to 0.236$ | $-41.0\%$ clashes, positive precision |
| **Locked Test(519)** (`gated_v3`, Seed 1) | **$+0.00907$** | $+0.00403$ | $-0.0081$ | $0.400 \to \mathbf{0.204}$ | $p=7.65\times 10^{-27}$; $K{=}10$ `QA→Ref`: `0.7142` |
| **Locked Test(519)** (`gated_v3`, 3-seed) | $+0.00800 \pm 0.00113$ | $+0.00394 \pm 0.00018$ | $-0.0062 \pm 0.0017$ | $0.400 \to 0.205$ | Monotonic shell improvement ($p<10^{-30}$) |
| **AF3-Dedup-430** (`gated_v3`, 3-seed) | $-0.00044 \pm 0.00004$ | $-0.00017 \pm 0.00006$ | $+0.0001 \pm 0.0005$ | $0.617 \to 0.390$ | CAPRI Medium $\Delta\mathrm{DockQ}_{F_1}$: $+0.00022$ (3/3 seeds) |

---

## Quick Start

```bash
pip install -e ".[dev]"
pytest -q
```

### Load a Trained `FR-F_B` Checkpoint

```python
import torch
from dhn_jit.models.synergy_equi_refiner import SynergyEquiRefiner

ckpt = torch.load("checkpoints/fr_f_b_s1_u0450.pt", map_location="cpu", weights_only=False)
model = SynergyEquiRefiner(**ckpt["model_cfg"])
model.load_state_dict(ckpt["ema_state"], strict=True)
model.eval()
print(f"Loaded {ckpt['arm_name']} ({sum(p.numel() for p in model.parameters()):,} params)")
```

> **Note on pretrained weights**: `u0450.pt` (7.7 MB) is excluded from git history and can be attached to GitHub Releases or placed at `checkpoints/fr_f_b_s1_u0450.pt`.

### Training & 5-Gate Audit

- **Train `FR-F_B`** (requires dataset caches):
  ```bash
  python scripts/train_synergy_champion.py --clean-b-fixes --num-recycles 2 --fnat-f1-blend 0.85
  ```
- **Run 5-Gate Audit & Blind Evaluation**:
  ```bash
  python scripts/audit_and_eval_swarm.py --help
  ```

---

## Module & Codename Reference

| Codename | Component / Role | Source File |
| :--- | :--- | :--- |
| **`FR-F_B`** | Flagship `SynergyEquiRefiner` (`clean_b_fixes=True`, 986.2K params) | `src/dhn_jit/models/synergy_equi_refiner.py` |
| **`FR-E9` / `FR-D2`** | Base allosteric refiner (`AllostericEquiRefiner`) / rigid baseline (`ForceEquiRefiner`) | `allosteric_equi_refiner.py`, `force_equiframe_refiner.py` |
| **`K1`** | Post-block zero-init AdaLN modulation + symmetric Top-32 interface pair-triangle | `src/dhn_jit/models/kaiming_equi_blocks.py` |
| **`B1`** | Outward surface-normal shape complementarity (`OpenDDEShapeCompModule`) | `src/dhn_jit/models/nextgen_equi_modules.py` |
| **`M2`** | Recycle-to-recycle $\mathrm{SE}(3)$ geodesic line-search (`MetaLineSearchController`) | `src/dhn_jit/models/nextgen_equi_modules.py` |
| **`M3`** | 36D first-order label-free Meta-SGD physical TTA (`MetaSGDFastModulatorBank`) | `src/dhn_jit/models/meta_optimizer_se3.py` |
| **`QA-B`** | Certified $\mathrm{SE}(3)$-invariant quality judge (`EquiQARanker`) for `gated_v3` | `src/dhn_jit/models/equiqa_ranker.py` |

---

## Repository Layout

```text
ABAGRefiner/
├── scripts/
│   ├── train_synergy_champion.py   # FR-F_B training entry point
│   ├── audit_and_eval_swarm.py     # 5-gate audit + blind evaluation driver
│   ├── eval_metrics_v2.py          # Unified backbone DockQ / DockQ_F1 / clash metrics
│   └── ...                         # Supporting validation & benchmark scripts
├── src/dhn_jit/
│   ├── config.py
│   ├── data/                       # PDB / complex I/O
│   ├── geometry/                   # SE(3) Lie algebra, frames, hierarchy
│   ├── models/                     # SynergyEquiRefiner, _SENMSolver, Meta-SGD TTA, QA-B
│   └── training/                   # Recovery & reproducibility utilities
├── tests/
│   └── test_fr_f_b_smoke.py        # Param count, SE(3)-equivariance, peptide bond & determinism tests
├── LICENSE
└── pyproject.toml
```
