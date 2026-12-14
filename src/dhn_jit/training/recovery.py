"""Atomic full-state checkpoints and conservative, fail-closed training gates."""
from __future__ import annotations
import hashlib
import json
import math
import os
import random
import tempfile
from pathlib import Path
from typing import Any
import torch


def atomic_json(path: Path, payload: Any) -> None:
    """Atomically write JSON with fsync and NaN/Inf rejection to prevent torn artifacts."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def atomic_torch_save(path: Path, payload: Any) -> None:
    """Atomically serialize a PyTorch checkpoint with file and parent-directory fsync."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            torch.save(payload, f); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
        # Sync directory metadata too: checkpoint replacement must survive a crash.
        d = os.open(path.parent, os.O_RDONLY)
        try: os.fsync(d)
        finally: os.close(d)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def rng_state() -> dict:
    """Capture Python, NumPy, CPU PyTorch, and CUDA RNG states for resumable checkpoints."""
    s = {'python': random.getstate(), 'torch': torch.get_rng_state()}
    try:
        import numpy as np
        s['numpy'] = np.random.get_state()
    except ImportError: pass
    if torch.cuda.is_available(): s['cuda'] = torch.cuda.get_rng_state_all()
    return s


def restore_rng(s: dict) -> None:
    """Restore previously captured Python, NumPy, CPU PyTorch, and CUDA RNG states."""
    random.setstate(s['python']); torch.set_rng_state(s['torch'].cpu())
    if 'numpy' in s:
        import numpy as np
        np.random.set_state(s['numpy'])
    if 'cuda' in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in s['cuda']])


def sha256(path: Path) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def check_gate(path: Path, context: dict) -> dict:
    """No missing/stale/manual flag can accidentally authorize production."""
    if not path or not Path(path).is_file():
        raise RuntimeError('Production blocked: convergence gate file is missing.')
    gate = json.loads(Path(path).read_text())
    if gate.get('status') != 'PASS' or gate.get('production_allowed') is not True:
        raise RuntimeError('Production blocked: convergence/geometry gate has not passed.')
    checks = gate.get('checks', {})
    required = ('convergence', 'beats_identity', 'geometry', 'finite_gradients', 'resume_roundtrip')
    if any(checks.get(k) is not True for k in required):
        raise RuntimeError('Production blocked: incomplete scientific or recovery checks.')
    if gate.get('context') != context:
        raise RuntimeError('Production blocked: gate belongs to different code/config/data.')
    evidence = gate.get('evidence', [])
    if not evidence: raise RuntimeError('Production blocked: no machine-verifiable gate evidence.')
    for e in evidence:
        if not Path(e['path']).is_file() or sha256(Path(e['path'])) != e['sha256']:
            raise RuntimeError('Production blocked: gate evidence missing or changed.')
    return gate


def finite_metrics(metrics: dict) -> dict:
    """Replace non-finite float entries (NaN/Inf) with None for safe JSON serialization."""
    return {k: (v if not isinstance(v, float) or math.isfinite(v) else None)
            for k, v in metrics.items()}
