"""Epoch-keyed sample RNG: resumable order and decoys, independent of workers/prefetch."""
from __future__ import annotations
import random
import torch
from torch.utils.data import Dataset

class EpochSeededDataset(Dataset):
    def __init__(self, dataset, seed: int):
        self.dataset, self.seed, self.epoch = dataset, int(seed), 0
    def __len__(self): return len(self.dataset)
    def set_epoch(self, epoch: int): self.epoch = int(epoch)
    def estimate_lengths(self, *a, **kw): return self.dataset.estimate_lengths(*a, **kw)
    def __getitem__(self, idx):
        key = (self.seed + self.epoch * 1000003 + int(idx) * 9176) % (2**63 - 1)
        py = random.getstate()
        try:
            import numpy as np
            ns = np.random.get_state(); np.random.seed(key % (2**32))
        except ImportError: ns = None
        try:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(key); random.seed(key)
                return self.dataset[idx]
        finally:
            random.setstate(py)
            if ns is not None: np.random.set_state(ns)

def prepare_loader_epoch(loader, epoch: int, seed: int):
    if hasattr(loader.dataset, 'set_epoch'): loader.dataset.set_epoch(epoch)
    if hasattr(loader.batch_sampler, 'epoch'): loader.batch_sampler.epoch = epoch
    if loader.generator is not None: loader.generator.manual_seed(seed + epoch * 1000003)
