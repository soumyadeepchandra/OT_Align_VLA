"""Seed control for every source of randomness (python, numpy, torch, dataloader workers).

Role in the pipeline: ``seed_everything(cfg.seed)`` is the first call of every
script; splits use ``make_rng`` with their own fixed seed so that they never
depend on global state. torch is imported lazily so this module stays usable in
environments/tests without torch.
"""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed python, numpy and (if installed) torch on CPU and all GPUs.

    Args:
        seed:          non-negative int.
        deterministic: if True also request deterministic cuDNN/torch algorithms
                       (slower; use for debugging, not for throughput runs).
    Returns:
        None.
    """
    # --- 1. Python + hash seed + numpy global RNG
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))

    # --- 2. torch (optional dependency)
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is installed in all real envs
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def make_rng(seed: int) -> np.random.Generator:
    """Return an isolated numpy Generator (does not touch global RNG state).

    Args:
        seed: non-negative int.
    Returns:
        rng: ``np.random.Generator`` (PCG64).
    """
    return np.random.default_rng(seed)


def worker_init_fn(worker_id: int) -> None:
    """DataLoader ``worker_init_fn``: derive distinct numpy/python seeds per worker.

    Args:
        worker_id: index passed by torch DataLoader.
    """
    import torch

    base = torch.initial_seed() % (2**32)
    np.random.seed((base + worker_id) % (2**32))
    random.seed(base + worker_id)
