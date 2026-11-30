"""Shared pytest fixtures/helpers. All tests are CPU-only and use synthetic data."""

from __future__ import annotations

import pytest


def pytest_collection_modifyitems(config, items):
    """Auto-skip tests marked ``gpu`` when no CUDA device is visible."""
    try:
        import torch

        has_gpu = torch.cuda.is_available()
    except ImportError:
        has_gpu = False
    if has_gpu:
        return
    skip = pytest.mark.skip(reason="no CUDA device visible")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
