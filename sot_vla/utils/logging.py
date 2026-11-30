"""Logging: python loggers + a scalar metric logger with pluggable backends.

Role in the pipeline: the trainer calls ``RunLogger.log(dict, step)`` for every
loss term and plan statistic (sink mass, entropy, ...). A ``metrics.jsonl`` trail
is always written (machine-readable, backend-independent); TensorBoard or W&B is
added on top according to ``cfg.logging.backend`` (D-00.3).
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional

_FMT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a stdout logger with the project format (idempotent)."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter(_FMT, datefmt="%H:%M:%S"))
        logger.addHandler(h)
        logger.propagate = False
    logger.setLevel(level)
    return logger


class RunLogger:
    """Scalar logger: always JSONL, optionally TensorBoard or W&B.

    Args:
        log_dir:  directory for ``metrics.jsonl`` (and TensorBoard events).
        backend:  ``"tensorboard" | "wandb" | "none"``.
        run_name: run identifier (W&B run name).
        config:   plain dict stored with the W&B run.
        wandb_project / wandb_entity: W&B destination.
    """

    def __init__(
        self,
        log_dir: str,
        backend: str = "tensorboard",
        run_name: str = "run",
        config: Optional[Dict[str, Any]] = None,
        wandb_project: str = "sot-vla",
        wandb_entity: Optional[str] = None,
    ) -> None:
        # --- 1. JSONL trail (append mode => resume-safe)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._jsonl = open(self.log_dir / "metrics.jsonl", "a")
        self.backend = backend
        self._tb = None
        self._wandb = None
        # --- 2. Optional backend; failures degrade to JSONL-only with a warning
        log = get_logger("sot_vla.logging")
        if backend == "tensorboard":
            try:
                from torch.utils.tensorboard import SummaryWriter

                self._tb = SummaryWriter(str(self.log_dir / "tb"))
            except Exception as e:  # noqa: BLE001
                log.warning("TensorBoard unavailable (%s); JSONL only", e)
        elif backend == "wandb":
            try:
                import wandb

                self._wandb = wandb.init(
                    project=wandb_project,
                    entity=wandb_entity,
                    name=run_name,
                    config=config,
                    dir=str(self.log_dir),
                    resume="allow",
                )
            except Exception as e:  # noqa: BLE001
                log.warning("W&B unavailable (%s); JSONL only", e)
        elif backend != "none":
            raise ValueError(f"unknown logging backend {backend!r}")

    def log(self, scalars: Dict[str, float], step: int) -> None:
        """Log a dict of scalars (python floats / 0-d tensors) at ``step``."""
        row = {k: float(v) for k, v in scalars.items()}
        self._jsonl.write(json.dumps({"step": int(step), **row}) + "\n")
        self._jsonl.flush()
        if self._tb is not None:
            for k, v in row.items():
                self._tb.add_scalar(k, v, step)
        if self._wandb is not None:
            self._wandb.log(row, step=step)

    def close(self) -> None:
        """Flush and close every backend."""
        self._jsonl.close()
        if self._tb is not None:
            self._tb.close()
        if self._wandb is not None:
            self._wandb.finish()
