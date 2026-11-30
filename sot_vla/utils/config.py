"""Config composition (Hydra compose API) and experiment-spec expansion.

Role in the pipeline:
  * ``compose_config(overrides)`` builds the same DictConfig that ``scripts/train.py``
    gets from ``@hydra.main``; used by tests, the launcher and notebooks.
  * ``expand_experiment(path)`` turns a launcher spec ``configs/experiment/<name>.yaml``
    into a list of ``Job``s (one training run each). Spec format (D-00.7)::

        name: <experiment>
        description: ...
        sweeps:
          - name: <sweep>
            overrides: {key: value, ...}      # fixed for every job of the sweep
            grid: {key: [v1, v2], ...}        # cartesian product -> jobs

    Every job gets a unique ``run_name=<experiment>__<sweep>__<grid values>`` override,
    so ``results/<run_name>/metrics.json`` is unique and the launcher can skip finished jobs.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def compose_config(overrides: Optional[Sequence[str]] = None, config_name: str = "config") -> Any:
    """Compose the Hydra config with command-line style overrides.

    Args:
        overrides:   e.g. ``["data=synthetic", "train=stage1_paired", "seed=1"]``.
        config_name: root config file name in ``configs/`` (without ``.yaml``).
    Returns:
        cfg: ``omegaconf.DictConfig`` (unresolved; call ``OmegaConf.resolve`` or
             ``to_container(resolve=True)`` to resolve interpolations).
    """
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    # --- 1. Hydra keeps global state; clear it so repeated calls are independent
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    # --- 2. Compose (return_hydra_config=False: plain run config)
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return compose(config_name=config_name, overrides=list(overrides or []))


def format_override_value(v: Any) -> str:
    """Render a python value in Hydra override syntax (lists, bools, None, numbers, str)."""
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(format_override_value(x) for x in v) + "]"
    return str(v)


def _slug(v: Any) -> str:
    """Filesystem-safe short token for a value (used inside run names)."""
    return re.sub(r"[^A-Za-z0-9.\-]+", "-", format_override_value(v)).strip("-")


@dataclass
class Job:
    """One training/eval run produced by expanding an experiment spec.

    Attributes:
        experiment: experiment name.
        sweep:      sweep name inside the experiment.
        run_name:   unique run identifier (also passed as the ``run_name`` override).
        overrides:  full Hydra override list for ``scripts/train.py``.
        entrypoint: script to run (default ``scripts/train.py``).
    """

    experiment: str
    sweep: str
    run_name: str
    overrides: List[str] = field(default_factory=list)
    entrypoint: str = "scripts/train.py"


def load_experiment(path_or_name: str) -> Dict[str, Any]:
    """Load an experiment spec by path or by name (``configs/experiment/<name>.yaml``)."""
    p = Path(path_or_name)
    if not p.suffix:
        p = CONFIG_DIR / "experiment" / f"{path_or_name}.yaml"
    with open(p) as f:
        spec = yaml.safe_load(f)
    for key in ("name", "sweeps"):
        if key not in spec:
            raise KeyError(f"experiment spec {p} is missing required key {key!r}")
    return spec


def expand_experiment(path_or_name: str) -> List[Job]:
    """Expand an experiment spec into the ordered list of jobs.

    Args:
        path_or_name: experiment name or yaml path.
    Returns:
        jobs: list[Job]; order = sweeps in file order, grid in row-major order.
    Raises:
        ValueError: if two jobs would share a run name.
    """
    spec = load_experiment(path_or_name)
    exp = spec["name"]
    jobs: List[Job] = []
    for sw in spec["sweeps"]:
        # --- 1. Fixed overrides of this sweep: dict -> ["k=v", ...]
        fixed = [f"{k}={format_override_value(v)}" for k, v in (sw.get("overrides") or {}).items()]
        grid: Dict[str, List[Any]] = sw.get("grid") or {}
        keys = list(grid)
        # --- 2. Cartesian product of grid values -> one job per combination
        for combo in itertools.product(*[grid[k] for k in keys]) if keys else [()]:
            varying = [f"{k}={format_override_value(v)}" for k, v in zip(keys, combo)]
            tag = "_".join(f"{k.split('.')[-1]}-{_slug(v)}" for k, v in zip(keys, combo))
            run_name = "__".join(x for x in (exp, sw["name"], tag) if x)
            jobs.append(
                Job(
                    experiment=exp,
                    sweep=sw["name"],
                    run_name=run_name,
                    overrides=fixed + varying + [f"run_name={run_name}"],
                    entrypoint=sw.get("entrypoint", "scripts/train.py"),
                )
            )
    # --- 3. Run names must be unique (they key results/<run_name>/metrics.json)
    names = [j.run_name for j in jobs]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"experiment {exp}: duplicate run names {dupes}")
    return jobs
