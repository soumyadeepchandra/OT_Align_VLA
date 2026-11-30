"""File I/O and provenance helpers: JSON, hashing, git hash, run metadata.

Role in the pipeline: every training/eval script ends by writing
``results/<run_name>/metrics.json`` (``save_json``) and starts by writing
``config_resolved.yaml`` + ``provenance.json`` (``write_run_metadata``) so each
number is traceable to code (git hash), config, split hash and seed.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

PathLike = Union[str, "os.PathLike[str]"]


def repo_root() -> Path:
    """Return the repository root (directory containing ``pyproject.toml``)."""
    return Path(__file__).resolve().parents[2]


def get_git_hash(cwd: Optional[PathLike] = None) -> str:
    """Return the current git commit hash (with ``-dirty`` suffix if uncommitted changes).

    Args:
        cwd: directory inside the repo (default: repo root).
    Returns:
        hash string, or ``"unknown"`` when git is unavailable.
    """
    cwd = str(cwd or repo_root())
    try:
        h = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return h + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _json_default(o: Any) -> Any:
    """JSON fallback for numpy/torch scalars, arrays and Paths."""
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def save_json(obj: Any, path: PathLike, indent: int = 2) -> None:
    """Write ``obj`` as JSON atomically (tmp file + rename), creating parent dirs.

    Args:
        obj:  JSON-serialisable object (numpy/torch scalars and arrays are converted).
        path: destination file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent, sort_keys=True, default=_json_default)
    os.replace(tmp, path)


def load_json(path: PathLike) -> Any:
    """Read a JSON file."""
    with open(path) as f:
        return json.load(f)


def hash_obj(obj: Any) -> str:
    """Stable sha256 of a JSON-serialisable object (sorted keys).

    Used for split hashes: identical split contents -> identical hash.
    """
    blob = json.dumps(obj, sort_keys=True, default=_json_default).encode()
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path: PathLike, chunk_bytes: int = 1 << 20) -> str:
    """sha256 of a file's bytes, read in chunks (for checksums.sha256 / downloads)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk_bytes), b""):
            h.update(block)
    return h.hexdigest()


def write_run_metadata(
    out_dir: PathLike, cfg: Any, extra: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Write ``config_resolved.yaml`` and ``provenance.json`` into ``out_dir``.

    Args:
        out_dir: run directory (``results/<run_name>``).
        cfg:     OmegaConf DictConfig (resolved here) or plain dict.
        extra:   additional provenance (split hash, encoder versions, ...).
    Returns:
        provenance: dict that was written (git hash, time, host, seed, extra).
    """
    # --- 1. Resolve and dump the config
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        from omegaconf import DictConfig, OmegaConf

        if isinstance(cfg, DictConfig):
            OmegaConf.save(cfg, out / "config_resolved.yaml", resolve=True)
            cfg_dict = OmegaConf.to_container(cfg, resolve=True)
        else:
            cfg_dict = cfg
            OmegaConf.save(OmegaConf.create(cfg), out / "config_resolved.yaml")
    except ImportError:  # pragma: no cover
        cfg_dict = cfg

    # --- 2. Provenance record
    prov = {
        "git_hash": get_git_hash(),
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "host": os.uname().nodename if hasattr(os, "uname") else "unknown",
        "seed": cfg_dict.get("seed") if isinstance(cfg_dict, dict) else None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    prov.update(extra or {})
    save_json(prov, out / "provenance.json")
    return prov
