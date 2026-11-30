"""Step 0 mock test: seed determinism, io/provenance, registry, run logger, check_env script."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from sot_vla.utils.io import get_git_hash, hash_obj, load_json, save_json, write_run_metadata
from sot_vla.utils.logging import RunLogger
from sot_vla.utils.registry import Registry
from sot_vla.utils.seed import make_rng, seed_everything

ROOT = Path(__file__).resolve().parents[1]


def test_seed_everything_is_deterministic():
    seed_everything(123)
    a = (np.random.rand(3), torch.rand(3))
    seed_everything(123)
    b = (np.random.rand(3), torch.rand(3))
    assert np.allclose(a[0], b[0]) and torch.equal(a[1], b[1])


def test_make_rng_is_isolated_from_global_state():
    x = make_rng(7).integers(0, 1000, 5)
    np.random.seed(0)
    np.random.rand(10)
    assert np.array_equal(x, make_rng(7).integers(0, 1000, 5))


def test_json_roundtrip_with_numpy_and_torch(tmp_path):
    obj = {"a": np.float32(1.5), "b": np.arange(3), "c": torch.tensor([1.0, 2.0])}
    save_json(obj, tmp_path / "x" / "m.json")
    assert load_json(tmp_path / "x" / "m.json") == {"a": 1.5, "b": [0, 1, 2], "c": [1.0, 2.0]}


def test_hash_obj_is_stable_and_order_independent():
    assert hash_obj({"a": 1, "b": [1, 2]}) == hash_obj({"b": [1, 2], "a": 1})
    assert hash_obj({"a": 1}) != hash_obj({"a": 2})


def test_write_run_metadata(tmp_path):
    cfg = OmegaConf.create({"seed": 3, "x": "${seed}"})
    prov = write_run_metadata(tmp_path, cfg, extra={"split_hash": "abc"})
    assert (tmp_path / "config_resolved.yaml").exists()
    assert OmegaConf.load(tmp_path / "config_resolved.yaml").x == 3
    assert prov["seed"] == 3 and prov["split_hash"] == "abc"
    assert load_json(tmp_path / "provenance.json")["git_hash"] == get_git_hash()


def test_registry():
    reg = Registry("thing")

    @reg.register("a")
    class A:
        def __init__(self, k=1):
            self.k = k

    assert reg.build("a", k=5).k == 5 and "a" in reg and reg.keys() == ["a"]
    with pytest.raises(KeyError, match="available"):
        reg.get("b")
    with pytest.raises(KeyError, match="already"):
        reg.register("a")(A)


def test_run_logger_jsonl(tmp_path):
    lg = RunLogger(str(tmp_path), backend="none")
    lg.log({"loss": torch.tensor(0.5), "sink_mass": 0.2}, step=1)
    lg.close()
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert rows == [{"step": 1, "loss": 0.5, "sink_mass": 0.2}]


def test_check_env_script_runs_and_writes_json(tmp_path):
    """Mock of the Step 0 real test: no GPU/EGL/HF needed, JSON schema checked."""
    out = tmp_path / "env.json"
    r = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/check_env.py"),
            "--env",
            "train",
            "--skip-egl",
            "--skip-hf",
            "--no-gpu-ok",
            "--json-out",
            str(out),
            "--hardware-md",
            str(tmp_path / "HW.md"),
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    rep = json.loads(out.read_text())
    assert set(rep) == {"status", "checks", "info"}
    assert {"name", "ok", "required", "detail"} <= set(rep["checks"][0])
    assert "cpu_cores" in rep["info"] and (tmp_path / "HW.md").exists()
    # exit code mirrors status (packages missing in this CI env may legitimately FAIL)
    assert (r.returncode == 0) == (rep["status"] == "OK")
