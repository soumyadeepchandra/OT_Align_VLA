"""Step 0 mock test: every config composes/resolves; experiment specs expand; keys documented."""

from __future__ import annotations

import re

import pytest
from omegaconf import OmegaConf

from sot_vla.utils.config import CONFIG_DIR, compose_config, expand_experiment

# Config groups and the override key that selects them.
GROUPS = {
    "data": "data",
    "ot": "ot",
    "model": "model",
    "train": "train",
    "eval": "eval",
}
ENCODER_SLOTS = {"vision": "vision_", "language": "lang_", "action": "action_"}


def _options(group: str, prefix: str = ""):
    """List option names (yaml stems) of a config group directory."""
    return sorted(p.stem for p in (CONFIG_DIR / group).glob(f"{prefix}*.yaml"))


def _resolve(cfg):
    """Resolve all interpolations and fail on any missing (???) value -> plain dict."""
    return OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)


def _all_override_sets():
    """One override list per (group, option) pair: each option composed against the defaults."""
    sets = [[]]
    for group, key in GROUPS.items():
        sets += [[f"{key}={opt}"] for opt in _options(group)]
    for slot, prefix in ENCODER_SLOTS.items():
        sets += [[f"encoders@enc.{slot}={opt}"] for opt in _options("encoders", prefix)]
    return sets


@pytest.mark.parametrize("overrides", _all_override_sets(), ids=lambda o: ",".join(o) or "default")
def test_every_option_composes_and_resolves(overrides):
    cfg = compose_config(overrides)
    d = _resolve(cfg)
    # --- sanity on cross-cutting invariants
    assert (
        d["run_name"]
        == f"{d['train']['name']}_{d['data']['name']}_p{d['data']['paired_frac']}_s{d['seed']}"
    )
    assert d["dims"]["d_v"] == d["enc"]["vision"]["out_dim"]
    assert d["dims"]["d_l"] == d["enc"]["language"]["out_dim"]
    assert d["dims"]["d_a"] == d["enc"]["action"]["out_dim"]
    assert d["chunk"]["state_dim"] == d["data"]["state_dim"]
    assert 0.0 < d["ot"]["tau"] <= 1.0
    assert d["ot"]["sink_dummy_cost"] > 0, "K1: dummy-dummy cost must be large positive, not -inf"
    assert d["ot"]["cost"] in ("one_minus_cos", "neg_affinity")  # K2
    assert d["ot"]["fgw"]["backend"] in ("user", "reference")  # K4
    assert d["ot"]["klot"]["batch_size"] <= d["ot"]["klot"]["max_batch_size"]
    assert d["hardware"]["precision"] in ("bf16", "fp32")


def test_encoder_slots_reject_wrong_modality():
    """A vision encoder must not be selectable as the language encoder by accident."""
    for slot in ENCODER_SLOTS:
        for opt in _options("encoders", ENCODER_SLOTS[slot]):
            d = _resolve(compose_config([f"encoders@enc.{slot}={opt}"]))
            assert d["enc"][slot]["modality"] == slot


def test_stages_enable_losses_cumulatively():
    flags = []
    for stage in ("stage1_paired", "stage2_pklot", "stage3_fgw", "stage4_cycle"):
        d = _resolve(compose_config([f"train={stage}"]))
        flags.append([d["train"]["losses"][k] for k in ("bc", "align", "pot", "fgw", "cycle")])
    assert flags == [
        [True, True, False, False, False],
        [True, True, True, False, False],
        [True, True, True, True, False],
        [True, True, True, True, True],
    ]


def test_balanced_ot_config_is_tau_one():
    assert _resolve(compose_config(["ot=sinkhorn"]))["ot"]["tau"] == 1.0
    assert _resolve(compose_config(["ot=partial"]))["ot"]["tau"] < 1.0


def test_cli_overrides_flow_into_run_name():
    d = _resolve(
        compose_config(["train=stage1_paired", "data=synthetic", "data.paired_frac=0.1", "seed=3"])
    )
    assert d["run_name"] == "stage1_synthetic_p0.1_s3"
    assert d["paths"]["run_dir"] == "./results/stage1_synthetic_p0.1_s3"


EXPERIMENTS = sorted(p.stem for p in (CONFIG_DIR / "experiment").glob("*.yaml"))


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_every_experiment_expands_and_each_job_resolves(name):
    jobs = expand_experiment(name)
    assert jobs, f"experiment {name} produced no jobs"
    assert len({j.run_name for j in jobs}) == len(jobs)
    for job in jobs:
        d = _resolve(compose_config(job.overrides))
        assert d["run_name"] == job.run_name


def _leaf_paths(d, prefix=""):
    """Dotted paths of every leaf (lists count as leaves)."""
    if isinstance(d, dict):
        for k, v in d.items():
            yield from _leaf_paths(v, f"{prefix}.{k}" if prefix else str(k))
    else:
        yield prefix


def _documented_keys():
    text = (CONFIG_DIR / "README.md").read_text()
    return set(re.findall(r"`([A-Za-z0-9_.*]+)`", text))


def _normalise(path: str) -> str:
    """enc.vision.x / enc.language.x / enc.action.x -> enc.*.x (documented once per slot type)."""
    return re.sub(r"^enc\.(vision|language|action)\.", "enc.*.", path)


def test_every_config_key_is_documented():
    documented = _documented_keys()
    missing = set()
    for overrides in _all_override_sets():
        d = _resolve(compose_config(overrides))
        for path in _leaf_paths(d):
            if _normalise(path) not in documented and path not in documented:
                missing.add(_normalise(path))
    assert not missing, f"keys missing from configs/README.md: {sorted(missing)}"
