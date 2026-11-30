# Step 00 — Scaffold, environments, config — Summary
**Date:** 2026-11-30 | **Gate:** mock PASS · real test PENDING (needs the A40 machine) | **Time spent:** ~3 h

## Goal
Repo skeleton (plan §3), three env files, Hydra configs with every §4 key, `utils/`,
`scripts/check_env.py`, pre-commit, progress tracking. Download scripts are included early because
the plan starts the CALVIN/LIBERO downloads on Day 1 (D-00.8).

## What was built
| File | Purpose | Key API (shapes) |
|---|---|---|
| `pyproject.toml`, `.pre-commit-config.yaml`, `.gitignore` | package `sot_vla`, ruff+black (line 100, py38 target), pytest markers (`gpu`, `slow`) | `pip install -e .` |
| `environment/env_{train,calvin,libero}.yml` | `sotvla` py3.10/torch 2.5.1+cu124; `sotvla-calvin` py3.8; `sotvla-libero` py3.8 | D-00.2 |
| `configs/config.yaml` + groups `data/ encoders/ ot/ model/ train/ eval/` | all §4 keys + `hardware`, `logging`, `paths.run_dir` | `compose_config([...])` |
| `configs/experiment/smoke.yaml` | launcher-spec format (sweeps × grid) | `expand_experiment(name) -> list[Job]` |
| `configs/README.md` | every config key: type, default, meaning, slide / K-fix | enforced by a test |
| `sot_vla/utils/shapes.py` | `check_shape(t, "B T D", dims=None, **expected) -> dict`, `check_dtype` | names, int literals, `_`, `...` |
| `sot_vla/utils/seed.py` | `seed_everything(seed, deterministic)`, `make_rng(seed)`, `worker_init_fn` | |
| `sot_vla/utils/io.py` | `save_json` (atomic), `load_json`, `hash_obj` (split hashes), `sha256_file`, `get_git_hash`, `write_run_metadata(out_dir, cfg, extra)` | writes `config_resolved.yaml` + `provenance.json` |
| `sot_vla/utils/logging.py` | `get_logger`, `RunLogger(log_dir, backend)` — JSONL always + TB/W&B | `.log(dict, step)` |
| `sot_vla/utils/registry.py` | `Registry.register/get/build/keys` | |
| `sot_vla/utils/config.py` | `compose_config(overrides)`, `expand_experiment(name)`, `Job` | |
| `sot_vla/<subpkg>/__init__.py` | empty packages with role docstrings (data, encoders, teacher, ot, models, losses, training, eval) | |
| `scripts/check_env.py` | versions, CUDA + fp32/bf16 matmul per GPU, CPU/RAM/disk, NVLink topo, EGL render (MuJoCo / pybullet), HF model availability; `--json-out`, `--hardware-md` | exit code 0 = OK |
| `scripts/run/step00_check_env.sh` | runs check_env in all 3 envs, writes `logs/step00/*`, `docs/HARDWARE.md` | |
| `scripts/download/{calvin.sh,libero.sh,bridge.py}` | resumable downloads + sha256 to `data/checksums.sha256`; bridge = Phase-2 placeholder | |

## How to run
```bash
pip install -e . && pytest -v tests/                       # mock tests (CPU)
bash scripts/run/step00_check_env.sh 0                     # real test on the A40 machine
python -c "from sot_vla.utils.config import compose_config as c; from omegaconf import OmegaConf as O; print(O.to_yaml(c(['train=stage3_fgw']), resolve=True))"
```

## Mock test results (paste)
`mock_test.log`: **51 passed in 15.06s** (python 3.10.20, torch 2.14.1 CPU, hydra 1.3.2, omegaconf 2.3.1).
- `test_config.py` (34): each option of every group composes and resolves with `throw_on_missing`
  (6 data × 4 ot × 2 model × 4 train × 3 eval × 7 encoders), encoder slot/modality match, stages enable
  losses cumulatively, `ot=sinkhorn` ⇒ τ=1, CLI overrides reach `run_name`, every experiment spec
  expands to unique run names and every job resolves, **every leaf key is documented in `configs/README.md`**.
- `test_shapes.py` (9), `test_utils.py` (8, incl. a mock run of `check_env.py` with JSON schema check).
- `ruff check` clean; `black` applied; all `sot_vla/utils` + `scripts/check_env.py` parse with py3.8 grammar.

## Real test results
**Pending** — this cloud container has no GPU, no conda, and cannot reach the CALVIN / HF hosts.
`check_env_container.log` shows the script on this container (correctly reports FAIL: no GPU,
no HF hub). The user must run `scripts/run/step00_check_env.sh` on the A40 machine;
see `EXPECTED_OUTPUT.md`.

## Observations & surprises
- Hydra 1.3.2's `antlr4` dependency fails to build on Python 3.13; Python 3.10 (as planned) is fine.
- The repo's existing `README.md` contained only `# ThermAI`; replaced by an SOT-VLA README stub.

## Open issues / TODO carried forward
1. **User OT code `ot/fgw/partial_ot/` is not in the repo** (searched the whole filesystem). Needed at Step 4.
2. **Slides** (`docs/proposal/SOT_VLA_slides.{tex,pdf}`) are not in the repo; needed for slide citations
   and the toy-example numbers in Step 4.
3. Data disk path and W&B entity to be confirmed by the user (`paths.data_root`, `logging.wandb_entity`).
4. `docs/HARDWARE.md` gets filled by `--hardware-md` on the A40 machine.
5. Env pins (torch 2.5.1/cu124 for train; 2.1.2/cu121 for sim envs) must be confirmed against the
   A40 driver version reported by `nvidia-smi`.

## Next step prerequisites satisfied? (checklist)
- [x] configs compose; experiment-spec format fixed
- [x] utils with tests
- [ ] all three envs report OK on the A40 machine (user)
- [ ] downloads started: `bash scripts/download/calvin.sh debug D`, `bash scripts/download/libero.sh libero_10 libero_goal libero_90` (user)
