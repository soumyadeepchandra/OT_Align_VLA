# SOT-VLA

Semi-supervised alignment of vision, language and action foundation models via partial
structural optimal transport. Phase 1 = A40 proof of concept; the build plan is [`plan.md`](plan.md)
and progress is tracked in [`docs/PROGRESS.md`](docs/PROGRESS.md).

## Quick start (Step 0)
```bash
conda env create -f environment/env_train.yml && conda activate sotvla && pip install -e .
pytest -q                                   # CPU mock tests
bash scripts/run/step00_check_env.sh 0      # env + GPU + EGL check on the A40 machine
bash scripts/download/calvin.sh debug D     # -> data/raw/calvin/
bash scripts/download/libero.sh libero_10 libero_goal libero_90
```

Configs: [`configs/README.md`](configs/README.md). The full command reference is filled in at Step 12.
