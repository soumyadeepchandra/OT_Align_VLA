# Hardware

**Not yet measured.** Run on the A40 machine:

```bash
python scripts/check_env.py --env train --hardware-md docs/HARDWARE.md
```

This overwrites the file with GPU count/memory, NVLink topology, CPU cores, RAM and free disk.
Batch sizes, `hardware.num_workers` and `eval.num_workers` are chosen from it (plan 0.3b).
Measured OT runtime/memory (Step 4) and per-job run times are appended later.
