# Run logs (RunPod RTX 3090, 2026-12-05)

Settings: `--mib --size 256 --epochs 10 --bs 8 --workers 12 --lr 2e-4 --seed 0`,
20,403 DESOBAv2 training tuples, corruptions synthesised per step with the handoff's `make_case`.
Test set: 40 held-out (model_selection) scenes x 5 families = 200 images (`qarf/mib_data.py --n_scenes 40`).

| run | model | wall time |
|---|---|---|
| rasm | RASM (5.16M) | 02:07 - 03:37 UTC (90 min) |
