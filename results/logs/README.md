# Run logs (RunPod RTX 3090, 2026-12-05)

Settings: `--mib --size 256 --epochs 10 --bs 8 --workers 12 --lr 2e-4 --seed 0`,
20,403 DESOBAv2 training tuples, corruptions synthesised per step with the handoff's `make_case`.
Test set: 40 held-out (model_selection) scenes x 5 families = 200 images (`qarf/mib_data.py --n_scenes 40`).

| run | model | wall time |
|---|---|---|
| rasm | RASM (5.16M) | 02:07 - 03:37 UTC (90 min) |

Checkpoint: `checkpoints/rasm_baseline_ep10.pth` (RASM baseline, end of epoch 10, 20.7 MB).
Load with `RASMQARF(...).load_backbone(torch.load(path)["state_dict"])` or `RASM(...).load_state_dict(...)`.

2026-12-05 04:26 UTC: pod stopped by the user's request while RASM+QARF was at epoch 5/10; that run and the
local control still need to be trained (`bash chain.sh` steps 2-5) — the baseline does not need re-training.

| rasm_qarf | RASM + QARF (6.03M) | 2026-12-05 14:22 - 16:11 UTC (109 min, A40, pod tlbblghatvcko4) |

Inference: RASM 61.1 ms/img, RASM+QARF 70.9 ms/img (A40, batch 1, fp32). Comparison: `results/compare_qarf_vs_rasm.txt`.
| rasm_local | RASM + local control (5.99M) | 2026-12-05 16:12 - 18:01 UTC (109 min, A40) |

Local control inference: 53.1 ms/img. Comparisons: `results/compare_local_vs_rasm.txt`, `results/compare_qarf_vs_local.txt`.

Checkpoints: `checkpoints/rasm_qarf_ep10.pth` (RASM+QARF, 24.2 MB), `checkpoints/rasm_local_ep10.pth` (RASM+local control, 24.1 MB).
All three load through `eval.py --ckpt` (architecture is read from the saved args).

## SFR-Net (second backbone), RunPod RTX 4090, 2026-12-07

Fine-tuned from the released `sfrnet_istd_plus.pth` with the report's loss, 10 epochs, bs 8, lr 1e-4, bf16 autocast
(fp16 gave NaN from step 0; Fourier units run in fp32), raw full-image generator output (no compositing, no colour post-processing).

| run | model | wall time |
|---|---|---|
| sfrnet | SFR-Net generator (50.98M) | 16:28 - 17:28 UTC (60 min) |
| sfrnet_qarf | SFR-Net + QARF (51.94M) | 17:28 - 18:37 UTC (69 min) |

Inference: 71.5 ms/img (SFR-Net), 72.4 ms/img (+QARF). Comparison: `results/compare_sfrnet_qarf_vs_sfrnet.txt`.
| sfrnet_local | SFR-Net + local control (51.89M) | 18:39 - 19:46 UTC (67 min) |

Local control inference: 79.5 ms/img. Comparisons: `results/compare_sfrnet_local_vs_sfrnet.txt`, `results/compare_sfrnet_qarf_vs_local.txt`.

## SFR-Net checkpoints (not in git, ~200 MB each)

Stored in the project Google Drive (jychen227@gmail.com), folder `My Drive/qarf-rasm checkpoints/`:

| file | bytes | sha256 (prefix) |
|---|---|---|
| sfrnet_baseline_ep10.pth | 204,551,452 | 815b9a11f852a319 |
| sfrnet_qarf_ep10.pth | 208,409,033 | c10124b083fbbf0b |
| sfrnet_local_ep10.pth | 208,226,417 | f2335974783dfe43 |

Each is `{state_dict, args, epoch}` from `train.py --arch sfrnet`; `eval.py --ckpt` reads the architecture from `args`.
Pod qarf-sfrnet was stopped on 2026-12-07 after the copies were verified.
