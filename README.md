# QARF on RASM — Query-Anchored Shadow Repair on a 2024 backbone

Plug-in of **QARF** (the branch from *Make It Belong: Query-Anchored Shadow Repair*,
Lurui Wang & Jingyang Chen, EN.601.762 midterm report) into
**RASM** — *Regional Attention for Shadow Removal*, Liu, Li & Guo, ACM MM 2024
([paper](https://arxiv.org/abs/2411.14201), [code](https://github.com/CalcuLuUus/RASM)).

RASM replaces the older ShadowFormer (AAAI 2023) / DRUNet (2021) backbones of the report:
it is the same kind of U-shaped encoder–decoder (1, 1/2, 1/4, bottleneck 1/8), already takes
the mask as a 4th input channel, and is lightweight (5.2M params). Its bottleneck already has
a *regional* (neighborhood) attention, so it is a sharper test of whether QARF's explicit
anchoring (part A) and global spatial attention (part B) add anything.

## What is implemented

| file | content |
|---|---|
| `qarf/qarf.py` | the QARF branch: tokens on the 1/8 grid, **A** query anchoring (per-position geometry + query token from masked average and shape descriptor), **B** 3 attention blocks with query token + 4 registers, two zero-initialised correction heads (1/8, 1/4), aux head |
| `qarf/sfrnet_qarf.py` | `SFRNetQARF`: second backbone — the SFR-Net / LaMa FFC-ResNet generator (Han & Lee, Multimedia Systems 2025; code Nov 2026, [repo](https://github.com/DongHyun99/SFRNet)), 51M params, taps at encoder 1/4 + bottleneck 1/8, corrections at bottleneck + decoder 1/4. Used with the query mask as 4th channel and the raw full-image output (no inpainting compositing, no colour post-processing) |
| `qarf/rasm_qarf.py` | `RASMQARF`: RASM with read-only taps at bottleneck 1/8 + encoder 1/4 and corrections at bottleneck 1/8 + decoder 1/4 (the ShadowFormer/DRUNet sites of the report) |
| `qarf/losses.py` | eq. (1) of the report + aux BCE |
| `qarf/na_fallback.py` | pure-PyTorch neighborhood attention so the model runs (fwd + bwd) on CPU / without `natten`; use real `natten` on GPU |
| `third_party/RASM/` | the official RASM repo as a **git submodule** (MIT), untouched |
| `third_party/SFRNet/` | the official SFR-Net repo as a **git submodule** (MIT), untouched |
| `qarf/backbone.py` | imports `RASM` from the submodule; on CPU / without `natten` it swaps in `na_fallback` |
| `eval.py` | the report's evaluation: 6 metrics (repair, whole, clean, outside, sel_obj, oth_obj) and scene-level bootstrap CIs (`--compare A.json B.json [--by_version]`) |
| `train.py` | minimal trainer; `--arch rasm|sfrnet`; `--no_qarf`, `--no_anchoring`, `--no_spatial_attention`, `--mode local` give the report's pairs and controls |
| `tests/test_qarf.py` | wiring checks (see below); these are unit tests, not the report's experiments |

Controls from the report are switches:
`use_anchoring=False` (without A), `use_spatial_attention=False` (without B), `qarf_mode="local"` (local mixers instead of global attention + registers).

Parameter count (embed_dim 32): RASM 5.16M, QARF +0.88M (+17%).

## Install

```bash
git clone --recurse-submodules https://github.com/DanGe19/qarf-rasm.git   # or: git submodule update --init
pip install torch timm einops pillow numpy pytest
pip install natten            # GPU only; on CPU qarf.backbone falls back to qarf/na_fallback.py
```

## Verified (CPU, `python -m pytest tests -q`)

* zero-init: `RASMQARF` output == plain `RASM` output with the same backbone weights (atol 1e-6)
* taps are read-only: a loss on the aux head alone gives **zero** gradient to every backbone parameter
* the full objective trains both the backbone and the zero-initialised heads
* without-A / without-B / local / no-aux variants and an empty query mask all run

## Use

```python
from qarf import RASMQARF, qarf_loss
model = RASMQARF(img_size=256, embed_dim=32, win_size=10, token_projection="linear", token_mlp="leff")
model.load_backbone(torch.load("RASM_ISTD+.pth"))          # optional: released RASM weights
pred, aux = model(x, mq, return_aux=True)                  # x (B,3,H,W) in [0,1], mq (B,1,H,W) query mask
loss, parts = qarf_loss(pred, x, yq, mq, eq, eu, aux_logits=aux)
```

## Reproducing the report's table on RASM

```bash
# 1. train the pair (same seed/data/schedule; only QARF differs) and the controls
python train.py --root data/desobav2 --out runs/rasm      --no_qarf
python train.py --root data/desobav2 --out runs/rasm_qarf
python train.py --root data/desobav2 --out runs/rasm_local --mode local
# 2. score each on the 200-image test set (needs manifest.csv: name,scene,version)
python eval.py --root data/test200 --ckpt runs/rasm/last.pth      --out results/rasm.json
python eval.py --root data/test200 --ckpt runs/rasm_qarf/last.pth --out results/rasm_qarf.json
# 3. paired comparison with 95% CIs from 10,000 scene resamples
python eval.py --compare results/rasm_qarf.json results/rasm.json --by_version
```

## Notes for the final report

* Keep each comparison **within a pair** (same seed, same data, same schedule; only QARF differs), as in the report.
* `--mode local` is the capacity-matched-ish control the report asked for; report both params and time per image.
* On CPU the fallback kernel zero-pads windows while `natten` clamps them, so numbers differ slightly from GPU runs; train and evaluate on GPU with `natten`.
