# QARF on RASM and SFR-Net — Query-Anchored Shadow Repair on newer backbones

Plug-in of **QARF** (the branch from *Make It Belong: Query-Anchored Shadow Repair*,
Lurui Wang & Jingyang Chen, EN.601.762 midterm report) into
**RASM** — *Regional Attention for Shadow Removal*, Liu, Li & Guo, ACM MM 2024
([paper](https://arxiv.org/abs/2411.14201), [code](https://github.com/CalcuLuUus/RASM)).

RASM replaces the older ShadowFormer (AAAI 2023) / DRUNet (2021) backbones of the report:
it is the same kind of U-shaped encoder–decoder (1, 1/2, 1/4, bottleneck 1/8), already takes
the mask as a 4th input channel, and is lightweight (5.2M params). Its bottleneck already has
a *regional* (neighborhood) attention, so it is a sharper test of whether QARF's explicit
anchoring (part A) and global spatial attention (part B) add anything.

## Results at a glance

QARF (the query-anchored repair branch of the report) was re-implemented and plugged into two
backbones newer than the report's ShadowFormer (2023) / DRUNet (2021):
**RASM** (ACM MM 2024, 5.2M params) and **SFR-Net** (Multimedia Systems 2025, 51M params).
Each backbone was trained three ways from the same seed, data and schedule — plain, **+QARF**, and
**+local control** (same parameter budget, local mixers instead of query anchoring + global attention) —
and scored with the report's protocol: 6 MAE metrics (×1e‑3, lower is better) on 40 scenes × 5
corruption versions, with scene-level paired bootstrap (10,000 resamples, 95% CI).
A change is called *established* when the CI excludes 0.

![Paired comparisons on both backbones](assets/results_forest.png)

### Headline numbers (all 200 images; MAE ×1e‑3)

| | RASM | +QARF | +local | | SFR-Net | +QARF | +local |
|---|---|---|---|---|---|---|---|
| repair (inside E_q) | 68.3 | **66.9** | 69.5 | | 85.1 | **79.9** | 84.7 |
| whole | 11.4 | **10.4** | 11.0 | | 20.1 | **16.8** | 18.0 |
| clean | 8.5 | 7.8 | **7.8** | | 15.9 | **12.4** | 14.4 |
| outside | 10.1 | **9.1** | 9.7 | | 18.5 | **15.2** | 16.2 |
| sel_obj | 6.8 | **6.5** | 6.5 | | 21.5 | 17.9 | **17.6** |
| params | 5.16M | 6.03M | 5.99M | | 50.98M | 51.94M | 51.89M |
| inference, ms/img | 61.1 | 70.9 | 53.1 | | 71.5 | 72.4 | 79.5 |

### Paired changes (% MAE, 95% CI; **bold** = established)

| comparison | metric | RASM | SFR-Net |
|---|---|---|---|
| QARF vs backbone | repair | −2.1 [−5.1, 0.9] | −6.0 [−12.8, 1.4] |
| | whole | **−8.7 [−13.8, −4.2]** | **−16.5 [−22.3, −10.0]** |
| | outside | **−10.0 [−16.1, −4.5]** | **−17.5 [−24.4, −8.9]** |
| | sel_obj | **−4.4 [−7.3, −1.2]** | **−16.9 [−20.4, −13.0]** |
| local vs backbone | repair | +1.7 [−0.8, 4.3] | −0.4 [−7.0, 7.0] |
| | whole | −3.4 [−11.5, 5.1] | **−10.6 [−15.8, −4.3]** |
| QARF vs local | repair | **−3.8 [−6.9, −0.7]** | **−5.6 [−10.8, −0.4]** |
| | whole | −5.5 [−11.3, 1.2] | **−6.6 [−10.8, −2.6]** |
| | clean | +0.2 [−9.5, 14.1] | **−13.9 [−19.2, −8.8]** |

Full tables, including the per-corruption-version breakdown: [`results/`](results/).
Run notes and wall times: [`results/logs/README.md`](results/logs/README.md).

### What this shows

* **The repair gain over the local control is not explained by added capacity.** Against the local control
  (about the same added parameters, keeps part A's per-position geometry, but no global attention: positions
  never see the query token or registers), QARF lowers repair MAE on both backbones and the CI excludes 0 both
  times (RASM −3.8%, SFR-Net −5.6%). The local control on its own does nothing for repair (+1.7% / −0.4%, not
  established). So the comparison isolates part B (global attention shared with the query token), not anchoring.
* **QARF vs the plain backbone: repair improves but is not established** (−2.1% / −6.0%, CIs cross 0).
  By corruption version, the gain concentrates in *displaced* (RASM, −3.5%, established) and
  *intensity* (SFR-Net, −11.2%, established); *duplicated* shows no change.
* **Everything outside E_q gets reliably better** (whole, outside, sel_obj on both backbones),
  and the local control also captures part of that, so only part of it is attributable to anchoring.
* **Cost is small**: +0.88M params / +9.8 ms on RASM, +0.96M params / +0.9 ms on SFR-Net.

### Caveats

* One seed per configuration, 10 epochs, 256 px. The test split is 40 `model_selection` scenes × 5
  versions; it is drawn the same way as the report's but is **not the report's exact 40 scenes**
  (that list was not in the handoff).
* SFR-Net is used in a non-standard way: fine-tuned from the released ISTD+ weights, bf16 autocast
  (fp16 overflowed; the Fourier units run in fp32), raw full-image output with no inpainting
  compositing or colour post-processing. Its plain-backbone numbers are therefore much weaker
  than RASM's and should not be read as SFR-Net's published quality.
* RASM checkpoints are in [`checkpoints/`](checkpoints/); SFR-Net checkpoints (~200 MB each) are
  in the project Google Drive (see `results/logs/README.md`).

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
