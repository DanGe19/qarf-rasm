"""Evaluation that mirrors Section 4 of the report (metrics + scene-level bootstrap CIs).

Test-set layout (same as train.py, plus a manifest):
    <root>/x/  <root>/yq/  <root>/mq/  <root>/eq/  <root>/eu/        one PNG per image
    <root>/manifest.csv   columns: name,scene,version
                          version in {clean, missing, intensity, displaced, duplicated}
                          (the report: 40 scenes x 5 versions = 200 images; clean has an empty eq)

Metrics (mean absolute pixel error on 256x256 outputs, reported x1e-3; lower is better)
    repair      error inside E_q, broken images only
    whole       error over the whole image, against y_q
    clean       |p - x| on clean images (should stay untouched)
    outside     |p - x| outside all broken shadows (1 - E_q - E_u), all images
    sel_obj     |p - x| inside m_q
    oth_obj     |p - x| inside E_u (images that have one)

Statistics: for two models A (test) and B (reference), each metric is compared scene by scene:
percent change of A's mean relative to B's mean, with a 95% interval from resampling the
scenes 10,000 times. If the interval includes zero the difference is "not established".

Usage
    python eval.py --root data/test200 --ckpt runs/rasm/last.pth      --out results/rasm.json
    python eval.py --root data/test200 --ckpt runs/rasm_qarf/last.pth --out results/rasm_qarf.json
    python eval.py --compare results/rasm_qarf.json results/rasm.json          # A vs B
    python eval.py --compare results/rasm_qarf.json results/rasm.json --by_version
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

METRICS = ["repair", "whole", "clean", "outside", "sel_obj", "oth_obj"]


# ----------------------------------------------------------------------------- data
def load_manifest(root):
    rows = []
    with open(os.path.join(root, "manifest.csv"), newline="") as f:
        for r in csv.DictReader(f):
            rows.append({"name": r["name"], "scene": r["scene"], "version": r["version"]})
    return rows


def load_sample(root, name, size=256):
    def img(sub, gray=False, required=True):
        p = os.path.join(root, sub, name)
        if not os.path.exists(p):
            if required:
                raise FileNotFoundError(p)
            return None
        im = Image.open(p).convert("L" if gray else "RGB")
        im = im.resize((size, size), Image.NEAREST if gray else Image.BILINEAR)
        a = torch.from_numpy(np.asarray(im)).float() / 255.0
        return a[None] if gray else a.permute(2, 0, 1)
    x, yq, mq, eq = img("x"), img("yq"), img("mq", True), img("eq", True)
    eu = img("eu", True, required=False)
    if eu is None:
        eu = torch.zeros_like(mq)
    return x, yq, (mq > 0.5).float(), (eq > 0.5).float(), (eu > 0.5).float()


# ----------------------------------------------------------------------------- metrics
def region_mae(a, b, region):
    """Mean |a-b| over region (1,H,W); NaN when the region is empty."""
    w = region.sum()
    if w < 1:
        return float("nan")
    return (((a - b).abs() * region).sum() / (w * a.shape[0])).item()


def per_image_metrics(p, x, yq, mq, eq, eu, version):
    ones = torch.ones_like(mq)
    m = {
        "whole": region_mae(p, yq, ones),
        "outside": region_mae(p, x, (1 - eq - eu).clamp(0, 1)),
        "sel_obj": region_mae(p, x, mq),
        "oth_obj": region_mae(p, x, eu),           # NaN unless the image has other broken objects
        "repair": float("nan"),
        "clean": float("nan"),
    }
    if version == "clean":
        m["clean"] = region_mae(p, x, ones)
    else:
        m["repair"] = region_mae(p, yq, eq)
    return m


# ----------------------------------------------------------------------------- model
def build_model_from_ckpt(ckpt_path, device):
    from qarf import RASM, RASMQARF, SFRNetBackbone, SFRNetQARF
    ck = torch.load(ckpt_path, map_location="cpu")
    args = ck.get("args", {})
    has_qarf = any(k.startswith("qarf.") for k in ck["state_dict"])
    qkw = dict(use_anchoring=not args.get("no_anchoring", False),
               use_spatial_attention=not args.get("no_spatial_attention", False), qarf_mode=args.get("mode", "qarf"))
    if args.get("arch", "rasm") == "sfrnet":
        model = SFRNetQARF(**qkw) if has_qarf else SFRNetBackbone()
    else:
        kw = dict(img_size=args.get("size", 256), embed_dim=32, win_size=10, token_projection="linear", token_mlp="leff")
        model = RASMQARF(**kw, **qkw) if has_qarf else RASM(**kw)
    sd = {k.replace("module.", "", 1): v for k, v in ck["state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval(), type(model).__name__


@torch.no_grad()
def run(args):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, name = build_model_from_ckpt(args.ckpt, dev)
    rows = load_manifest(args.root)
    out = {"model": name, "ckpt": args.ckpt, "n_params": sum(p.numel() for p in model.parameters()),
           "images": []}
    times = []
    for r in rows:
        x, yq, mq, eq, eu = (t[None].to(dev) for t in load_sample(args.root, r["name"], args.size))
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        p = model(x, mq).clamp(0, 1)
        if dev == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        m = per_image_metrics(p[0].cpu(), x[0].cpu(), yq[0].cpu(), mq[0].cpu(), eq[0].cpu(), eu[0].cpu(), r["version"])
        out["images"].append({**r, **m})
        if args.save_dir:
            os.makedirs(args.save_dir, exist_ok=True)
            Image.fromarray((p[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)).save(
                os.path.join(args.save_dir, r["name"]))
    out["ms_per_image"] = 1000 * float(np.mean(times[5:] if len(times) > 10 else times))
    out["means_x1e3"] = {k: 1000 * float(np.nanmean([im[k] for im in out["images"]])) for k in METRICS}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"{name}  {out['n_params']/1e6:.2f}M  {out['ms_per_image']:.1f} ms/img")
    print("  ".join(f"{k} {v:.3f}" for k, v in out["means_x1e3"].items()))


# ----------------------------------------------------------------------------- comparison
def scene_table(result, metric, versions=None):
    """dict scene -> list of per-image values (NaN dropped) for one metric."""
    t = {}
    for im in result["images"]:
        if versions and im["version"] not in versions:
            continue
        v = im[metric]
        if v == v:  # not NaN
            t.setdefault(im["scene"], []).append(v)
    return t


def bootstrap_pct_change(a_tab, b_tab, n_boot=10000, seed=0):
    """Percent change of A's mean relative to B's mean, with a 95% CI from resampling scenes.
    Scenes are the resampling unit; each scene contributes all of its images (paired across A and B)."""
    scenes = sorted(set(a_tab) & set(b_tab))
    if not scenes:
        return None
    a = np.array([np.sum(a_tab[s]) for s in scenes]); na = np.array([len(a_tab[s]) for s in scenes])
    b = np.array([np.sum(b_tab[s]) for s in scenes]); nb = np.array([len(b_tab[s]) for s in scenes])
    def pct(idx):
        return 100.0 * (a[idx].sum() / na[idx].sum() - b[idx].sum() / nb[idx].sum()) / (b[idx].sum() / nb[idx].sum())
    rng = np.random.default_rng(seed)
    point = pct(np.arange(len(scenes)))
    boots = np.array([pct(rng.integers(0, len(scenes), len(scenes))) for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"pct": point, "lo": lo, "hi": hi, "n_scenes": len(scenes),
            "established": bool(lo > 0 or hi < 0)}


def compare(args):
    A = json.load(open(args.compare[0])); B = json.load(open(args.compare[1]))
    groups = [("all", None)]
    if args.by_version:
        groups += [(v, [v]) for v in ["missing", "intensity", "displaced", "duplicated"]]
    print(f"A = {A['model']} ({args.compare[0]})\nB = {B['model']} ({args.compare[1]})")
    print("percent change of A relative to B; negative = A lower; 95% CI from {} scene resamples\n".format(args.n_boot))
    print(f"{'group':<11}{'metric':<9}{'A x1e3':>9}{'B x1e3':>9}{'change%':>9}{'CI low':>9}{'CI high':>9}  established")
    for gname, vers in groups:
        for m in METRICS:
            ta, tb = scene_table(A, m, vers), scene_table(B, m, vers)
            r = bootstrap_pct_change(ta, tb, args.n_boot)
            if r is None:
                continue
            ma = 1000 * np.mean([v for vs in ta.values() for v in vs])
            mb = 1000 * np.mean([v for vs in tb.values() for v in vs])
            print(f"{gname:<11}{m:<9}{ma:>9.3f}{mb:>9.3f}{r['pct']:>9.1f}{r['lo']:>9.1f}{r['hi']:>9.1f}  "
                  f"{'yes' if r['established'] else 'no'}  (n={r['n_scenes']})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root"); ap.add_argument("--ckpt"); ap.add_argument("--out")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--save_dir", default="", help="also write the repaired images here")
    ap.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"))
    ap.add_argument("--by_version", action="store_true")
    ap.add_argument("--n_boot", type=int, default=10000)
    args = ap.parse_args()
    if args.compare:
        compare(args)
    else:
        assert args.root and args.ckpt and args.out, "--root, --ckpt and --out are required"
        run(args)


if __name__ == "__main__":
    main()
