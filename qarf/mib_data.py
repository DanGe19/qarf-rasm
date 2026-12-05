"""Adapter to the Make-It-Belong data pipeline (Lurui's code handoff).

Reuses the handoff's own corruption code so that RASM is trained and tested on exactly the
same synthetic cases as the report's NAFNet: ``naf_matched.vendor.cache.make_case`` and the
frozen row manifests. Nothing in the handoff is modified.

Env / args
    MIB_HANDOFF   path to  MakeItBelong_Code_Handoff_20261016/project   (contains naf_matched/, frozen/)
    MIB_DATA      path to the extracted DESOBAv2 256px root (contains shadow_imgs/, object_masks/, ...)

Per sample this yields the five tensors train.py / qarf_loss expect:
    x   corrupted RGB            (3,H,W) in [0,1]
    yq  selective target         (3,H,W): only the queried object's shadow restored
    mq  query (object) mask      (1,H,W)
    eq  queried error support    (1,H,W): pixels where x != yq
    eu  unqueried error support  (1,H,W): other object's defect (zeros in the 'single' arm)
"""
import csv
import os
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

FAMILIES = ("clean", "missing", "intensity", "displaced", "duplicated")


def _handoff():
    root = os.environ.get("MIB_HANDOFF")
    if not root or not os.path.isdir(os.path.join(root, "naf_matched")):
        raise RuntimeError("Set MIB_HANDOFF to .../MakeItBelong_Code_Handoff_20261016/project")
    if root not in sys.path:
        sys.path.insert(0, root)
    from naf_matched.vendor.cache import make_case, evaluation_seed, SEEN  # noqa: E402
    from naf_matched.vendor.paired_source import stable_seed                # noqa: E402
    return make_case, evaluation_seed, SEEN, stable_seed


def load_rows(role=None, manifest=None):
    """Rows from the frozen manifest (SCHEDULED_UNION_ROWS.json by default)."""
    import json
    root = os.environ["MIB_HANDOFF"]
    path = manifest or os.path.join(root, "frozen", "SCHEDULED_UNION_ROWS.json")
    rows = json.load(open(path))
    if role:
        rows = [r for r in rows if r["role"] == role]
    rows.sort(key=lambda r: (str(r["group_id"]), str(r["id"])))
    return rows


def load_tuple(row, data_root, res=256):
    """target (shadow image), object mask, shadow mask (minus object), shadow-free base — all float32."""
    def img(key, mask=False):
        with Image.open(os.path.join(data_root, row[key])) as im:
            im = im.convert("L" if mask else "RGB").resize((res, res), Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR)
            a = np.asarray(im, np.float32) / 255
        return (a > .5).astype(np.float32) if mask else a
    target, obj, shadow, base = img("target"), img("object_mask", True), img("shadow_mask", True), img("shadow_free")
    shadow = shadow * (1 - obj)
    return target, obj, shadow, base


def build_case(row, data_root, family, replica=0, protocol="mib-final-v1", res=256):
    """One (x, yq, mq, eq, eu) case with the handoff's deterministic seed."""
    make_case, evaluation_seed, SEEN, _ = _handoff()
    target, obj, shadow, base = load_tuple(row, data_root, res)
    seed = evaluation_seed(row["id"], family, replica, protocol)
    inp_u8, tgt_u8, err, _ = make_case(target, obj, shadow, base, family, seed)
    x = torch.from_numpy(inp_u8.astype(np.float32) / 255).permute(2, 0, 1).contiguous()
    yq = torch.from_numpy(tgt_u8.astype(np.float32) / 255).permute(2, 0, 1).contiguous()
    mq = torch.from_numpy(obj)[None]
    eq = torch.from_numpy(err.astype(np.float32))[None]
    eu = torch.zeros_like(eq)
    return x, yq, mq, eq, eu


class MIBTrainDataset(Dataset):
    """Training cases: one tuple x one random family per item (families balanced, 'clean' included
    as in the report). Deterministic per (epoch, index) so runs are reproducible."""
    def __init__(self, data_root, rows=None, res=256, seed=0, clean_fraction=0.2):
        self.data_root, self.res, self.seed = data_root, res, seed
        self.rows = rows if rows is not None else load_rows(role="train")
        self.epoch = 0
        self.clean_fraction = clean_fraction
        _handoff()

    def set_epoch(self, e):
        self.epoch = int(e)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        _, _, SEEN, stable_seed = _handoff()
        rng = np.random.default_rng(stable_seed("qarf-rasm-train", self.seed, self.epoch, i))
        if rng.random() < self.clean_fraction:
            family = "clean"
        else:
            family = str(rng.choice(["missing", "intensity", "displaced", "duplicated"]))
        replica = int(rng.integers(0, 1_000_000))   # fresh corruption draw each epoch
        x, yq, mq, eq, eu = build_case(self.rows[i], self.data_root, family, replica, protocol="qarf-rasm-train", res=self.res)
        if rng.random() < 0.5:
            x, yq, mq, eq, eu = (t.flip(-1) for t in (x, yq, mq, eq, eu))
        return x, yq, mq, eq, eu


def export_eval_set(out_dir, data_root, rows, n_scenes=40, seed=17, res=256, replica=0):
    """Write a fixed test set in the layout eval.py reads: x/ yq/ mq/ eq/ eu/ + manifest.csv.
    One tuple per scene, n_scenes scenes, all 5 families, replica 0 with the handoff's
    'mib-final-v1' evaluation seeds (model-independent)."""
    _, _, SEEN, stable_seed = _handoff()
    by_scene = {}
    for r in rows:
        by_scene.setdefault(str(r["scene_id"]), []).append(r)
    scenes = sorted(by_scene, key=lambda s: stable_seed("qarf-rasm-eval", seed, s))[:n_scenes]
    for d in ("x", "yq", "mq", "eq", "eu"):
        os.makedirs(os.path.join(out_dir, d), exist_ok=True)
    recs = []
    for s in scenes:
        row = sorted(by_scene[s], key=lambda r: r["id"])[0]
        for fam in FAMILIES:
            x, yq, mq, eq, eu = build_case(row, data_root, fam, replica, res=res)
            name = f"{row['id']}__{fam}__r{replica}.png"
            for d, t in (("x", x), ("yq", yq), ("mq", mq), ("eq", eq), ("eu", eu)):
                a = (t.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                Image.fromarray(a[..., 0] if a.shape[-1] == 1 else a).save(os.path.join(out_dir, d, name))
            recs.append((name, s, fam))
    with open(os.path.join(out_dir, "manifest.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["name", "scene", "version"]); w.writerows(recs)
    return recs


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Export the fixed evaluation set from held-out (model_selection) scenes")
    ap.add_argument("--data", default=os.environ.get("MIB_DATA"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_scenes", type=int, default=40)
    ap.add_argument("--role", default="model_selection", help="rows to draw test scenes from (never 'train')")
    a = ap.parse_args()
    rows = load_rows(role=a.role)
    recs = export_eval_set(a.out, a.data, rows, n_scenes=a.n_scenes)
    print(f"wrote {len(recs)} images from {a.n_scenes} scenes to {a.out}")
