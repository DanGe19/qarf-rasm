"""Minimal training loop for RASM (+ QARF) with the report's objective.

Expected data layout (one PNG per sample in each folder, same file names):
    <root>/x/    input image (object inserted, shadow broken)
    <root>/yq/   target: only the selected object's shadow restored
    <root>/mq/   query mask of the selected object      (0/255)
    <root>/eq/   broken region of the selected object   (0/255)   -- loss only
    <root>/eu/   broken regions of other objects        (0/255)   -- loss only, may be all-zero

Examples
    # NAFNet-style pair for the report: same seed, same data, only QARF differs
    python train.py --root data/desobav2 --out runs/rasm            --no_qarf
    python train.py --root data/desobav2 --out runs/rasm_qarf
    # controls
    python train.py --root data/desobav2 --out runs/rasm_noA        --no_anchoring
    python train.py --root data/desobav2 --out runs/rasm_noB        --no_spatial_attention
    python train.py --root data/desobav2 --out runs/rasm_local      --mode local
    # start from the released RASM weights (ISTD+/SRD) instead of scratch
    python train.py --root ... --out ... --init_backbone RASM_ISTD+.pth
"""
import argparse
import os
import random
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qarf import RASM, RASMQARF, SFRNetBackbone, SFRNetQARF, qarf_loss  # noqa: E402


class PairedShadowDataset(Dataset):
    def __init__(self, root, size=256, train=True):
        self.root, self.size, self.train = root, size, train
        self.names = sorted(os.listdir(os.path.join(root, "x")))

    def __len__(self):
        return len(self.names)

    def _img(self, sub, name, gray=False):
        im = Image.open(os.path.join(self.root, sub, name)).convert("L" if gray else "RGB")
        im = im.resize((self.size, self.size), Image.BILINEAR if not gray else Image.NEAREST)
        a = torch.from_numpy(np.asarray(im)).float() / 255.0
        return a[None] if gray else a.permute(2, 0, 1)

    def __getitem__(self, i):
        n = self.names[i]
        x, yq = self._img("x", n), self._img("yq", n)
        mq, eq = self._img("mq", n, True), self._img("eq", n, True)
        eu_path = os.path.join(self.root, "eu", n)
        eu = self._img("eu", n, True) if os.path.exists(eu_path) else torch.zeros_like(mq)
        if self.train and random.random() < 0.5:  # horizontal flip
            x, yq, mq, eq, eu = (t.flip(-1) for t in (x, yq, mq, eq, eu))
        return x, yq, (mq > 0.5).float(), (eq > 0.5).float(), (eu > 0.5).float()


def build_model(args):
    qkw = dict(use_anchoring=not args.no_anchoring, use_spatial_attention=not args.no_spatial_attention,
               qarf_mode=args.mode)
    if args.arch == "sfrnet":
        return SFRNetBackbone() if args.no_qarf else SFRNetQARF(**qkw)
    kw = dict(img_size=args.size, embed_dim=32, win_size=10, token_projection="linear", token_mlp="leff")
    return RASM(**kw) if args.no_qarf else RASMQARF(**kw, **qkw)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="", help="folder dataset (x/ yq/ mq/ eq/ eu/); or use --mib")
    p.add_argument("--mib", action="store_true", help="use the Make-It-Belong handoff pipeline (env MIB_HANDOFF, MIB_DATA)")
    p.add_argument("--max_rows", type=int, default=0, help="debug: limit number of training tuples")
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--arch", choices=["rasm", "sfrnet"], default="rasm")
    p.add_argument("--init_backbone", default="", help="backbone checkpoint to start from (RASM .pth, or SFR-Net sfrnet_istd_plus.pth / LaMa .ckpt)")
    p.add_argument("--no_qarf", action="store_true")
    p.add_argument("--no_anchoring", action="store_true")
    p.add_argument("--no_spatial_attention", action="store_true")
    p.add_argument("--mode", choices=["qarf", "local"], default="qarf")
    p.add_argument("--aux_weight", type=float, default=1.0)
    p.add_argument("--amp", choices=["auto", "fp16", "bf16", "none"], default="auto",
                   help="mixed precision; auto = fp16 for RASM (as in the finished runs), bf16 for SFR-Net "
                        "(its activations overflow fp16: NaN from step 0)")
    args = p.parse_args()

    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    model = build_model(args).to(dev)
    if args.init_backbone:
        if args.arch == "sfrnet":
            print("init from", args.init_backbone, model.load_pretrained(args.init_backbone))
        else:
            sd = torch.load(args.init_backbone, map_location="cpu")
            sd = sd.get("state_dict", sd)
            sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
            (model.load_backbone if hasattr(model, "load_backbone") else model.load_state_dict)(sd)
    n = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"model: {type(model).__name__}  params {n:.2f}M  device {dev}")

    if args.mib:
        from qarf.mib_data import MIBTrainDataset, load_rows
        rows = load_rows(role="train")
        if args.max_rows:
            rows = rows[:args.max_rows]
        ds = MIBTrainDataset(os.environ["MIB_DATA"], rows=rows, res=args.size, seed=args.seed)
        print(f"MIB training tuples: {len(ds)}")
    else:
        assert args.root, "--root or --mib required"
        ds = PairedShadowDataset(args.root, args.size, train=True)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=args.workers, drop_last=True,
                    pin_memory=True, persistent_workers=args.workers > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(dl), eta_min=1e-6)
    amp = args.amp if args.amp != "auto" else ("bf16" if args.arch == "sfrnet" else "fp16")
    if dev != "cuda":
        amp = "none"
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(amp)
    scaler = torch.amp.GradScaler(enabled=(amp == "fp16"))
    print(f"mixed precision: {amp}")

    for ep in range(args.epochs):
        if hasattr(ds, "set_epoch"):
            ds.set_epoch(ep)
        model.train()
        run = {}
        for it, (x, yq, mq, eq, eu) in enumerate(dl):
            x, yq, mq, eq, eu = (t.to(dev, non_blocking=True) for t in (x, yq, mq, eq, eu))
            with torch.autocast(device_type="cuda", dtype=amp_dtype or torch.float16, enabled=amp_dtype is not None):
                if args.no_qarf:
                    pred, aux = model(x, mq), None
                else:
                    pred, aux = model(x, mq, return_aux=True)
                loss, parts = qarf_loss(pred.float(), x, yq, mq, eq, eu,
                                        aux_logits=None if aux is None else aux.float(),
                                        aux_weight=args.aux_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {ep} it {it}: {parts}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            for k, v in parts.items():
                run[k] = run.get(k, 0.0) + v.item()
            if it % 1000 == 0 and it > 0:
                torch.save({"state_dict": model.state_dict(), "args": vars(args), "epoch": ep, "it": it},
                           os.path.join(args.out, "last.pth"))
            if it % 100 == 0:
                print(f"ep {ep} it {it}/{len(dl)} loss {loss.item():.4f} " +
                      " ".join(f"{k} {v.item():.4f}" for k, v in parts.items()), flush=True)
        print(f"== epoch {ep} " + " ".join(f"{k} {v/len(dl):.4f}" for k, v in run.items()), flush=True)
        torch.save({"state_dict": model.state_dict(), "args": vars(args), "epoch": ep},
                   os.path.join(args.out, "last.pth"))


if __name__ == "__main__":
    main()
