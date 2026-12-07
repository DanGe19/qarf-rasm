"""SFR-Net generator (Han & Lee, Multimedia Systems 2025; code 2026) with the QARF branch plugged in.

SFR-Net's guided network G_S is the LaMa "big-lama" FFC-ResNet generator: a 4-channel input
(RGB + mask), 3 stride-2 FFC downsamplings (1 -> 1/2 -> 1/4 -> 1/8), 18 FFC residual blocks at 1/8
(512 ch, split 25 % local / 75 % global), 3 transposed-conv upsamplings, sigmoid output. No U-Net skips.

How it is used here (differs from SFR-Net's own inpainting use, see README):
* the 4th input channel is the **query (object) mask** m_q, as for the other backbones;
* the **raw full-image generator output** is used — SFR-Net's compositing ``mask*pred + (1-mask)*x``
  is not applied, because our mask marks the object, not the region to change;
* no linear colour post-processing.

QARF sites (same recipe as RASM: taps read-only, corrections start at zero):
    read:     encoder 1/4 (model[3] output, 256 ch)  +  bottleneck 1/8 (after the 18 FFC blocks, 512 ch)
    correct:  bottleneck 1/8 (512 ch, before the decoder)  +  decoder 1/4 (after the first upsampling, 256 ch)
"""
import os
import sys

import torch
import torch.nn as nn

from .qarf import QARF

_HERE = os.path.dirname(os.path.abspath(__file__))
SFRNET_DIR = os.path.join(os.path.dirname(_HERE), "third_party", "SFRNet")
if not os.path.exists(os.path.join(SFRNET_DIR, "models", "ffc.py")):
    raise ImportError(f"SFRNet submodule not found at {SFRNET_DIR}. Run: git submodule update --init --recursive")
if SFRNET_DIR not in sys.path:
    sys.path.insert(0, SFRNET_DIR)

from models import ffc as _ffc                # noqa: E402  (third_party/SFRNet, untouched)
from models.ffc import FFCResNetGenerator  # noqa: E402


def _fourier_unit_fp32(self, x, _orig=_ffc.FourierUnit.forward):
    """cuFFT has no bf16 and fp16 FFTs overflow here (NaN from the first step under fp16 autocast,
    checked on a real batch). Run the Fourier unit in fp32 and hand back the caller's dtype; every
    other layer still uses mixed precision. Numerically identical to the original in fp32."""
    if x.dtype == torch.float32 and not torch.is_autocast_enabled():
        return _orig(self, x)
    with torch.autocast(device_type=x.device.type, enabled=False):
        return _orig(self, x.float()).to(x.dtype)


_ffc.FourierUnit.forward = _fourier_unit_fp32


def _tuple_to_tensor(x):
    """FFC layers pass (local, global) tuples; concatenate to one tensor (global may be the int 0)."""
    if isinstance(x, tuple):
        x_l, x_g = x
        return x_l if not torch.is_tensor(x_g) else torch.cat([x_l, x_g], 1)
    return x


def _tensor_to_tuple(x, n_local):
    return (x[:, :n_local], x[:, n_local:]) if x.shape[1] > n_local else (x, 0)


class SFRNetBackbone(nn.Module):
    """Plain SFR-Net / LaMa generator with the same forward signature as our other backbones:
    forward(x, mq) -> (B,3,H,W). Equivalent to ``generator(torch.cat([x, mq], 1))``."""
    def __init__(self, ngf=64, n_blocks=18):
        super().__init__()
        self.generator = FFCResNetGenerator(input_nc=4, output_nc=3, ngf=ngf, n_downsampling=3, n_blocks=n_blocks)
        self.ngf, self.n_blocks = ngf, n_blocks

    # indices into generator.model (see FFCResNetGenerator docstring)
    @property
    def _idx(self):
        nb = self.n_blocks
        return dict(enc_end=5, blocks=(5, 5 + nb), concat=5 + nb, up1=(6 + nb, 9 + nb), rest=9 + nb)

    def load_pretrained(self, path, strict=True):
        """Load SFR-Net's released weights (sfrnet_istd_plus.pth) or a LaMa big-lama .ckpt."""
        from models import load_checkpoint_file, extract_generator_state_dict  # third_party/SFRNet
        sd = extract_generator_state_dict(load_checkpoint_file(path))
        return self.generator.load_state_dict(sd, strict=strict)

    def forward(self, x, mq):
        return self.generator(torch.cat([x, mq], 1))


class SFRNetQARF(SFRNetBackbone):
    def __init__(self, ngf=64, n_blocks=18, qarf_dim=128, qarf_heads=4, qarf_depth=3, qarf_registers=4,
                 qarf_mlp_ratio=2.0, use_anchoring=True, use_spatial_attention=True, qarf_mode="qarf", qarf_aux=True):
        super().__init__(ngf, n_blocks)
        c8, c4 = ngf * 8, ngf * 4          # 512 @1/8, 256 @1/4
        self.qarf = QARF(in_deep=c8, in_mid=c4, out_deep=c8, out_mid=c4,
                         dim=qarf_dim, heads=qarf_heads, depth=qarf_depth, n_registers=qarf_registers,
                         mlp_ratio=qarf_mlp_ratio, use_anchoring=use_anchoring,
                         use_spatial_attention=use_spatial_attention, mode=qarf_mode, aux=qarf_aux)
        self.last_aux = None

    def backbone_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("qarf.")]

    def qarf_parameters(self):
        return list(self.qarf.parameters())

    def load_backbone(self, state_dict, strict=True):
        """Load a plain SFRNetBackbone state_dict (keys 'generator.model.*')."""
        own = {k for k in self.state_dict() if not k.startswith("qarf.")}
        missing = [k for k in own if k not in state_dict]
        if strict and missing:
            raise KeyError(f"backbone keys missing: {missing[:5]} ...")
        return self.load_state_dict({k: v for k, v in state_dict.items() if k in own}, strict=False)

    def forward(self, x, mq, return_aux=False):
        m = self.generator.model
        i = self._idx
        h = torch.cat([x, mq], 1)
        # ---- encoder: pad, input FFC, 3 downsamplings
        for k in range(0, i["enc_end"]):
            h = m[k](h)
            if k == 3:                                   # output of the 1/4 downsampling (256 ch, tuple)
                feat_mid = _tuple_to_tensor(h)
        # ---- bottleneck: 18 FFC residual blocks
        for k in range(*i["blocks"]):
            h = m[k](h)
        deep = _tuple_to_tensor(h)                       # (B,512,h/8,w/8) == ConcatTupleLayer output
        # ---- QARF: read-only taps, zero-init corrections
        corr_deep, corr_mid, aux = self.qarf(deep.detach(), feat_mid.detach(), mq)
        self.last_aux = aux
        h = deep + corr_deep
        # ---- decoder: first upsampling to 1/4, correction, then the rest
        for k in range(*i["up1"]):
            h = m[k](h)
        h = h + corr_mid
        for k in range(i["rest"], len(m)):
            h = m[k](h)
        return (h, aux) if return_aux else h
