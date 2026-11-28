"""RASM (Liu, Li & Guo, ACM MM 2024) with the QARF branch plugged in.

RASM is a 3-level U-shaped network (1, 1/2, 1/4, bottleneck 1/8) that already takes the
mask as a 4th input channel, so the query mask ``mq`` enters it exactly as it enters NAFNet
in the report. Following the ShadowFormer/DRUNet recipe of the report (same depth):

    read-only taps:   bottleneck 1/8  (conv3, 8E ch)   +  encoder 1/4 (conv2, 4E ch)
    corrections:      bottleneck 1/8  (conv3, 8E ch)   +  decoder 1/4 (deconv0, 8E ch)

Both taps are detached, so no gradient flows from QARF back into the backbone; the backbone
keeps training through its own path. Corrections start at zero, so at initialisation
``RASMQARF`` == ``RASM``.
"""
import torch
import torch.nn as nn

from third_party.rasm.model import RASM
from .qarf import QARF


def _to_img(tokens, hw):
    B, L, C = tokens.shape
    return tokens.transpose(1, 2).reshape(B, C, hw[0], hw[1])


def _to_tok(img):
    return img.flatten(2).transpose(1, 2)


class RASMQARF(RASM):
    def __init__(self, *args, qarf_dim=128, qarf_heads=4, qarf_depth=3, qarf_registers=4,
                 qarf_mlp_ratio=2.0, use_anchoring=True, use_spatial_attention=True,
                 qarf_mode="qarf", qarf_aux=True, **kwargs):
        super().__init__(*args, **kwargs)
        E = self.embed_dim
        self.qarf = QARF(in_deep=8 * E, in_mid=4 * E, out_deep=8 * E, out_mid=8 * E,
                         dim=qarf_dim, heads=qarf_heads, depth=qarf_depth, n_registers=qarf_registers,
                         mlp_ratio=qarf_mlp_ratio, use_anchoring=use_anchoring,
                         use_spatial_attention=use_spatial_attention, mode=qarf_mode, aux=qarf_aux)
        self.last_aux = None

    # convenience for optimisers / param counts
    def backbone_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("qarf.")]

    def qarf_parameters(self):
        return list(self.qarf.parameters())

    def load_backbone(self, state_dict, strict=True):
        """Load a plain RASM checkpoint (e.g. the released ISTD+/SRD weights)."""
        own = {k: v for k, v in self.state_dict().items() if not k.startswith("qarf.")}
        missing = [k for k in own if k not in state_dict]
        if strict and missing:
            raise KeyError(f"backbone keys missing from checkpoint: {missing[:5]} ...")
        return self.load_state_dict({k: v for k, v in state_dict.items() if k in own}, strict=False)

    def forward(self, x, xm, mask=None, return_aux=False):
        H, W = x.shape[2], x.shape[3]
        pool = nn.MaxPool2d(2)
        y = self.pos_drop(self.input_proj(torch.cat((x, xm), 1)))

        # ---- encoder (unchanged)
        s0 = (H, W)
        conv0 = self.encoderlayer_0(y, xm, mask=mask, img_size=s0)
        pool0 = self.dowsample_0(conv0, img_size=s0)
        xm1 = pool(xm); s1 = (H // 2, W // 2)
        conv1 = self.encoderlayer_1(pool0, xm1, mask=mask, img_size=s1)
        pool1 = self.dowsample_1(conv1, img_size=s1)
        xm2 = pool(xm1); s2 = (H // 4, W // 4)
        conv2 = self.encoderlayer_2(pool1, xm2, mask=mask, img_size=s2)
        pool2 = self.dowsample_2(conv2, img_size=s2)
        xm3 = pool(xm2); s3 = (H // 8, W // 8)

        # ---- bottleneck
        conv3 = self.conv(pool2, xm3, mask=mask, img_size=s3)

        # ---- QARF: read-only taps, corrections that start at zero
        corr_deep, corr_mid, aux = self.qarf(_to_img(conv3, s3).detach(), _to_img(conv2, s2).detach(), xm)
        self.last_aux = aux
        conv3 = conv3 + _to_tok(corr_deep)

        # ---- decoder (correction added after decoderlayer_0, i.e. at 1/4)
        up0 = self.upsample_0(conv3, img_size=s3)
        deconv0 = self.decoderlayer_0(torch.cat([up0, conv2], -1), xm2, mask=mask, img_size=s2)
        deconv0 = deconv0 + _to_tok(corr_mid)

        up1 = self.upsample_1(deconv0, img_size=s2)
        deconv1 = self.decoderlayer_1(torch.cat([up1, conv1], -1), xm1, mask=mask, img_size=s1)

        up2 = self.upsample_2(deconv1, img_size=s1)
        deconv2 = self.decoderlayer_2(torch.cat([up2, conv0], -1), xm, mask=mask, img_size=s0)

        out = self.output_proj(deconv2, img_size=s0) + x
        return (out, aux) if return_aux else out
