"""Pure-PyTorch 2-D neighborhood attention.

Stand-in for ``natten.NeighborhoodAttention2D`` so the RASM backbone can run (forward and
backward) on CPU or on machines without natten. It matches natten's constructor signature
and tensor layout (B, H, W, C) but uses zero-padded, dilated unfold windows rather than
natten's edge-clamped windows, so numbers are close to, not identical with, natten's.
Use the real natten kernel for training on GPU.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class NeighborhoodAttention2D(nn.Module):
    def __init__(self, dim, kernel_size=7, dilation=1, num_heads=8, qkv_bias=True,
                 qk_scale=None, attn_drop=0.0, proj_drop=0.0, **unused):
        super().__init__()
        assert dim % num_heads == 0
        self.dim, self.heads, self.k, self.d = dim, num_heads, kernel_size, dilation
        self.scale = qk_scale or (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):  # x: B, H, W, C
        B, H, W, C = x.shape
        h, k, d = self.heads, self.k, self.d
        pad = (k // 2) * d
        qkv = self.qkv(x).view(B, H * W, 3, h, C // h).permute(2, 0, 3, 1, 4)  # 3,B,h,HW,hd
        q, kk, v = qkv[0], qkv[1], qkv[2]
        kk = kk.permute(0, 1, 3, 2).reshape(B, C, H, W)
        v = v.permute(0, 1, 3, 2).reshape(B, C, H, W)
        # B, C*k*k, HW  ->  B, h, hd, k*k, HW
        ku = F.unfold(kk, k, dilation=d, padding=pad).view(B, h, C // h, k * k, H * W)
        vu = F.unfold(v, k, dilation=d, padding=pad).view(B, h, C // h, k * k, H * W)
        valid = F.unfold(x.new_ones(B, 1, H, W), k, dilation=d, padding=pad).view(B, 1, k * k, H * W)
        attn = torch.einsum("bhnc,bhckn->bhnk", q * self.scale, ku)  # B,h,HW,k*k
        attn = attn.masked_fill(valid.permute(0, 1, 3, 2) == 0, float("-inf")).softmax(-1)
        attn = self.attn_drop(attn)
        out = torch.einsum("bhnk,bhckn->bhnc", attn, vu).permute(0, 2, 1, 3).reshape(B, H, W, C)
        return self.proj_drop(self.proj(out))
