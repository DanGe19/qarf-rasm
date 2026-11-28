"""QARF: Query-Anchored Repair Feedback branch.

Implements the plug-in branch described in "Make It Belong: Query-Anchored Shadow Repair"
(Wang & Chen, EN.601.762 midterm report):

* reads the two deepest backbone levels **read-only** (the wrapper detaches them),
* turns both into spatial tokens on the 1/8 grid,
* part A, *query anchoring*: per-position query geometry + one query token built from the
  features averaged inside the query mask and a shape descriptor,
* part B, *spatial attention*: 3 attention blocks over spatial tokens + query token +
  4 registers (Darcet et al., 2024),
* two correction heads (1/8 and 1/4) whose last layer **starts at zero** (Zhang et al., 2023),
  so training starts from the backbone's own output,
* an auxiliary head that predicts where the shadow is broken; only the training loss reads it.

Controls from the report are switches on this module:
  ``use_anchoring=False``        -> "without A": geometry and descriptor zeroed, average over the whole image
  ``use_spatial_attention=False`` -> "without B": spatial tokens see only themselves, the query token and registers
  ``mode="local"``               -> "local" control: global attention + registers replaced by small local mixers
                                   (global pooling remains)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- helpers
def sincos_pos_embed(dim, h, w, device, dtype):
    """Fixed 2-D sine-cosine positional embedding, (h*w, dim)."""
    assert dim % 4 == 0
    d = dim // 4
    omega = torch.arange(d, device=device, dtype=torch.float32) / d
    omega = 1.0 / (10000 ** omega)
    ys, xs = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                            torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
    out = []
    for g in (ys.reshape(-1), xs.reshape(-1)):
        a = g[:, None] * omega[None, :]
        out += [a.sin(), a.cos()]
    return torch.cat(out, 1).to(dtype)


def zero_module(m):
    for p in m.parameters():
        nn.init.zeros_(p)
    return m


def mask_geometry(mask8):
    """Per-position query geometry and a global shape descriptor from the soft 1/8 mask.

    mask8: (B,1,h,w) in [0,1].
    Returns geometry (B,6,h,w) and descriptor (B,10).
    geometry channels: mask value, dx, dy to the mask centroid (grid units in [-2,2]),
      euclidean distance, inside-bbox flag, mask-empty flag.
    descriptor: area fraction, cx, cy, bbox w, bbox h, log aspect, var_x, var_y, cov_xy, empty flag.
    """
    B, _, h, w = mask8.shape
    dev, dt = mask8.device, mask8.dtype
    ys = torch.linspace(-1, 1, h, device=dev, dtype=dt)
    xs = torch.linspace(-1, 1, w, device=dev, dtype=dt)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")           # h,w
    m = mask8[:, 0]                                           # B,h,w
    area = m.sum((1, 2))                                      # B
    empty = (area < 1e-6).to(dt)                              # B
    den = area.clamp_min(1e-6)
    cx = (m * gx).sum((1, 2)) / den
    cy = (m * gy).sum((1, 2)) / den
    cx = cx * (1 - empty)                                     # empty mask -> image centre
    cy = cy * (1 - empty)
    dx = gx[None] - cx[:, None, None]
    dy = gy[None] - cy[:, None, None]
    dist = torch.sqrt(dx ** 2 + dy ** 2 + 1e-8)
    var_x = (m * dx ** 2).sum((1, 2)) / den
    var_y = (m * dy ** 2).sum((1, 2)) / den
    cov = (m * dx * dy).sum((1, 2)) / den
    # bounding box of the (thresholded) mask; whole image when empty
    hard = m > 0.5
    rows = hard.any(2)                                        # B,h
    cols = hard.any(1)                                        # B,w
    def _bounds(flags, n):
        idx = torch.arange(n, device=dev)
        lo = torch.where(flags, idx, torch.full_like(idx, n)).amin(1)
        hi = torch.where(flags, idx, torch.full_like(idx, -1)).amax(1)
        has = flags.any(1)
        lo = torch.where(has, lo, torch.zeros_like(lo))
        hi = torch.where(has, hi, torch.full_like(hi, n - 1))
        return lo, hi
    r0, r1 = _bounds(rows, h)
    c0, c1 = _bounds(cols, w)
    iy = torch.arange(h, device=dev)[None, :, None]
    ix = torch.arange(w, device=dev)[None, None, :]
    inbox = ((iy >= r0[:, None, None]) & (iy <= r1[:, None, None]) &
             (ix >= c0[:, None, None]) & (ix <= c1[:, None, None])).to(dt)
    bw = (c1 - c0 + 1).to(dt) / w
    bh = (r1 - r0 + 1).to(dt) / h
    geometry = torch.stack([m, dx, dy, dist, inbox, empty[:, None, None].expand(B, h, w)], 1)
    descriptor = torch.stack([area / (h * w), cx, cy, bw, bh, torch.log(bw / bh.clamp_min(1e-6)),
                              var_x, var_y, cov, empty], 1)
    return geometry, descriptor


# ----------------------------------------------------------------------------- blocks
class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, attn_mask=None):  # x: B,N,C ; attn_mask: bool (N,N) True = may attend
        B, N, C = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.proj(out.transpose(1, 2).reshape(B, N, C))


class LocalMixer(nn.Module):
    """'local' control: depthwise 3x3 + pointwise mixing on the grid, no global attention.
    The query token and registers are updated from global average pooling (pooling remains)."""
    def __init__(self, dim):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.pw = nn.Linear(dim, dim)
        self.extra = nn.Linear(2 * dim, dim)

    def forward(self, x, hw, n_extra):
        h, w = hw
        B, N, C = x.shape
        sp, ex = x[:, :N - n_extra], x[:, N - n_extra:]
        g = self.dw(sp.transpose(1, 2).reshape(B, C, h, w)).flatten(2).transpose(1, 2)
        sp = self.pw(g)
        pooled = sp.mean(1, keepdim=True).expand(-1, n_extra, -1)
        ex = self.extra(torch.cat([ex, pooled], -1))
        return torch.cat([sp, ex], 1)


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio, local=False):
        super().__init__()
        self.local = local
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.mix = LocalMixer(dim) if local else Attention(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
                                 nn.Linear(int(dim * mlp_ratio), dim))

    def forward(self, x, hw, n_extra, attn_mask=None):
        y = self.n1(x)
        y = self.mix(y, hw, n_extra) if self.local else self.mix(y, attn_mask)
        x = x + y
        return x + self.mlp(self.n2(x))


# ----------------------------------------------------------------------------- QARF
class QARF(nn.Module):
    def __init__(self, in_deep, in_mid, out_deep, out_mid, dim=128, heads=4, depth=3,
                 n_registers=4, mlp_ratio=2.0, use_anchoring=True, use_spatial_attention=True,
                 mode="qarf", aux=True):
        """
        in_deep / in_mid   channels of the two read-only taps (1/8 level, 1/4 level)
        out_deep / out_mid channels of the two decoder sites that receive corrections (1/8, 1/4)
        mode               "qarf" (default) or "local" (control from the report)
        """
        super().__init__()
        assert mode in ("qarf", "local")
        self.dim, self.n_reg = dim, n_registers
        self.use_anchoring, self.use_spatial_attention, self.mode, self.aux = \
            use_anchoring, use_spatial_attention, mode, aux

        # spatial tokens on the 1/8 grid
        self.proj_deep = nn.Conv2d(in_deep, dim, 1)
        self.proj_mid = nn.Conv2d(in_mid, dim, 1)
        self.token_norm = nn.LayerNorm(dim)
        # part A: query anchoring
        self.geo_proj = nn.Linear(6, dim)
        self.desc_proj = nn.Sequential(nn.Linear(10, dim), nn.GELU(), nn.Linear(dim, dim))
        self.query_mlp = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.query_type = nn.Parameter(torch.zeros(1, 1, dim))
        # part B: spatial attention with registers
        self.registers = nn.Parameter(torch.randn(1, n_registers, dim) * 0.02)
        self.blocks = nn.ModuleList([Block(dim, heads, mlp_ratio, local=(mode == "local"))
                                     for _ in range(depth)])
        self.out_norm = nn.LayerNorm(dim)
        # correction heads: last layer starts at zero
        self.head_deep = nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), nn.GELU(),
                                       zero_module(nn.Conv2d(dim, out_deep, 1)))
        self.head_mid = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                      nn.Conv2d(dim, dim, 3, padding=1), nn.GELU(),
                                      zero_module(nn.Conv2d(dim, out_mid, 1)))
        self.head_aux = nn.Conv2d(dim, 1, 1) if aux else None

    # attention mask for "without B": spatial tokens attend only to themselves, the query token and the registers
    def _attn_mask(self, n_sp, n_extra, device):
        if self.use_spatial_attention or self.mode == "local":
            return None
        N = n_sp + n_extra
        allow = torch.zeros(N, N, dtype=torch.bool, device=device)
        allow[:, n_sp:] = True                                  # everyone sees query + registers
        allow[n_sp:, :] = True                                  # query + registers see everyone
        allow[torch.arange(n_sp), torch.arange(n_sp)] = True    # spatial tokens see themselves
        return allow

    def forward(self, feat_deep, feat_mid, mask):
        """
        feat_deep (B,Cd,h,w) at 1/8, feat_mid (B,Cm,2h,2w) at 1/4, mask (B,1,H,W) full-res query mask.
        Returns corr_deep (B,out_deep,h,w), corr_mid (B,out_mid,2h,2w), aux_logits (B,1,h,w) or None.
        """
        B, _, h, w = feat_deep.shape
        tok = self.proj_deep(feat_deep) + self.proj_mid(F.avg_pool2d(feat_mid, 2))
        tok = tok.flatten(2).transpose(1, 2)                                    # B,hw,dim
        tok = self.token_norm(tok) + sincos_pos_embed(self.dim, h, w, tok.device, tok.dtype)[None]

        # ---- part A: query anchoring
        mask8 = F.adaptive_avg_pool2d(mask.to(tok.dtype), (h, w))
        geometry, descriptor = mask_geometry(mask8)
        if not self.use_anchoring:
            geometry = torch.zeros_like(geometry)
            descriptor = torch.zeros_like(descriptor)
            weights = torch.ones(B, h * w, 1, device=tok.device, dtype=tok.dtype)
        else:
            weights = mask8.flatten(2).transpose(1, 2)                          # B,hw,1
            weights = weights + (weights.sum(1, keepdim=True) < 1e-6).to(tok.dtype)  # empty mask -> whole image
        tok = tok + self.geo_proj(geometry.flatten(2).transpose(1, 2))
        pooled = (tok * weights).sum(1) / weights.sum(1).clamp_min(1e-6)        # B,dim
        query = self.query_mlp(torch.cat([pooled, self.desc_proj(descriptor)], -1))
        query = query[:, None] + self.query_type                                # B,1,dim

        # ---- part B: spatial attention with query token and registers
        n_extra = 1 + self.n_reg
        x = torch.cat([tok, query, self.registers.expand(B, -1, -1)], 1)
        attn_mask = self._attn_mask(h * w, n_extra, tok.device)
        for blk in self.blocks:
            x = blk(x, (h, w), n_extra, attn_mask)
        sp = self.out_norm(x[:, :h * w]).transpose(1, 2).reshape(B, self.dim, h, w)

        corr_deep = self.head_deep(sp)
        corr_mid = self.head_mid(sp)
        aux = self.head_aux(sp) if self.head_aux is not None else None
        return corr_deep, corr_mid, aux
