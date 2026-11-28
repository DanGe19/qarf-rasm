"""Training objective from the report, eq. (1):

    L_RGB = l_Omega(p, y_q) + l_Eq(p, y_q) + 2 l_{Omega \\ Eq}(p, x) + l_mq(p, x) + 0.25 l_Eu(p, x)

where l_S is SmoothL1 averaged over region S. QARF adds an auxiliary BCE loss on the
broken-shadow map (E_q) at the 1/8 grid. E_q and E_u are used only here, never by the network.
"""
import torch
import torch.nn.functional as F


def region_smooth_l1(pred, target, region, beta=1.0):
    """SmoothL1 averaged over the pixels selected by ``region`` (B,1,H,W, values in [0,1])."""
    diff = F.smooth_l1_loss(pred, target, reduction="none", beta=beta)
    w = region.expand_as(diff)
    return (diff * w).sum() / w.sum().clamp_min(1.0)


def qarf_loss(pred, x, y_q, m_q, e_q, e_u, aux_logits=None, aux_weight=1.0, beta=1.0):
    """
    pred   model output p            (B,3,H,W)
    x      input image               (B,3,H,W)
    y_q    target: only the selected object's shadow restored
    m_q    query mask (selected object)        (B,1,H,W)
    e_q    broken region of the selected object (B,1,H,W)
    e_u    broken regions of other objects      (B,1,H,W)
    aux_logits  QARF aux head output (B,1,h,w) or None
    Returns total loss and a dict of the parts.
    """
    ones = torch.ones_like(m_q)
    parts = {
        "whole": region_smooth_l1(pred, y_q, ones, beta),
        "eq": region_smooth_l1(pred, y_q, e_q, beta),
        "keep_outside": 2.0 * region_smooth_l1(pred, x, 1.0 - e_q, beta),
        "keep_object": region_smooth_l1(pred, x, m_q, beta),
        "keep_other": 0.25 * region_smooth_l1(pred, x, e_u, beta),
    }
    if aux_logits is not None:
        tgt = F.adaptive_avg_pool2d(e_q.to(aux_logits.dtype), aux_logits.shape[-2:])
        parts["aux"] = aux_weight * F.binary_cross_entropy_with_logits(aux_logits, tgt)
    total = sum(parts.values())
    return total, {k: v.detach() for k, v in parts.items()}
