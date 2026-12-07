"""Wiring checks for QARF on the SFR-Net (LaMa FFC-ResNet) generator. CPU, ~1 min."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qarf import SFRNetBackbone, SFRNetQARF, qarf_loss  # noqa: E402

torch.manual_seed(0)
S = 64  # small, the generator is resolution-agnostic (multiple of 8)


def _batch(b=2):
    x = torch.rand(b, 3, S, S)
    mq = torch.zeros(b, 1, S, S); mq[:, :, 20:44, 16:36] = 1.0
    eq = torch.zeros_like(mq); eq[:, :, 44:56, 16:40] = 1.0
    eu = torch.zeros_like(mq)
    yq = (x + 0.1 * eq).clamp(0, 1)
    return x, mq, yq, eq, eu


def test_backbone_matches_plain_generator():
    """Running the Sequential layer by layer (with the QARF split points) must equal the plain generator."""
    base = SFRNetBackbone().eval()
    model = SFRNetQARF().eval()
    model.load_backbone(base.state_dict())
    x, mq, *_ = _batch()
    with torch.no_grad():
        ref = base.generator(torch.cat([x, mq], 1))
        out = model(x, mq)
    assert out.shape == x.shape
    assert torch.allclose(ref, out, atol=1e-6)        # zero-init corrections -> identical


def test_taps_are_read_only():
    model = SFRNetQARF().train()
    x, mq, *_ = _batch()
    _, aux = model(x, mq, return_aux=True)
    aux.sum().backward()
    assert all(p.grad is None or torch.all(p.grad == 0) for p in model.backbone_parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.qarf_parameters())


def test_full_loss_trains_both_parts():
    model = SFRNetQARF().train()
    x, mq, yq, eq, eu = _batch()
    pred, aux = model(x, mq, return_aux=True)
    loss, parts = qarf_loss(pred, x, yq, mq, eq, eu, aux_logits=aux)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.backbone_parameters())
    assert model.qarf.head_deep[-1].weight.grad.abs().sum() > 0
    assert model.qarf.head_mid[-1].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("kw", [dict(use_anchoring=False), dict(use_spatial_attention=False), dict(qarf_mode="local")])
def test_controls_run(kw):
    model = SFRNetQARF(**kw).eval()
    x, mq, *_ = _batch(1)
    with torch.no_grad():
        y = model(x, mq)
    assert y.shape == x.shape and torch.isfinite(y).all()


def test_param_count():
    model = SFRNetQARF()
    nb = sum(p.numel() for p in model.backbone_parameters()) / 1e6
    nq = sum(p.numel() for p in model.qarf_parameters()) / 1e6
    print(f"\nSFR-Net generator: {nb:.2f}M   QARF: {nq:.2f}M  (+{100*nq/nb:.1f}%)")
    assert 45 < nb < 55            # big-lama generator is ~51M


def test_autocast_runs_and_is_finite():
    """FFTs must not run in reduced precision (fp16 NaN'd on GPU; cuFFT has no bf16).
    On CPU, autocast uses bf16: the patched Fourier unit must still run and stay finite."""
    model = SFRNetQARF().eval()
    x, mq, *_ = _batch(1)
    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        y = model(x, mq)
    assert torch.isfinite(y.float()).all()
