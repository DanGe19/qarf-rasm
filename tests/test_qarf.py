"""Checks that QARF is wired into RASM the way the report describes.

Run:  python -m pytest tests -q      (CPU is fine; uses the pure-PyTorch neighborhood-attention fallback)
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from third_party.rasm import model as rasm_model          # noqa: E402
from qarf.na_fallback import NeighborhoodAttention2D      # noqa: E402

# On CPU natten (>=0.21) cannot run backward, so use the fallback kernel for these tests.
if not torch.cuda.is_available():
    rasm_model.NeighborhoodAttention = NeighborhoodAttention2D

from third_party.rasm.model import RASM                   # noqa: E402
from qarf import RASMQARF, qarf_loss                      # noqa: E402

torch.manual_seed(0)
S = 128  # image size for the tests (fast); the backbone itself is resolution-agnostic
KW = dict(img_size=S, embed_dim=32, win_size=10, token_projection="linear", token_mlp="leff")


def _batch(b=2):
    x = torch.rand(b, 3, S, S)
    mq = torch.zeros(b, 1, S, S)
    mq[:, :, 40:90, 30:70] = 1.0
    eq = torch.zeros_like(mq); eq[:, :, 85:110, 30:80] = 1.0
    eu = torch.zeros_like(mq); eu[:, :, 5:20, 100:120] = 1.0
    yq = (x + 0.1 * eq).clamp(0, 1)
    return x, mq, yq, eq, eu


def test_zero_init_matches_backbone():
    """Corrections start at zero -> RASM+QARF must reproduce plain RASM exactly at init."""
    base = RASM(**KW).eval()
    model = RASMQARF(**KW).eval()
    model.load_backbone(base.state_dict())
    x, mq, *_ = _batch()
    with torch.no_grad():
        assert torch.allclose(base(x, mq), model(x, mq), atol=1e-6)


def test_output_shape_and_aux():
    model = RASMQARF(**KW).eval()
    x, mq, *_ = _batch()
    with torch.no_grad():
        y, aux = model(x, mq, return_aux=True)
    assert y.shape == x.shape and torch.isfinite(y).all()
    assert aux.shape == (x.shape[0], 1, S // 8, S // 8)


def test_taps_are_read_only():
    """A loss that depends only on QARF's output must not send gradient into the backbone."""
    model = RASMQARF(**KW).train()
    x, mq, *_ = _batch()
    _, aux = model(x, mq, return_aux=True)
    aux.sum().backward()
    assert all(p.grad is None or torch.all(p.grad == 0) for p in model.backbone_parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.qarf_parameters())


def test_full_loss_trains_both_parts():
    model = RASMQARF(**KW).train()
    x, mq, yq, eq, eu = _batch()
    pred, aux = model(x, mq, return_aux=True)
    loss, parts = qarf_loss(pred, x, yq, mq, eq, eu, aux_logits=aux)
    loss.backward()
    assert torch.isfinite(loss) and set(parts) == {"whole", "eq", "keep_outside", "keep_object", "keep_other", "aux"}
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.backbone_parameters())
    # the zero-initialised last layers receive gradient, so corrections leave zero after one step
    assert model.qarf.head_deep[-1].weight.grad.abs().sum() > 0
    assert model.qarf.head_mid[-1].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("kw", [
    dict(use_anchoring=False),             # "without A"
    dict(use_spatial_attention=False),     # "without B"
    dict(qarf_mode="local"),               # "local" control
    dict(qarf_aux=False),
])
def test_controls_run(kw):
    model = RASMQARF(**KW, **kw).eval()
    x, mq, *_ = _batch(1)
    with torch.no_grad():
        y = model(x, mq)
    assert y.shape == x.shape and torch.isfinite(y).all()


def test_empty_mask_is_safe():
    model = RASMQARF(**KW).eval()
    x, mq, *_ = _batch(1)
    with torch.no_grad():
        y = model(x, torch.zeros_like(mq))
    assert torch.isfinite(y).all()


def test_param_budget():
    model = RASMQARF(**KW)
    n_qarf = sum(p.numel() for p in model.qarf_parameters())
    n_back = sum(p.numel() for p in model.backbone_parameters())
    print(f"\nRASM backbone: {n_back/1e6:.2f}M   QARF: {n_qarf/1e6:.2f}M  (+{100*n_qarf/n_back:.1f}%)")
    assert 0.5e6 < n_qarf < 3e6
