"""Import the unmodified RASM backbone from the git submodule ``third_party/RASM``.

RASM's ``model.py`` does ``import utils`` (its own helper package) and a hard
``from natten import NeighborhoodAttention2D``. This module

* puts the submodule directory on ``sys.path`` so those imports resolve
  (and stubs RASM's unused ``utils`` import when its extra dependencies are not installed),
* and, when natten is missing *or* we are on CPU (natten >= 0.21 has no CPU backward),
  registers ``qarf.na_fallback`` under the name ``natten`` **before** RASM is imported.

Set ``QARF_FORCE_NATTEN=1`` to always use the real natten kernel.
Nothing in the submodule is modified.
"""
import importlib
import os
import sys
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
RASM_DIR = os.path.join(os.path.dirname(_HERE), "third_party", "RASM")

if not os.path.exists(os.path.join(RASM_DIR, "model.py")):
    raise ImportError(
        f"RASM submodule not found at {RASM_DIR}. Run: git submodule update --init --recursive")

if RASM_DIR not in sys.path:
    sys.path.insert(0, RASM_DIR)


def _want_real_natten():
    if os.environ.get("QARF_FORCE_NATTEN") == "1":
        return True
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        importlib.import_module("natten")
        return True
    except ImportError:
        return False


USING_NATTEN_FALLBACK = False


def _compat_natten():
    """RASM was written for natten <= 0.17 (``NeighborhoodAttention2D(dim, kernel_size, dilation,
    num_heads, qkv_bias, qk_scale, attn_drop, proj_drop)``). natten >= 0.20 renamed/removed
    arguments. Wrap the installed class so RASM's call site works unchanged."""
    import inspect
    import natten
    NA = natten.NeighborhoodAttention2D
    params = inspect.signature(NA.__init__).parameters
    if "attn_drop" in params:            # old API, nothing to do
        return
    class NeighborhoodAttention2D(NA):   # noqa: N801
        def __init__(self, dim, kernel_size=7, dilation=1, num_heads=8, qkv_bias=True,
                     qk_scale=None, attn_drop=0.0, proj_drop=0.0, **unused):
            super().__init__(embed_dim=dim, num_heads=num_heads, kernel_size=kernel_size,
                             dilation=dilation, qkv_bias=qkv_bias, qk_scale=qk_scale, proj_drop=proj_drop)
    natten.NeighborhoodAttention2D = NeighborhoodAttention2D


if "natten" not in sys.modules and not _want_real_natten():
    from . import na_fallback
    stub = types.ModuleType("natten")
    stub.NeighborhoodAttention2D = na_fallback.NeighborhoodAttention2D
    stub.__version__ = "qarf-fallback"
    sys.modules["natten"] = stub
    USING_NATTEN_FALLBACK = True
else:
    _compat_natten()

# RASM's model.py does ``import utils`` but never uses it; its utils package pulls in
# natsort/cv2/sklearn etc. that are irrelevant to the network. Give it an empty module
# unless the real one is importable.
if "utils" not in sys.modules:
    try:
        importlib.import_module("utils")
    except ImportError:
        sys.modules["utils"] = types.ModuleType("utils")

from model import RASM  # noqa: E402  (third_party/RASM/model.py, untouched)

__all__ = ["RASM", "RASM_DIR", "USING_NATTEN_FALLBACK"]
