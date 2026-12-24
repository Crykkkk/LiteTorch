"""Public LiteTorch API. Course imports share the same Tensor and Module classes."""
from clownpiece import (
    Tensor, backward, broadcast, cat, empty, empty_like, gather, no_grad, ones, ones_like,
    randn, randn_like, stack, zeros, zeros_like,
)
from clownpiece import nn, autograd
from . import cuda
from clownpiece.amp import autocast
from clownpiece.utils import optim
from clownpiece.tensor_impl import build_info, memory_stats, reset_peak_memory_stats, empty_cache

float32 = "float32"
float16 = "float16"
bfloat16 = "bfloat16"
int32 = "int32"
int64 = "int64"

# Alias subpackages without loading the Python classes twice.
import sys as _sys

for _package in (nn, autograd, optim):
    _prefix = _package.__name__
    for _name in tuple(_sys.modules):
        if _name == _prefix or _name.startswith(_prefix + "."):
            _sys.modules[__name__ + "." + _prefix.split(".")[-1] + _name[len(_prefix):]] = _sys.modules[_name]


def from_numpy(array, *, device="cpu", requires_grad=False):
    """Copy a NumPy array into independent LiteTorch storage."""
    from clownpiece import tensor_impl
    return Tensor(tensor_impl.from_numpy(array), device=device, requires_grad=requires_grad)


from clownpiece.nn.layers import _linear
from .graph import compile
