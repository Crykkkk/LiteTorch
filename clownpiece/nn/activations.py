# Sigmoid, ReLU, Tanh, LeakyReLU

from clownpiece.tensor import Tensor
from clownpiece.nn.module import Module

class Sigmoid(Module):
  def __init__(self):
    super().__init__()

  def forward(self, x: Tensor) -> Tensor:
    return 1 / (1 + (-x).exp())

class ReLU(Module):
  def __init__(self):
    super().__init__()

  def forward(self, x: Tensor) -> Tensor:
    return x.clamp(0.0, float("inf"))

class Tanh(Module):
  def __init__(self):
    super().__init__()

  def forward(self, x: Tensor) -> Tensor:
    return x.tanh()

class LeakyReLU(Module):
  def __init__(self, negative_slope: float = 0.01):
    super().__init__()
    self.negative_slope = negative_slope

  def forward(self, x: Tensor) -> Tensor:
    positive = x.clamp(0.0, float("inf"))
    return self.negative_slope * x + (1 - self.negative_slope) * positive

  def extra_repr(self) -> str:
    return f"negative_slope={self.negative_slope}"


class GELU(Module):
  """GPT-2 tanh approximation, with FP32 intermediates for AMP."""

  def forward(self, x):
    from clownpiece.tensor import _graph_capture
    trace = _graph_capture.get()
    if trace is not None:
      return trace.call("gelu", _gelu, (x,), {})
    return _gelu(x)


def _gelu(x):
  from clownpiece.autograd import engine, is_grad_enabled
  from clownpiece import tensor_impl as cp
  if engine.native_enabled and (x.dtype == "float32" or (x.is_cuda and x.dtype in ("float16", "bfloat16"))):
    if is_grad_enabled() and x.requires_grad:
      return engine.apply("GELU", (x,))
    return Tensor(cp.gelu(x._impl), requires_grad=False)
  v = x.to(dtype="float32")
  inner = 0.7978845608028654 * v * (1.0 + 0.044715 * v.pow(2))
  return (0.5 * v * (1.0 + inner.tanh())).to(dtype=x.dtype)
