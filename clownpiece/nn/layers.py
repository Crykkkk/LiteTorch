# Linear, Embedding, LayerNorm, BatchNorm, MultiheadAttention

from typing import Optional
from clownpiece.tensor import Tensor, empty, ones, zeros, _graph_capture, is_grad_enabled_with_params
from clownpiece import tensor_impl as cp
from clownpiece.autograd import engine
from clownpiece.autograd import no_grad
from clownpiece.amp import projection_dtype
from clownpiece.nn.module import Module, Parameter, Buffer
from . import init
import math



def _linear(x, weight, bias):
  trace = _graph_capture.get()
  if trace is not None:
    return trace.call("linear", _linear_impl, (x, weight, bias), {})
  return _linear_impl(x, weight, bias)


def _linear_impl(x, weight, bias):
  if is_grad_enabled_with_params(x, weight, bias):
    if engine.native_enabled:
      return engine.apply("Linear", (x, weight, bias))
    if x.is_cuda:
      from clownpiece.autograd.cuda import Linear
      return Linear.dispatch(x, weight, bias)
    return x @ weight.transpose(0, 1) + bias
  return Tensor(cp.linear(x._impl, weight._impl, bias._impl), requires_grad=False)


class Linear(Module):

  def __init__(self, in_features: int, out_features: int, bias: bool=True):
    super().__init__()
    self.in_features = in_features
    self.out_features = out_features
    self.weight = Parameter(empty([out_features, in_features]))
    if bias:
      self.bias = Parameter(empty([out_features]))
    else:
      self.register_parameter("bias", None)
    self.reset_parameters()

  def reset_parameters(self) -> None:
    bound = math.sqrt(1 / self.in_features)
    init.uniform_(self.weight, -bound, bound)
    if self.bias is not None:
      init.uniform_(self.bias, -bound, bound)

  def forward(self, x: Tensor) -> Tensor:
    if self.bias is None:
      return x @ self.weight.transpose(-1, -2)
    dtype = projection_dtype() if x.is_cuda else None
    if dtype and x.dtype not in ("int32", "int64"):
      return _linear(x.to(dtype=dtype), self.weight.to(dtype=dtype), self.bias.to(dtype=dtype))
    if self.bias.dtype != x.dtype and not x.is_cuda:
      return x @ self.weight.transpose(-1, -2) + self.bias
    return _linear(x, self.weight, self.bias)

  def extra_repr(self):
    return (
      f"in_features={self.in_features}, "
      f"out_features={self.out_features}, "
      f"bias={self.bias is not None}"
    )


def _embedding(weight, x):
    from clownpiece.autograd.function import IndexedRead
    if x.is_cuda and x.device != weight.device:
        x = x.to(weight.device)
    return IndexedRead.dispatch(weight, x, 0, cp.IndexMode.Embedding)


class Embedding(Module):
    def __init__(self, num_embd: int, embd_dim: int):
      super().__init__()
      if num_embd <= 0 or embd_dim <= 0:
        raise ValueError("num_embd and embd_dim must be positive")
      self.num_embd = num_embd
      self.embd_dim = embd_dim
      self.weight = Parameter(empty([num_embd, embd_dim]))
      init.normal_(self.weight)

    def forward(self, x: Tensor) -> Tensor:
      trace = _graph_capture.get()
      if trace is not None:
        return trace.call("embedding", _embedding, (self.weight, x), {})
      return _embedding(self.weight, x)

    def extra_repr(self) -> str:
      return f"num_embd={self.num_embd}, embd_dim={self.embd_dim}"

def _norm(x, weight, bias, width, eps):
    if is_grad_enabled_with_params(x, weight, bias):
        return engine.apply("LayerNorm", (x, weight, bias, width, eps))
    values = [x._impl] if weight is None else [x._impl, weight._impl, bias._impl]
    return Tensor(cp.layer_norm(values, width, eps), requires_grad=False)


class LayerNorm(Module):
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
      # input is reshaped to (-1, num_features) for normalziation.
      # for example:
      #   to normalize last two dimensions of tensor (batch_size, height, width)
      #   then num_features should be height x width
      # this interface differs from pytorch
      super().__init__()
      if num_features <= 0:
        raise ValueError("num_features must be positive")
      if eps < 0:
        raise ValueError("eps must be non-negative")
      self.num_features = num_features
      self.eps = eps
      self.affine = affine
      if affine:
        self.weight = Parameter(ones([num_features]))
        self.bias = Parameter(zeros([num_features]))
      else:
        self.register_parameter("weight", None)
        self.register_parameter("bias", None)

    def forward(self, x: Tensor) -> Tensor:
      if len(x) % self.num_features != 0:
        raise ValueError("input size must be divisible by num_features")
      if x.is_cuda and projection_dtype() and x.dtype in ("float16", "bfloat16") and (
            self.weight is None or self.weight.dtype == "float32"):
        x = x.to(dtype="float32")
      if engine.native_enabled and (
          x.is_cuda or (x.dtype == "float32" and (self.weight is None or
                         self.weight.dtype == self.bias.dtype == "float32"))):
        args = (x, self.weight, self.bias, self.num_features, self.eps)
        trace = _graph_capture.get()
        if trace is not None:
          return trace.call("layer_norm", _norm, args, {})
        return _norm(*args)
      if x.is_cuda:
        from clownpiece.autograd.cuda import LayerNorm
        return LayerNorm.dispatch(x, self.weight, self.bias, self.num_features, self.eps)
      original_shape = list(x.shape)
      flattened = x.reshape([-1, self.num_features])
      mean = flattened.mean(-1, keepdims=True)
      variance = flattened.var(-1, keepdims=True, unbiased=False)
      output = (flattened - mean) / (variance + self.eps).sqrt()
      if self.affine:
        output = output * self.weight + self.bias
      return output.reshape(original_shape)

    def extra_repr(self) -> str:
      return (
        f"num_features={self.num_features}, eps={self.eps}, "
        f"affine={self.affine}"
      )

class BatchNorm(Module):
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1, affine: bool = True):
      super().__init__()
      if num_features <= 0:
        raise ValueError("num_features must be positive")
      if eps < 0:
        raise ValueError("eps must be non-negative")
      if not 0 <= momentum <= 1:
        raise ValueError("momentum must be between 0 and 1")
      self.num_features = num_features
      self.eps = eps
      self.momentum = momentum
      self.affine = affine
      if affine:
        self.weight = Parameter(ones([num_features]))
        self.bias = Parameter(zeros([num_features]))
      else:
        self.register_parameter("weight", None)
        self.register_parameter("bias", None)
      self.running_mean = Buffer(zeros([num_features]))
      self.running_var = Buffer(ones([num_features]))

    def forward(self, x: Tensor) -> Tensor:
      if x.shape[-1] != self.num_features:
        raise ValueError("the last input dimension must equal num_features")
      original_shape = list(x.shape)
      flattened = x.reshape([-1, self.num_features])

      if self.training:
        mean = flattened.mean(0, keepdims=True)
        variance = flattened.var(0, keepdims=True, unbiased=False)
        with no_grad():
          updated_mean = (
            (1 - self.momentum) * self.running_mean
            + self.momentum * mean.reshape([self.num_features])
          )
          updated_var = (
            (1 - self.momentum) * self.running_var
            + self.momentum * variance.reshape([self.num_features])
          )
          self.running_mean.copy_(updated_mean)
          self.running_var.copy_(updated_var)
      else:
        mean = self.running_mean.reshape([1, self.num_features])
        variance = self.running_var.reshape([1, self.num_features])

      output = (flattened - mean) / (variance + self.eps).sqrt()
      if self.affine:
        output = output * self.weight + self.bias
      return output.reshape(original_shape)

    def extra_repr(self) -> str:
      return (
        f"num_features={self.num_features}, eps={self.eps}, "
        f"momentum={self.momentum}, affine={self.affine}"
      )

class MultiheadAttention(Module):
    def __init__(self, hidden_dim: int, num_heads: int, bias: bool = True):
      super().__init__()
      if hidden_dim <= 0 or num_heads <= 0:
        raise ValueError("hidden_dim and num_heads must be positive")
      if hidden_dim % num_heads != 0:
        raise ValueError("hidden_dim must be divisible by num_heads")
      self.hidden_dim = hidden_dim
      self.num_heads = num_heads
      self.head_dim = hidden_dim // num_heads
      self.q_proj = Linear(hidden_dim, hidden_dim, bias=bias)
      self.k_proj = Linear(hidden_dim, hidden_dim, bias=bias)
      self.v_proj = Linear(hidden_dim, hidden_dim, bias=bias)
      self.out_proj = Linear(hidden_dim, hidden_dim, bias=bias)

    def forward(self, hidden_states: Tensor, attn_mask: Optional[Tensor] = None):
      if hidden_states.dim() != 3:
        raise ValueError("hidden_states must have shape (batch, sequence, hidden_dim)")
      batch_size, sequence_length, hidden_dim = hidden_states.shape
      if hidden_dim != self.hidden_dim:
        raise ValueError("hidden_states last dimension does not match hidden_dim")

      head_shape = [
        batch_size,
        sequence_length,
        self.num_heads,
        self.head_dim,
      ]
      query = self.q_proj(hidden_states).reshape(head_shape).transpose(1, 2)
      key = self.k_proj(hidden_states).reshape(head_shape).transpose(1, 2)
      value = self.v_proj(hidden_states).reshape(head_shape).transpose(1, 2)

      scores = query @ key.transpose(-1, -2)
      scores = scores / math.sqrt(self.head_dim)
      if attn_mask is not None:
        scores = scores + attn_mask
      attention = scores.softmax(-1)
      context = attention @ value
      context = context.transpose(1, 2).contiguous()
      context = context.reshape([batch_size, sequence_length, self.hidden_dim])
      return self.out_proj(context)

    def extra_repr(self) -> str:
      return (
        f"hidden_dim={self.hidden_dim}, num_heads={self.num_heads}, "
        f"bias={self.q_proj.bias is not None}"
      )


class Conv2d(Module):
    """NCHW 2D convolution with stride=1, same padding and groups=1."""

    def __init__(
      self,
      in_channels: int,
      out_channels: int,
      kernel_size_height,
      kernel_size_width=None,
      bias: bool = True,
    ):
      super().__init__()
      if kernel_size_width is None:
        if isinstance(kernel_size_height, (tuple, list)):
          if len(kernel_size_height) != 2:
            raise ValueError("kernel_size must contain two values")
          kernel_size_height, kernel_size_width = kernel_size_height
        else:
          kernel_size_width = kernel_size_height
      if (
        in_channels <= 0 or out_channels <= 0
        or kernel_size_height <= 0 or kernel_size_width <= 0
      ):
        raise ValueError("channels and kernel sizes must be positive")

      self.in_channels = in_channels
      self.out_channels = out_channels
      self.kernel_size = (kernel_size_height, kernel_size_width)
      self.weight = Parameter(empty([
        out_channels,
        in_channels,
        kernel_size_height,
        kernel_size_width,
      ]))
      if bias:
        self.bias = Parameter(empty([out_channels]))
      else:
        self.register_parameter("bias", None)
      self.reset_parameters()

    def reset_parameters(self) -> None:
      fan_in = (
        self.in_channels
        * self.kernel_size[0]
        * self.kernel_size[1]
      )
      bound = 1 / math.sqrt(fan_in)
      init.uniform_(self.weight, -bound, bound)
      if self.bias is not None:
        init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
      if x.dim() != 4:
        raise ValueError("Conv2d input must have shape (N, C, H, W)")
      batch_size, channels, height, width = x.shape
      if channels != self.in_channels:
        raise ValueError("input channels do not match in_channels")

      kernel_height, kernel_width = self.kernel_size
      padding_top = (kernel_height - 1) // 2
      padding_left = (kernel_width - 1) // 2
      columns = x.unfold2d(
        kernel_height,
        kernel_width,
        padding_top,
        padding_left,
        height,
        width,
      )
      flat_weight = self.weight.reshape([
        self.out_channels,
        self.in_channels * kernel_height * kernel_width,
      ])
      output = columns @ flat_weight.transpose(0, 1)
      if self.bias is not None:
        output = output + self.bias
      output = output.transpose(1, 2).contiguous()
      return output.reshape([
        batch_size,
        self.out_channels,
        height,
        width,
      ])

    def extra_repr(self) -> str:
      return (
        f"in_channels={self.in_channels}, "
        f"out_channels={self.out_channels}, "
        f"kernel_size={self.kernel_size}, stride=1, padding='same', "
        f"bias={self.bias is not None}"
      )


# Keep the spelling used by the optional-challenge skeleton.
class Conv2D(Conv2d):
  pass
