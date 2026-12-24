"""
    Implement Various Functions
"""

from typing import List, Union
from . import engine
import math
import threading

from clownpiece.tensor import Tensor, zeros, zeros_like
from clownpiece import tensor_impl as cp
from clownpiece.autograd.autograd import Node, Edge
from clownpiece.autograd.no_grad import is_grad_enabled, no_grad
from clownpiece.utils_ import wrap_tuple


class Context():
    def __init__(self):
        self.saved_tensors = []
        self.versions = []

    def watch(self, *impls):
        self.versions.extend((x, x.version) for x in impls if x is not None)

    def validate(self):
        if any(x.version != version for x, version in self.versions):
            raise RuntimeError("A saved tensor was modified in-place")
        
    def save_for_backward(self, *args) -> None:
        self.watch(*(x._impl for x in args if isinstance(x, Tensor)))
        self.saved_tensors.extend(
            [self.repack_tensor(tensor) for tensor in args if isinstance(tensor, Tensor)]
        )
        
    def get_saved_tensors(self) -> List[Tensor]:
        return self.saved_tensors
    
    @staticmethod
    def repack_tensor(tensor: Tensor):
        # avoid cyclic reference
        if isinstance(tensor, Tensor):
            return Tensor(tensor._impl, requires_grad=tensor.requires_grad)
        else:
            return tensor
    

class Function(Node):
    """
    Base class for all functions.
    """
    ctx: Context
    
    def __init__(self):
        super().__init__()
        self.ctx = None
        
    @staticmethod
    def forward(ctx: Context, *args):
        raise NotImplementedError("Forward method not implemented")

    @staticmethod
    def backward(ctx: Context, *args):
        raise NotImplementedError("Backward method not implemented")    
    
    # run forward pass
    def apply(self, *args, **kwargs):
      if engine.native_enabled and type(self) in _NATIVE and not kwargs:
          return engine.apply(type(self).__name__, args)

      # step 1. initialize self.ctx and populate self.next_edges
      self.ctx = Context()
      self.next_edges = [
          Edge.gradient_edge(input)
          for input in args
          if isinstance(input, Tensor)
      ]
      # 用了列表表示，这里的 args 就是函数的 operand

      # step 2. outputs = self.forward(...) with no_grad
      with no_grad():
      # 这里第一次用 with，no grad 是 context manager 所以可以这样实现局部状态设置
         outputs = self.forward(self.ctx, *args, **kwargs)
         # 为什么这里可以用 kwargs？虽然基类写的是 forward(ctx, *args) 但这只是抽象占位；子类可以定义自己的关键字参数。

      # step 3. set grad_fn for outputs to self
      # output 的其他参数似乎应该让 forward 实现，另外 wrap tuple 也让 forward 他们实现
      outputs = wrap_tuple(outputs)
      self._outputs = [(x.shape, x.dtype, x.device) if isinstance(x, Tensor) else None
                       for x in outputs]
      for output_nr, output in enumerate(outputs):
          if isinstance(output, Tensor) and output.dtype not in ("int32", "int64"):
              output.requires_grad = True
              output.grad_fn = self
              output.output_nr = output_nr

      # step 4. return outputs
      return outputs[0] if len(outputs) == 1 else outputs
    
    def _run_backward(self, args):
        if self.ctx is not None:
            self.ctx.validate()
        if hasattr(self, "_outputs"):
            args = list(args) + [None] * (len(self._outputs) - len(args))
            for i, spec in enumerate(self._outputs):
                if spec is None:
                    continue
                shape, dtype, device = spec
                if args[i] is None:
                    if dtype not in ("int32", "int64"):
                        args[i] = zeros(shape, dtype=dtype, device=device)
                elif args[i].shape != shape or args[i].device != device:
                    raise ValueError(f"Gradient mismatch for {type(self).__name__} output {i}")
        gradients = wrap_tuple(self.run(*args))
        n = len(self.next_edges)
        # Some legacy operations also return None for non-tensor arguments.
        if len(gradients) < n or any(g is not None for g in gradients[n:]):
            raise ValueError(f"{type(self).__name__} backward expected {n} tensor gradients")
        return gradients[:n]

    # run backward pass
    def run(self, *args):
        if not is_grad_enabled():
            return self.backward(self.ctx, *args)
        with no_grad():
            return self.backward(self.ctx, *args)


class AccumulateGrad(Function):
    """
    Accumulate gradient to .grad field
    
    grad_fn for leaf tensors
    """
    def __init__(self, input: Tensor):
      # your implement here
      super().__init__()
      self.input_tensor = input
      if not hasattr(input, "_grad_lock"):
          input._grad_lock = threading.Lock()
      self.lock = input._grad_lock
    
    # this forward should never be called
    @staticmethod
    def forward(ctx: Context):
        return None
    
    def backward(self, ctx: Context, output_grad: Tensor):
        with self.lock:
            if self.input_tensor.grad is None:
                self.input_tensor.grad = output_grad
            else:
                self.input_tensor.grad = (
                    self.input_tensor.grad + output_grad
                )

        return None
          

"""
    Clone Contiguous
"""

class Cast(Function):
    @staticmethod
    def forward(ctx, x, device, dtype, non_blocking):
        ctx.source_type = x.dtype
        ctx.source_device = x.device
        return x.to(device, dtype=dtype, non_blocking=non_blocking)

    @staticmethod
    def backward(ctx, grad):
        return grad.to(ctx.source_device, dtype=ctx.source_type)


class Clone(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor):
        return input.clone()
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        return grad_output

class Contiguous(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor):
        return input.contiguous()
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        return grad_output


class Unfold2D(Function):
    @staticmethod
    def forward(
        ctx: Context,
        input: Tensor,
        kernel_height: int,
        kernel_width: int,
        padding_top: int,
        padding_left: int,
        output_height: int,
        output_width: int,
    ):
        ctx.kernel_height = kernel_height
        ctx.kernel_width = kernel_width
        ctx.padding_top = padding_top
        ctx.padding_left = padding_left
        ctx.input_height = input.shape[2]
        ctx.input_width = input.shape[3]
        ctx.output_height = output_height
        ctx.output_width = output_width
        return input.unfold2d(
            kernel_height,
            kernel_width,
            padding_top,
            padding_left,
            output_height,
            output_width,
        )

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        if (
            ctx.input_height != ctx.output_height
            or ctx.input_width != ctx.output_width
        ):
            raise NotImplementedError(
                "unfold2d backward currently requires same-sized output"
            )
        return grad_output.fold2d(
            ctx.input_height,
            ctx.input_width,
            ctx.kernel_height,
            ctx.kernel_width,
            ctx.padding_top,
            ctx.padding_left,
        )


class Fold2D(Function):
    @staticmethod
    def forward(
        ctx: Context,
        input: Tensor,
        output_height: int,
        output_width: int,
        kernel_height: int,
        kernel_width: int,
        padding_top: int,
        padding_left: int,
    ):
        ctx.output_height = output_height
        ctx.output_width = output_width
        ctx.kernel_height = kernel_height
        ctx.kernel_width = kernel_width
        ctx.padding_top = padding_top
        ctx.padding_left = padding_left
        return input.fold2d(
            output_height,
            output_width,
            kernel_height,
            kernel_width,
            padding_top,
            padding_left,
        )

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        return grad_output.unfold2d(
            ctx.kernel_height,
            ctx.kernel_width,
            ctx.padding_top,
            ctx.padding_left,
            ctx.output_height,
            ctx.output_width,
        )
    
"""
    Subscriptor
"""

class IndexedRead(Function):
    @classmethod
    def dispatch(cls, x, index, dim, mode):
        if not isinstance(index, Tensor):
            raise TypeError("index must be a Tensor")
        # Only the source values participate in autograd. Legacy floating
        # index tensors may carry requires_grad from their constructor.
        if x.requires_grad and is_grad_enabled():
            return cls().apply(x, index._impl, dim, mode)
        return cls.forward(None, x, index._impl, dim, mode)

    @staticmethod
    def forward(ctx, x, index, dim, mode):
        out, ids = cp.indexed_read(x._impl, index, dim, mode)
        if ctx is not None:
            ctx.shape = x.shape
            ctx.ids = ids
            ctx.dtype = x.dtype
            ctx.dim = dim
            ctx.mode = mode
        return Tensor(out, requires_grad=False)

    @staticmethod
    def backward(ctx, grad):
        dx = cp.indexed_backward(grad._impl, ctx.ids, ctx.shape, ctx.dim, ctx.mode)
        return Tensor(dx, dtype=ctx.dtype, requires_grad=False)


class Subscriptor(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, index_or_slice: Union[int, slice, List[int], List[slice]]):
        ctx.input_shape = input.shape
        ctx.index_or_slice = index_or_slice
        return input[index_or_slice]
    # context 其实就是一个留存内容的容器
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        grad_input = zeros(ctx.input_shape, dtype=grad_output.dtype, device=grad_output.device)
        grad_input[ctx.index_or_slice].copy_(grad_output)
        return grad_input, None
    
"""
    Element-wise Binary and Unary Operators
"""

class Neg(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor):
        return -input
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        return -grad_output

# backward method for broadcast
def reduce_broadcast(grad_output: Tensor, input_shape: List[int], output_shape: List[int], end_dim: int = 0) -> Tensor:
  # end_dim argument is for matmul, which only broadcasts dim <= dim() - 2
  input_shape = list(input_shape)
  output_shape = list(output_shape)

  if len(input_shape) > len(output_shape):
      raise ValueError("input shape cannot have more dimensions than output shape")

  padded_dims = len(output_shape) - len(input_shape)
  padded_input_shape = [1] * padded_dims + input_shape
  broadcast_dim_count = len(output_shape) - end_dim

  reduce_dims = [
      dim
      for dim in range(broadcast_dim_count)
      if dim < padded_dims
      or (
          padded_input_shape[dim] == 1
          and output_shape[dim] != 1
      )
  ]

  grad_input = grad_output
  if (grad_output.is_cuda and len(reduce_dims) > 1 and grad_output.is_contiguous()
          and reduce_dims == list(range(len(reduce_dims)))):
      # Reduce all leading broadcast axes in a single pass, with one final
      # conversion from the accumulator to the gradient storage dtype.
      rows = math.prod(output_shape[:len(reduce_dims)])
      cols = math.prod(output_shape[len(reduce_dims):])
      return grad_output.view([rows, cols]).sum(0).reshape(input_shape)
  for dim in reduce_dims:
      grad_input = grad_input.sum(dim, keepdims=True)

  if list(grad_input.shape) != input_shape:
      grad_input = grad_input.reshape(input_shape)

  return grad_input

# binary op forward decorator
def binary_op_forward_wrapper(forward_impl):
  # save input shapes into ctx
  # call forward_impl
  def wrapped_forward(ctx: Context, input1: Tensor, input2: Tensor):
      ctx.input_shapes = [list(input1.shape), list(input2.shape)]
      ctx.needs_grad = (input1.requires_grad, input2.requires_grad)
      ctx.input_specs = ((input1.device, input1.dtype), (input2.device, input2.dtype))
      output = forward_impl(ctx, input1, input2)
      ctx.output_shape = list(output.shape)
      return output

  return wrapped_forward

# binary op backward decorator
def binary_op_backward_wrapper(backward_impl):
  # call backward_impl to get grad_inputs_broadcasted
  # call reduce_broadcast to get grad_inputs
  def wrapped_backward(ctx: Context, grad_output: Tensor):
      grad_inputs = wrap_tuple(backward_impl(ctx, grad_output))
      results = []
      for grad, shape, needed, spec in zip(grad_inputs, ctx.input_shapes, ctx.needs_grad, ctx.input_specs):
          if not needed:
              results.append(None)
              continue
          if shape != ctx.output_shape:
              grad = reduce_broadcast(grad, shape, ctx.output_shape)
          device, dtype = spec
          if grad.device != device or grad.dtype != dtype:
              grad = grad.to(device, dtype=dtype)
          results.append(grad)
      return tuple(results)

  return wrapped_backward

class Add(Function):
    @staticmethod
    @binary_op_forward_wrapper
    def forward(ctx: Context, input1: Tensor, input2: Tensor):
        return input1 + input2
    
    @staticmethod
    @binary_op_backward_wrapper
    def backward(ctx: Context, grad_output: Tensor):
        return grad_output, grad_output
    
class Sub(Function):
    @staticmethod
    @binary_op_forward_wrapper
    def forward(ctx: Context, input1: Tensor, input2: Tensor):
        return input1 - input2
    
    @staticmethod
    @binary_op_backward_wrapper
    def backward(ctx: Context, grad_output: Tensor):
        return grad_output, -grad_output if ctx.needs_grad[1] else None
    
class Mul(Function):
    @staticmethod
    @binary_op_forward_wrapper
    def forward(ctx: Context, input1: Tensor, input2: Tensor):
        ctx.save_for_backward(input1, input2)
        return input1 * input2
    
    @staticmethod
    @binary_op_backward_wrapper
    def backward(ctx, grad_output):
        input1, input2 = ctx.get_saved_tensors()
        return (grad_output * input2 if ctx.needs_grad[0] else None,
                grad_output * input1 if ctx.needs_grad[1] else None)
    
class Div(Function):
    @staticmethod
    @binary_op_forward_wrapper
    def forward(ctx: Context, input1: Tensor, input2: Tensor):
        ctx.save_for_backward(input1, input2)
        return input1 / input2
    
    @staticmethod
    @binary_op_backward_wrapper
    def backward(ctx, grad_output):
        input1, input2 = ctx.get_saved_tensors()
        grad_input1 = grad_output / input2 if ctx.needs_grad[0] else None
        grad_input2 = -grad_output * input1 / input2.pow(2) if ctx.needs_grad[1] else None
        return grad_input1, grad_input2
    
class Sign(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor):
        return input.sign()
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        return zeros_like(grad_output)
    
class Abs(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor):
        ctx.save_for_backward(input)
        return input.abs()
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        input, = ctx.get_saved_tensors()
        return grad_output * input.sign()
    
class Sin(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor):
        ctx.save_for_backward(input)
        return input.sin()
        
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        input, = ctx.get_saved_tensors()
        return grad_output * input.cos()

class Cos(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor):
        ctx.save_for_backward(input)
        return input.cos()
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        input, = ctx.get_saved_tensors()
        return -grad_output * input.sin()

class Tanh(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor):
        output = input.tanh()
        ctx.save_for_backward(output)
        return output
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        output, = ctx.get_saved_tensors()
        if output.is_cuda:
            return Tensor(cp.cuda_tanh_backward(output._impl, grad_output._impl), requires_grad=False)
        return grad_output * (1 - output.pow(2))

class Clamp(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, min_val: float, max_val: float):
        ctx.save_for_backward(input)
        ctx.min_val = min_val
        ctx.max_val = max_val
        return input.clamp(min_val, max_val)
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        input, = ctx.get_saved_tensors()
        in_range = (input > ctx.min_val) * (input < ctx.max_val)
        return grad_output * in_range

class Log(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor):
        ctx.save_for_backward(input)
        return input.log()
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        input, = ctx.get_saved_tensors()
        return grad_output / input

class Exp(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor):
        output = input.exp()
        ctx.save_for_backward(output)
        return output
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        output, = ctx.get_saved_tensors()
        return grad_output * output

class Pow(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, exponent: float): 
        ctx.save_for_backward(input)
        ctx.exponent = exponent
        return input.pow(exponent)
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        input, = ctx.get_saved_tensors()
        return grad_output * ctx.exponent * input.pow(ctx.exponent - 1)
    
class Sqrt(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor):
        output = input.sqrt()
        ctx.save_for_backward(output)
        return output
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        output, = ctx.get_saved_tensors()
        return grad_output / (2 * output)
    
"""
    Matrix Multiplication
"""

class MatMul(Function):
    @staticmethod
    def forward(ctx: Context, input1: Tensor, input2: Tensor):
        ctx.save_for_backward(input1, input2)
        ctx.input1_was_vector = input1.dim() == 1
        ctx.input2_was_vector = input2.dim() == 1
        return input1.matmul(input2)
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        input1, input2 = ctx.get_saved_tensors()

        input1_matrix = (
            input1.unsqueeze(0)
            if ctx.input1_was_vector
            else input1
        )
        input2_matrix = (
            input2.unsqueeze(-1)
            if ctx.input2_was_vector
            else input2
        )

        if ctx.input1_was_vector and ctx.input2_was_vector:
            grad_output_matrix = grad_output.reshape([1, 1])
        elif ctx.input1_was_vector:
            grad_output_matrix = grad_output.unsqueeze(-2)
        elif ctx.input2_was_vector:
            grad_output_matrix = grad_output.unsqueeze(-1)
        else:
            grad_output_matrix = grad_output

        # Shared weights across a batch: reduce over batch and sequence
        # directly in GEMM instead of allocating [batch, in, out].
        if input1.dim() >= 2 and input2.dim() == 2:
            dx = dw = None
            rows = math.prod(input1.shape[:-1])
            if input1.requires_grad:
                dx = grad_output.matmul(input2.transpose(-1, -2))
            if input2.requires_grad:
                x = input1.reshape([rows, input1.shape[-1]])
                dy = grad_output.reshape([rows, input2.shape[-1]])
                # Linear stores [out, in]. Produce its gradient in that
                # physical order so the subsequent transpose is a free view.
                if input2.stride()[0] == 1:
                    dw = dy.transpose(0, 1).matmul(x).transpose(0, 1)
                else:
                    dw = x.transpose(0, 1).matmul(dy)
            return dx, dw

        grad_input1 = grad_input2 = None
        if input1.requires_grad:
            grad_input1 = grad_output_matrix.matmul(input2_matrix.transpose(-1, -2))
            grad_input1 = reduce_broadcast(grad_input1, input1_matrix.shape, grad_input1.shape, end_dim=2)
            if ctx.input1_was_vector:
                grad_input1 = grad_input1.reshape(input1.shape)
        if input2.requires_grad:
            grad_input2 = input1_matrix.transpose(-1, -2).matmul(grad_output_matrix)
            grad_input2 = reduce_broadcast(grad_input2, input2_matrix.shape, grad_input2.shape, end_dim=2)
            if ctx.input2_was_vector:
                grad_input2 = grad_input2.reshape(input2.shape)

        return grad_input1, grad_input2

"""
    Reduction and Normalization Operations
"""

def reduce_forward_wrapper(forward_impl):
    def wrapped_forward(
        ctx: Context,
        input: Tensor,
        dim,
        keepdims: bool = False,
        *args,
        **kwargs,
    ):
        ctx.input_shape = list(input.shape)
        ctx.keepdims = keepdims
        return forward_impl(
            ctx,
            input,
            dim,
            keepdims,
            *args,
            **kwargs,
        )

    return wrapped_forward

class Sum(Function):
    @staticmethod
    @reduce_forward_wrapper
    def forward(ctx: Context, input: Tensor, dim: Union[int, List[int], None], keepdims: bool = False):
        ndim = input.dim()
        if dim is None:
            dims = list(range(ndim))
        elif isinstance(dim, int):
            dims = [dim % ndim]
        elif isinstance(dim, (list, tuple)):
            dims = [value % ndim for value in dim]
        else:
            raise TypeError(
                f"Expected int, list, tuple or None for dim, got {type(dim).__name__}"
            )

        if len(set(dims)) != len(dims):
            raise ValueError("dim contains duplicate dimensions")

        ctx.dims = sorted(dims)
        return input.sum(ctx.dims, keepdims)
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        grad_input = grad_output
        if not ctx.keepdims:
            for dim in ctx.dims:
                grad_input = grad_input.unsqueeze(dim)
        return grad_input.broadcast_to(ctx.input_shape)
    
class Max(Function):
    @staticmethod
    @reduce_forward_wrapper
    def forward(ctx: Context, input: Tensor, dim: int, keepdims: bool = False):
        if not isinstance(dim, int):
            raise TypeError(f"Expected int for dim, got {type(dim).__name__}")

        ctx.dim = dim % input.dim()
        values, indices = input.max(ctx.dim, keepdims)
        ctx.save_for_backward(indices)
        return values, indices
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor, grad_indices: Tensor = None):
        indices, = ctx.get_saved_tensors()
        if not ctx.keepdims:
            grad_output = grad_output.unsqueeze(ctx.dim)
            indices = indices.unsqueeze(ctx.dim)

        if indices.is_cuda:
            return Tensor(cp.cuda_max_backward(ctx.input_shape, ctx.dim, indices._impl, grad_output._impl),
                          requires_grad=False)
        grad_input = zeros(ctx.input_shape, dtype=grad_output.dtype, device=grad_output.device)
        grad_input.scatter_(ctx.dim, indices, grad_output)
        return grad_input
    
class Softmax(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, dim: int):
        s = input.softmax(dim)
        ctx.save_for_backward(s)
        ctx.dim = dim
        return s

    @staticmethod
    def backward(ctx, grad_output):
        s, = ctx.get_saved_tensors()

        if s.is_cuda:
            return Tensor(cp.cuda_softmax_backward(s._impl, grad_output._impl, ctx.dim), requires_grad=False)
        weighted_sum = (grad_output * s).sum(
            ctx.dim,
            keepdims=True,
        )

        return s * (grad_output - weighted_sum)


class Mean(Function):
    @staticmethod
    @reduce_forward_wrapper
    def forward(
        ctx: Context,
        input: Tensor,
        dim: int,
        keepdims: bool = False,
    ):
        if not isinstance(dim, int):
            raise TypeError(f"Expected int for dim, got {type(dim).__name__}")
        ctx.dim = dim % input.dim()
        ctx.reduction_size = input.shape[ctx.dim]
        return input.mean(ctx.dim, keepdims)

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        if not ctx.keepdims:
            grad_output = grad_output.unsqueeze(ctx.dim)
        if grad_output.is_cuda:
            return (grad_output / ctx.reduction_size).broadcast_to(ctx.input_shape)
        return grad_output.broadcast_to(ctx.input_shape) / ctx.reduction_size


class Var(Function):
    @staticmethod
    @reduce_forward_wrapper
    def forward(
        ctx: Context,
        input: Tensor,
        dim: int,
        keepdims: bool = False,
        unbiased: bool = True,
    ):
        if not isinstance(dim, int):
            raise TypeError(f"Expected int for dim, got {type(dim).__name__}")

        ctx.dim = dim % input.dim()
        ctx.unbiased = unbiased
        mean = input.mean(ctx.dim, keepdims=True)
        ctx.save_for_backward(input, mean)
        return input.var(ctx.dim, keepdims, unbiased)

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        input, mean = ctx.get_saved_tensors()
        if not ctx.keepdims:
            grad_output = grad_output.unsqueeze(ctx.dim)

        denominator = input.shape[ctx.dim] - int(ctx.unbiased)
        return (
            grad_output.broadcast_to(ctx.input_shape)
            * 2
            * (input - mean)
            / denominator
        )
    
"""
    Shape Manipulation
"""

class Permute(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, perm: List[int]):
        ndim = input.dim()
        normalized_perm = [dim % ndim for dim in perm]
        if sorted(normalized_perm) != list(range(ndim)):
            raise ValueError("perm must contain every dimension exactly once")

        inverse_perm = [0] * ndim
        for output_dim, input_dim in enumerate(normalized_perm):
            inverse_perm[input_dim] = output_dim
        ctx.inverse_perm = inverse_perm
        return input.permute(normalized_perm)

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        return grad_output.permute(ctx.inverse_perm)
    
class Transpose(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, dim0: int, dim1: int):
        ctx.dim0 = dim0
        ctx.dim1 = dim1
        return input.transpose(dim0, dim1)
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        return grad_output.transpose(ctx.dim0, ctx.dim1)

class Reshape(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, shape: List[int]):
        ctx.input_shape = list(input.shape)
        return input.reshape(shape)
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        return grad_output.reshape(ctx.input_shape)
    
class View(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, shape: List[int]):
        ctx.input_shape = list(input.shape)
        return input.view(shape)
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        return grad_output.reshape(ctx.input_shape)
    
class Narrow(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, dim: int, start: int, length: int):
        ctx.input_shape = input.shape
        ctx.dim = dim
        ctx.start = start
        ctx.length = length
        return input.narrow(dim, start, length)

    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        input_shape = ctx.input_shape
        dim = ctx.dim
        start = ctx.start 
        length = ctx.length
        grad_input = zeros(input_shape, dtype=grad_output.dtype, device=grad_output.device)
        grad_input.narrow(dim, start, length).copy_(grad_output)
        return grad_input

class Chunk(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, chunks: int, dim: int = 0):
        ctx.dim = dim
        return input.chunk(chunks, dim)
        
    @staticmethod
    def backward(ctx: Context, *grad_outputs: Tensor):
        return Tensor.cat(list(grad_outputs), ctx.dim)
    
class Split(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, split: Union[int, List[int]], dim: int = 0):
        ctx.dim = dim
        return input.split(split, dim)

    @staticmethod
    def backward(ctx: Context, *grad_outputs: Tensor):
        return Tensor.cat(list(grad_outputs), ctx.dim)
    
class Stack(Function):
    @staticmethod
    def forward(ctx: Context, *inputs: Tensor, dim: int = 0):
        ctx.dim = dim
        ctx.input_count = len(inputs)
        return Tensor.stack(list(inputs), dim)
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        grad_inputs = grad_output.split([1] * ctx.input_count, ctx.dim)
        return tuple(
            grad_input.squeeze(ctx.dim)
            for grad_input in grad_inputs
        )
    
class Cat(Function):
    @staticmethod
    def forward(ctx: Context, *inputs: Tensor, dim: int = 0):
        normalized_dim = dim % inputs[0].dim()
        ctx.dim = normalized_dim
        ctx.split_sizes = [
            input.shape[normalized_dim]
            for input in inputs
        ]
        return Tensor.cat(list(inputs), normalized_dim)
    
    @staticmethod
    def backward(ctx, grad_output: Tensor):
        return tuple(
            grad_output.split(ctx.split_sizes, ctx.dim)
        )
        
class Squeeze(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, dim: int = 0):
        ctx.input_shape = list(input.shape)
        return input.squeeze(dim)
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):    
        return grad_output.reshape(ctx.input_shape)
    
class Unsqueeze(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, dim: int = 0):
        ctx.input_shape = list(input.shape)
        return input.unsqueeze(dim)
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        return grad_output.reshape(ctx.input_shape)
    
class BroadcastTo(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, shape: List[int]):
        ctx.input_shape = list(input.shape)
        output = input.broadcast_to(shape)
        ctx.output_shape = list(output.shape)
        return output
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        return reduce_broadcast(
            grad_output,
            ctx.input_shape,
            ctx.output_shape,
        )
    
class Broadcast(Function):
    @staticmethod
    def forward(ctx: Context, *inputs: Tensor):
        ctx.input_shapes = [list(input.shape) for input in inputs]
        outputs = Tensor.broadcast(list(inputs))
        ctx.output_shape = list(outputs[0].shape)
        return outputs
    
    @staticmethod
    def backward(ctx: Context, *grad_outputs: Tensor):
        return tuple(
            reduce_broadcast(
                grad_output,
                input_shape,
                ctx.output_shape,
            )
            for grad_output, input_shape in zip(
                grad_outputs,
                ctx.input_shapes,
            )
        )


# Exact types only. User subclasses can override either side of a derivative.
_NATIVE = frozenset((Add, Sub, Mul, Div, Neg, MatMul, Tanh, Exp, Log, Sqrt, Pow,
                     Transpose, View, Reshape, Clone, Contiguous, Squeeze, Unsqueeze,
                     BroadcastTo, Sum, Mean, Softmax, IndexedRead, Cast))
