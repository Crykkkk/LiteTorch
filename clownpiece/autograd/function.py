"""
    Implement Various Functions
"""

from typing import List, Union
import copy
import threading

from clownpiece.tensor import Tensor, zeros, zeros_like
from clownpiece.autograd.autograd import Node, Edge
from clownpiece.autograd.no_grad import no_grad
from clownpiece.utils_ import wrap_tuple


class Context():
    def __init__(self):
        self.saved_tensors = []
        
    def save_for_backward(self, *args) -> None:
        self.saved_tensors.extend(
            [self.repack_tensor(tensor) for tensor in args if isinstance(tensor, Tensor)]
        )
        
    def get_saved_tensors(self) -> List[Tensor]:
        return self.saved_tensors
    
    @staticmethod
    def repack_tensor(tensor: Tensor):
        # avoid cyclic reference
        if isinstance(tensor, Tensor):
            return copy.copy(tensor) # shallow copy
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
      # your implement here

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
      for output_nr, output in enumerate(outputs):
          if isinstance(output, Tensor):
              output.requires_grad = True
              output.grad_fn = self
              output.output_nr = output_nr

      # step 4. return outputs
      return outputs[0] if len(outputs) == 1 else outputs
    
    # run backward pass
    def run(self, *args):
      # your implement here

      # step 1. grad_inputs = self.backward(...) with no_grad
      with no_grad():
         grad_inputs = self.backward(self.ctx, *args)

      # step 2. return grad_inputs
         return grad_inputs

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
    
"""
    Subscriptor
"""

class Subscriptor(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, index_or_slice: Union[int, slice, List[int], List[slice]]):
        ctx.input_shape = input.shape
        ctx.index_or_slice = index_or_slice
        return input[index_or_slice]
    # context 其实就是一个留存内容的容器
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        grad_input = zeros(ctx.input_shape)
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
      return tuple(
          reduce_broadcast(grad_input, input_shape, ctx.output_shape)
          for grad_input, input_shape in zip(grad_inputs, ctx.input_shapes)
      )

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
        return grad_output, -grad_output
    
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
        return grad_output * input2, grad_output * input1
    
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
        grad_input1 = grad_output / input2
        grad_input2 = -grad_output * input1 / input2.pow(2)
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
        pass
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        pass

"""
    Reduction and Normalization Operations
"""

def reduce_forward_wrapper(forward_impl):
    pass

class Sum(Function):
    @staticmethod
    @reduce_forward_wrapper
    def forward(ctx: Context, input: Tensor, dim: Union[int, List[int], None], keepdims: bool = False):
        pass
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        pass
    
class Max(Function):
    @staticmethod
    @reduce_forward_wrapper
    def forward(ctx: Context, input: Tensor, dim: int, keepdims: bool = False):
        pass
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor, grad_indices: Tensor = None):
        pass
    
class Softmax(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, dim: int):
        pass
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        pass
    
"""
    Shape Manipulation
"""

class Permute(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, perm: List[int]):
        pass

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        pass
    
class Transpose(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, dim0: int, dim1: int):
        pass
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        pass

class Reshape(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, shape: List[int]):
        pass
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        pass
    
class View(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, shape: List[int]):
        pass
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        pass
    
class Narrow(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, dim: int, start: int, length: int):
        pass
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        pass
    
class Chunk(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, chunks: int, dim: int = 0):
        pass
        
    @staticmethod
    def backward(ctx: Context, *grad_outputs: Tensor):
        pass
    
class Split(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, split: Union[int, List[int]], dim: int = 0):
        pass

    @staticmethod
    def backward(ctx: Context, *grad_outputs: Tensor):
        pass
    
class Stack(Function):
    @staticmethod
    def forward(ctx: Context, *inputs: Tensor, dim: int = 0):
        pass
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        pass
    
class Cat(Function):
    @staticmethod
    def forward(ctx: Context, *inputs: Tensor, dim: int = 0):
        pass
    
    @staticmethod
    def backward(ctx, grad_output: Tensor):
        pass
        
class Squeeze(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, dim: int = 0):
        pass
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):    
        pass
    
class Unsqueeze(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, dim: int = 0):
        pass
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        pass
    
class BroadcastTo(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, shape: List[int]):
        pass
    
    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        pass
    
class Broadcast(Function):
    @staticmethod
    def forward(ctx: Context, *inputs: Tensor):
        pass
    
    @staticmethod
    def backward(ctx: Context, *grad_outputs: Tensor):
        pass
