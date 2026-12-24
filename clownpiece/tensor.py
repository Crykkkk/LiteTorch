from . import tensor_impl as cp
from .amp import projection_dtype
# from cp import TensorBaseImpl

from typing import TYPE_CHECKING, List, Optional, Union
import copy
import importlib
from contextvars import ContextVar

_graph_capture = ContextVar("graph_capture", default=None)


def _break_capture():
  trace = _graph_capture.get()
  if trace is not None:
    trace.break_graph()


if TYPE_CHECKING:
  from clownpiece.autograd.autograd import Function

"""
  Autograd Utils (avoid circular import only)
"""
def is_grad_enabled():
  from clownpiece.autograd.no_grad import is_grad_enabled
  return is_grad_enabled()

def is_grad_enabled_with_params(*args):
  if not is_grad_enabled():
    return False
  flatten_args = []
  for arg in args:
    if isinstance(arg, (list, tuple)):
      flatten_args.extend(arg)
    else:
      flatten_args.append(arg)
  
  return any(tensor.requires_grad for tensor in flatten_args if isinstance(tensor, Tensor))


def scalar_to_tensorbase(function):
  def wrapped_function(*args, **kwargs):
    new_args = []
    for arg in args:
      if isinstance(arg, (int, float)):
        new_args.append(TensorBase(arg, requires_grad=False))
      else:
        new_args.append(arg)
    return function(*new_args, **kwargs)
  return wrapped_function

def tensor_base_op(impl_method_name):
  """
  Decorator for TensorBase operations that follow the pattern:
  return self.__class__(self._impl.method_name(*args))
  """
  def decorator(func):
    def wrapper(self, *args, **kwargs):
      impl_method = getattr(self._impl, impl_method_name)
      result_impl = impl_method(*args, **kwargs)
      return self.__class__(result_impl)
    return wrapper
  return decorator

def tensor_base_binary_op(impl_method_name, reverse=False):
  """
  Decorator for TensorBase binary operations that support both TensorBase and scalar types.
  @param impl_method_name: The name of the method on the _impl object
  @param reverse: If True, this is a reverse operation (e.g., __radd__)
  """
  def decorator(func):
    def wrapper(self, other):
      if isinstance(other, TensorBase):
        if reverse:
          result_impl = getattr(other._impl, impl_method_name)(self._impl)
        else:
          result_impl = getattr(self._impl, impl_method_name)(other._impl)
        return self.__class__(result_impl)
      elif isinstance(other, (int, float)):
        if reverse:
          # For reverse operations with scalars, use the reverse method if available
          reverse_method_name = impl_method_name.replace('__', '__r', 1) if '__' in impl_method_name else f'__r{impl_method_name}__'
          if hasattr(self._impl, reverse_method_name):
            result_impl = getattr(self._impl, reverse_method_name)(other)
          else:
            # Fallback to regular method (some operations are commutative)
            result_impl = getattr(self._impl, impl_method_name)(other)
        else:
          result_impl = getattr(self._impl, impl_method_name)(other)
        return self.__class__(result_impl)
      else:
        raise TypeError(f"Expected TensorBase, int or float, got {type(other).__name__}")
    return wrapper
  return decorator

def tensor_base_comparison_op(impl_method_name):
  """
  Decorator for TensorBase comparison operations.
  """
  def decorator(func):
    def wrapper(self, value):
      if isinstance(value, TensorBase):
        result_impl = getattr(self._impl, impl_method_name)(value._impl)
        return self.__class__(result_impl)
      elif isinstance(value, (int, float)):
        result_impl = getattr(self._impl, impl_method_name)(value)
        return self.__class__(result_impl)
      else:
        raise TypeError(f"Expected TensorBase, int or float, got {type(value).__name__}")
    return wrapper
  return decorator

"""
  Tensor Base Class
"""

class TensorBase:
  def __init__(self, array=None, requires_grad=None):
    if isinstance(array, TensorBase):
      self._impl = array._impl
    elif isinstance(array, cp.TensorBaseImpl):
      self._impl = array
    elif array is not None:
      self._impl = cp.TensorBaseImpl(array)
    else:
      self._impl = cp.TensorBaseImpl()
      
  @classmethod
  def randn(cls, shape, **kwargs):
    impl = cp.typed_randn(shape, kwargs.pop("dtype", None) or "float32",
                          kwargs.pop("device", None) or "cpu")
    return cls(impl, **kwargs)

  @classmethod
  def randn_like(cls, tensor, **kwargs):
    kwargs.setdefault("device", tensor.device)
    kwargs.setdefault("dtype", tensor.dtype)
    return cls.randn(tensor.shape, **kwargs)

  @classmethod
  def ones(cls, shape, **kwargs):
    impl = cp.typed_full(shape, 1.0, kwargs.pop("dtype", None) or "float32",
                          kwargs.pop("device", None) or "cpu")
    return cls(impl, **kwargs)
  
  @classmethod
  def ones_like(cls, tensor, **kwargs):
    kwargs.setdefault("device", tensor.device)
    kwargs.setdefault("dtype", tensor.dtype)
    return cls.ones(tensor.shape, **kwargs)
  
  @classmethod
  def zeros(cls, shape, **kwargs):
    impl = cp.typed_full(shape, 0.0, kwargs.pop("dtype", None) or "float32",
                          kwargs.pop("device", None) or "cpu")
    return cls(impl, **kwargs)
  
  @classmethod
  def zeros_like(cls, tensor, **kwargs):
    kwargs.setdefault("device", tensor.device)
    kwargs.setdefault("dtype", tensor.dtype)
    return cls.zeros(tensor.shape, **kwargs)
  
  @classmethod
  def empty(cls, shape, **kwargs):
    impl = cp.typed_empty(shape, kwargs.pop("dtype", None) or "float32", kwargs.pop("device", None) or "cpu")
    return cls(impl, **kwargs)
  
  @classmethod
  def empty_like(cls, tensor, **kwargs):
    kwargs.setdefault("device", tensor.device)
    kwargs.setdefault("dtype", tensor.dtype)
    return cls.empty(tensor.shape, **kwargs)
  
  @classmethod
  def stack(cls, inputs: List["TensorBase"], dim=0, **kwargs):
    if not isinstance(inputs, (list, tuple)):
      raise TypeError(f"Expected list or tuple, got {type(inputs).__name__}")
    if not all(isinstance(t, TensorBase) for t in inputs):
      raise TypeError("All inputs must be instances of TensorBase")
    impl = cp.TensorBaseImpl.stack([t._impl for t in inputs], dim)
    return cls(impl, **kwargs)
  
  @classmethod
  def cat(cls, inputs: List["TensorBase"], dim=0, **kwargs):
    if not isinstance(inputs, (list, tuple)):
      raise TypeError(f"Expected list or tuple, got {type(inputs).__name__}")
    if not all(isinstance(t, TensorBase) for t in inputs):
      raise TypeError("All inputs must be instances of TensorBase")
    impl = cp.TensorBaseImpl.cat([t._impl for t in inputs], dim)
    return cls(impl, **kwargs)
  
  @classmethod
  def broadcast(cls, *inputs: "TensorBase"):
    if len(inputs) == 1 and isinstance(inputs[0], (list, tuple)):
      inputs = tuple(inputs[0])
    if not all(isinstance(t, TensorBase) for t in inputs):
      raise TypeError("All inputs must be instances of TensorBase")
    impls = cp.TensorBaseImpl.broadcast([t._impl for t in inputs])
    return [cls(impl) for impl in impls]
  

  @property
  def shape(self):
    return self._impl.shape
      
  def reshape(self, new_shape):
    reshaped_impl = self._impl.reshape(new_shape)
    return self.__class__(reshaped_impl)

  def __getitem__(self, idx):
    try:
      item = self._impl[idx]
    except RuntimeError:
      raise IndexError("index out of range")
    if isinstance(item, cp.TensorBaseImpl):
      return self.__class__(item)
    return item

  def __setitem__(self, idx, value):
    _break_capture()
    if isinstance(value, TensorBase):
      self._impl[idx] = value._impl
    else:
      self._impl[idx] = value
  
  def item(self):
    _break_capture()
    return self._impl.item()

  def __len__(self):
      return cp.numel(self._impl)
  def clone(self):
    return type(self)(self._impl.clone())
  
  def __repr__(self):
    _break_capture()
    return f"{self._impl}"

  def tolist(self):
    _break_capture()
    return self._impl.tolist()
  

  """
    Part1
  """
  def is_contiguous(self): return self._impl.is_contiguous()

  @tensor_base_op('contiguous')
  def contiguous(self): pass

  @tensor_base_op('unfold2d')
  def unfold2d(
    self,
    kernel_height,
    kernel_width,
    padding_top,
    padding_left,
    output_height,
    output_width,
  ): pass

  @tensor_base_op('fold2d')
  def fold2d(
    self,
    output_height,
    output_width,
    kernel_height,
    kernel_width,
    padding_top,
    padding_left,
  ): pass

  @tensor_base_op('transpose')
  def transpose(self, dim0=-1, dim1=-2): pass
  
  def add_(self, other, *, alpha=1.0):
    """Update in place without recording a gradient. Both shapes must match."""
    _break_capture()
    if is_grad_enabled() and (self.requires_grad or other.requires_grad):
      raise RuntimeError("Use no_grad for in-place updates")
    self._impl.add_(other._impl, alpha)
    return self

  def copy_(self, other):
    _break_capture()
    if isinstance(other, TensorBase):
      self._impl.copy_(other._impl)
    else:
      raise TypeError(f"Expected TensorBase, got {type(other).__name__}")
    
  """
    Part2
  """
  
  @tensor_base_op('__neg__')
  def __neg__(self): pass
  
  @tensor_base_op('sign')
  def sign(self): pass
  
  @tensor_base_op('abs')
  def abs(self): pass
  
  @tensor_base_op('sin')
  def sin(self): pass
  
  @tensor_base_op('cos')
  def cos(self): pass
  
  @tensor_base_op('tanh')
  def tanh(self): pass
  
  @tensor_base_op('log')
  def log(self): pass
  
  @tensor_base_op('exp')
  def exp(self): pass
  
  @tensor_base_op('sqrt')
  def sqrt(self): pass
  
  @tensor_base_op('clamp')
  def clamp(self, min_val, max_val): pass
  
  def pow(self, exponent):
    if isinstance(exponent, TensorBase):
      exponent = exponent._impl
    elif not isinstance(exponent, (int, float)):
      raise TypeError(f"Expected int, float or TensorBase, got {type(exponent).__name__}")
    powered_impl = self._impl.pow(exponent)
    return self.__class__(powered_impl)



  @tensor_base_binary_op('__add__')
  def __add__(self, other): pass
  
  @tensor_base_binary_op('__add__', reverse=True)
  def __radd__(self, other): pass
  
  @tensor_base_binary_op('__sub__')
  def __sub__(self, other): pass
  
  @tensor_base_binary_op('__sub__', reverse=True)
  def __rsub__(self, other): pass
  
  @tensor_base_binary_op('__mul__')
  def __mul__(self, other): pass
  
  @tensor_base_binary_op('__mul__', reverse=True)
  def __rmul__(self, other): pass
  
  @tensor_base_binary_op('__truediv__')
  def __truediv__(self, other): pass
  
  @tensor_base_binary_op('__truediv__', reverse=True)
  def __rtruediv__(self, other): pass
    
  @tensor_base_comparison_op('__gt__')
  def __gt__(self, value): pass
  
  @tensor_base_comparison_op('__lt__')
  def __lt__(self, value): pass
  
  @tensor_base_comparison_op('__ge__')
  def __ge__(self, value): pass
  
  @tensor_base_comparison_op('__le__')
  def __le__(self, value): pass
  
  @tensor_base_comparison_op('__eq__')
  def __eq__(self, value): pass
  
  @tensor_base_comparison_op('__ne__')
  def __ne__(self, value): pass
  
  """
    Part3
  """
  def sum(self, dim=None, keepdims=False):
    if isinstance(dim, int):
      summed_impl = self._impl.sum(dim, keepdims)
      return self.__class__(summed_impl)
    elif isinstance(dim, (list, tuple)):
      if not dim:
        return self.clone()
      result = self
      dim = [d + self.dim() if d < 0 else d for d in dim]
      if len(set(dim)) != len(dim) or any(d < 0 or d >= self.dim() for d in dim):
        raise ValueError("Invalid reduction dimensions")
      if len(dim) == self.dim() and self._impl.device != "cpu" and self.is_contiguous():
        flat = self._impl.view([len(self)])
        result = flat.sum(0, False)
        if keepdims:
          result = result.view([1] * self.dim())
        return self.__class__(result)
      dim.sort(reverse=True)
      for d in dim:
        result = result.sum(d, keepdims=keepdims)
      return result
    elif dim is None:
      dim = list(range(self.dim()))
      return self.sum(dim, keepdims=keepdims)
    else :
      raise TypeError(f"Expected int or list/tuple of single int, got {type(dim).__name__}")
      
  """
    Part4
  """
  def matmul(self, other):
    if not isinstance(other, TensorBase): raise TypeError(f"Expected TensorBase, got {type(other).__name__}")
    matmul_impl = self._impl.matmul(other._impl)
    return self.__class__(matmul_impl)
  def dim(self): return len(self.shape)
  
  def squeeze(self, dim=0):
    squeezed_impl = cp.squeeze(self._impl, dim)
    return self.__class__(squeezed_impl)
  def unsqueeze(self, dim=0):
    unsqueezed_impl = cp.unsqueeze(self._impl, dim)
    return self.__class__(unsqueezed_impl)
  
  """
    Part5
  """
  def max(self, dim=None, keepdims=False):
    if isinstance(dim, int):
      pass
    elif isinstance(dim, (list, tuple)):
      if len(dim) == 1:
        dim = dim[0]
      else:
        raise TypeError(f"Expected int or list/tuple of single int, got {type(dim).__name__}")
    elif dim is None:
      dim = -1
    else :
      raise TypeError(f"Expected int or list/tuple of single int, got {type(dim).__name__}")
      
    max_impl, indices_impl = self._impl.max(dim, keepdims)
    return self.__class__(max_impl), self.__class__(indices_impl)
  
  def softmax(self, dim=-1):
    if isinstance(dim, int):
      pass
    elif isinstance(dim, (list, tuple)):
      if len(dim) == 1:
        dim = dim[0]
      else:
        raise TypeError(f"Expected int or list/tuple of single int, got {type(dim).__name__}")
    elif dim is None:
      dim = -1
    else :
      raise TypeError(f"Expected int or list/tuple of single int, got {type(dim).__name__}")
      
    softmax_impl = self._impl.softmax(dim)
    return self.__class__(softmax_impl)
  
  def scatter_(self, dim, index, src):
    _break_capture()
    self._impl.scatter_(dim, index._impl, src._impl)
    return self
    
  def broadcast_to(self, shape):
    if not isinstance(shape, (list, tuple)):
      raise TypeError(f"Expected list or tuple, got {type(shape).__name__}")
    broadcasted_impl = cp.broadcast_to(self._impl, shape)
    return self.__class__(broadcasted_impl)


  """
    Part6
  """
  def permute(self, perm: List[int]):
    if not isinstance(perm, (list, tuple)):
      raise TypeError(f"Expected list or tuple, got {type(perm).__name__}")
    permuted_impl = cp.permute(self._impl, perm)
    return self.__class__(permuted_impl)
  
  def transpose(self, dim0=-1, dim1=-2):
    if not isinstance(dim0, int) or not isinstance(dim1, int):
      raise TypeError(f"Expected int for dim0 and dim1, got {type(dim0).__name__} and {type(dim1).__name__}")
    transposed_impl = self._impl.transpose(dim0, dim1)
    return self.__class__(transposed_impl)
  
  def view(self, shape: List[int]):
    if not isinstance(shape, (list, tuple)):
      raise TypeError(f"Expected list or tuple, got {type(shape).__name__}")
    viewed_impl = self._impl.view(shape)
    return self.__class__(viewed_impl)
  
  def narrow(self, dim: int, start: int, length: int):
    if not isinstance(dim, int) or not isinstance(start, int) or not isinstance(length, int):
      raise TypeError(f"Expected int for dim, start and length, got {type(dim).__name__}, {type(start).__name__} and {type(length).__name__}")
    narrowed_impl = cp.narrow(self._impl, dim, start, length)
    return self.__class__(narrowed_impl)
  
  def chunk(self, chunks: int, dim: int = 0):
    if not isinstance(chunks, int) or not isinstance(dim, int):
      raise TypeError(f"Expected int for chunks and dim, got {type(chunks).__name__} and {type(dim).__name__}")
    chunked_impls = cp.chunk(self._impl, chunks, dim)
    return [self.__class__(impl) for impl in chunked_impls]
  
  def split(self, split: Union[int, List[int]], dim: int = 0):
    if not isinstance(dim, int):
      raise TypeError(f"Expected int for dim, got {type(dim).__name__}")
    split_impls = cp.split(self._impl, split, dim)
    return [self.__class__(impl) for impl in split_impls]  

  def mean(self, dim: int, keepdims: bool = False):
    if not isinstance(dim, int):
      raise TypeError(f"Expected int for dim, got {type(dim).__name__}")
    mean_impl = self._impl.mean(dim, keepdims)
    return self.__class__(mean_impl)
  
  def var(self, dim: int, keepdims: bool = False, unbiased: bool = True):
    if not isinstance(dim, int):
      raise TypeError(f"Expected int for dim, got {type(dim).__name__}")
    var_impl = self._impl.var(dim, keepdims, unbiased)
    return self.__class__(var_impl)
  

"""
  Utils for Binding
"""

"""
  Wrap scalar args to singleton Tensor (requires_grad = False)
"""
def scalar_to_tensor(function):
  def wrapped_function(*args, **kwargs):
    new_args = []
    for arg in args:
      if isinstance(arg, (int, float)):
        new_args.append(Tensor(arg, requires_grad=False))
      else:
        new_args.append(arg)
    return function(*new_args, **kwargs)
  return wrapped_function
  
"""
  Wrap around a Tensor operator that traces gradient.
  @arg: op_name: the name of the TensorBase method to call.
  @arg: Function_name: the name of the Function class to use for autograd.
"""
def tensor_op(op_name, Function_name):
  def decorator(function):
    def wrapped_function(*args, **kwargs):
      trace = _graph_capture.get()
      if trace is not None:
        return trace.call(op_name, invoke, args, kwargs)
      return invoke(*args, **kwargs)

    def invoke(*args, **kwargs):
      if not is_grad_enabled_with_params(*args):
        op = getattr(TensorBase, op_name)
        raw_results = op(*args, **kwargs)
        
        def TensorBase2Tensor(x):
          if type(x) is Tensor and not x.requires_grad:
            return x
          return Tensor(x, requires_grad=False) if isinstance(x, TensorBase) else x
        
        if isinstance(raw_results, (list, tuple)):
          return tuple(TensorBase2Tensor(x) for x in raw_results)
        else:
          return TensorBase2Tensor(raw_results)
      
      module = importlib.import_module("clownpiece.autograd.function")
      FunctionClass = getattr(module, Function_name)

      return function(*args, **kwargs, FunctionClass=FunctionClass)
    
    return wrapped_function
  return decorator  

"""
  Tensor Class 
"""

class Tensor(TensorBase):
  # if grad tracing should be enabled for this tensor
  requires_grad: bool

  # grad of the Tensor, possibly None
  grad: Optional["Tensor"] 
  
  # function instance that produces the Tensor, possibly None
  grad_fn: Optional["Function"] 
  # this tensor is the i-th output of grad_fn's forward. In the backward graph, it becomes input_nr of the edge.  
  output_nr: int

  def __init__(self, data, requires_grad=None, *, device=None, dtype=None):
    if dtype in ("int32", "int64") and isinstance(data, (int, list)):
      data = cp.index_tensor(data, dtype)
    super().__init__(data)
    if dtype is not None and dtype != self._impl.dtype:
      self._impl = self._impl.cast(dtype)
    if device is not None and device != self._impl.device:
      self._impl = self._impl.to(device)
    self.grad_fn = None
    self.grad = None
    self.output_nr = 0
    self.requires_grad_(requires_grad)

  # set requires_grad based on is_grad_enabled.
  # ! you must implement this method: grader lib uses this function
  def requires_grad_(self, requires_grad: bool = None):
    if requires_grad is False:
      self.requires_grad = False
      return self
    integer = self.dtype in ("int32", "int64")
    if requires_grad is None:
      requires_grad = is_grad_enabled() and not integer
    if integer and requires_grad:
      raise TypeError("Only floating-point tensors can require gradients")
    self.requires_grad = requires_grad
    return self

  @property
  def dtype(self):
    return self._impl.dtype

  @property
  def device(self):
    return self._impl.device

  @property
  def nbytes(self):
    return self._impl.nbytes

  def numpy(self):
    """Copy logical values to a CPU ndarray. BF16 values expand to FP32."""
    _break_capture()
    return self._impl.numpy()

  def stride(self):
    return tuple(self._impl.stride)

  def storage_offset(self):
    return self._impl.storage_offset

  @property
  def is_cuda(self):
    return self.device.startswith("cuda:")

  def to(self, device=None, *, dtype=None, non_blocking=False):
    trace = _graph_capture.get()
    if trace is not None:
      return trace.call("to", Tensor._to, (self, device), dict(dtype=dtype, non_blocking=non_blocking))
    return self._to(device, dtype=dtype, non_blocking=non_blocking)

  def _to(self, device=None, *, dtype=None, non_blocking=False):
    if device in ("float32", "float16", "bfloat16", "int32", "int64") and dtype is None:
      dtype, device = device, None
    device = self.device if device is None else device
    if device == "cuda":
      device = "cuda:0"
    dtype = self.dtype if dtype is None else dtype
    if device == self.device and dtype == self.dtype:
      return self
    if self.requires_grad and is_grad_enabled() and dtype not in ("int32", "int64"):
      from .autograd.function import Cast
      return Cast().apply(self, device, dtype, non_blocking)
    impl = self._impl
    # Convert on the GPU side when crossing the host boundary.
    if device == "cpu" and dtype != self.dtype:
      impl = impl.cast(dtype)
    if device != self.device:
      impl = impl.to(device, non_blocking)
    if dtype != impl.dtype:
      impl = impl.cast(dtype)
    return Tensor(impl, requires_grad=False)

  def cpu(self):
    return self.to("cpu")

  def cuda(self, device=0, *, non_blocking=False):
    device = f"cuda:{device}" if isinstance(device, int) else device
    return self.to(device, non_blocking=non_blocking)

  """
    Other
  """
  def backward(self, grad: Optional["Tensor"]=None, *, retain_graph=True):
    from clownpiece.autograd.autograd import backward
    backward(self, grad, retain_graph=retain_graph)
      
  # def requires_grad_(self, requires_grad:bool=None):
  #   if requires_grad is None:
  #     requires_grad = is_grad_enabled()
  #   self.requires_grad = requires_grad 
  
  # def tolist(self):
  #   return super().tolist()

      
  # """
  #   Operator Binding for Autograd
  # """
  
  # """
  #   Part 1
  # """
  @tensor_op('clone', 'Clone')
  def clone(self, FunctionClass=None)->"Tensor":
    return FunctionClass().apply(self)
  # 这部分就实现了两个分支

  
  @tensor_op('contiguous', 'Contiguous')
  def contiguous(self, FunctionClass=None)->"Tensor":
    return FunctionClass().apply(self)

  @tensor_op('unfold2d', 'Unfold2D')
  def unfold2d(
    self,
    kernel_height: int,
    kernel_width: int,
    padding_top: int,
    padding_left: int,
    output_height: int,
    output_width: int,
    FunctionClass=None,
  ) -> "Tensor":
    return FunctionClass().apply(
      self,
      kernel_height,
      kernel_width,
      padding_top,
      padding_left,
      output_height,
      output_width,
    )

  @tensor_op('fold2d', 'Fold2D')
  def fold2d(
    self,
    output_height: int,
    output_width: int,
    kernel_height: int,
    kernel_width: int,
    padding_top: int,
    padding_left: int,
    FunctionClass=None,
  ) -> "Tensor":
    return FunctionClass().apply(
      self,
      output_height,
      output_width,
      kernel_height,
      kernel_width,
      padding_top,
      padding_left,
    )

  def gather(self, dim, index):
    """Select one value per index, preserving the index shape."""
    from .autograd.function import IndexedRead
    return IndexedRead.dispatch(self, index, dim, cp.IndexMode.Gather)

  @tensor_op('__getitem__', 'Subscriptor')
  def __getitem__(self, index, FunctionClass=None)->"Tensor":
    return FunctionClass().apply(self, index)
    
  # """
  #   Part 2
  # """
  @tensor_op('__neg__', 'Neg')
  def __neg__(self, FunctionClass=None)->"Tensor":
    return FunctionClass().apply(self)
  
  @tensor_op('sign', 'Sign')
  def sign(self, FunctionClass=None)->"Tensor":
    return FunctionClass().apply(self)
  
  @tensor_op('abs', 'Abs')
  def abs(self, FunctionClass=None)->"Tensor":
    return FunctionClass().apply(self) 
  
  @tensor_op('sin', 'Sin')
  def sin(self, FunctionClass=None)->"Tensor":
    return FunctionClass().apply(self)
  
  @tensor_op('cos', 'Cos')
  def cos(self, FunctionClass=None)->"Tensor":
    return FunctionClass().apply(self)
  
  @tensor_op('tanh', 'Tanh')
  def tanh(self, FunctionClass=None)->"Tensor":
    return FunctionClass().apply(self)
  
  @tensor_op('clamp', 'Clamp')
  def clamp(self, min_val, max_val, FunctionClass=None)->"Tensor":
    return FunctionClass().apply(self, min_val, max_val)


  @tensor_op('log', 'Log')
  def log(self, FunctionClass=None)->"Tensor":
    return FunctionClass().apply(self)
  
  @tensor_op('exp', 'Exp')
  def exp(self, FunctionClass=None)->"Tensor":
    return FunctionClass().apply(self)
  
  @tensor_op('pow', 'Pow')
  def pow(self, exponent, FunctionClass=None)->"Tensor":
    return FunctionClass().apply(self, exponent)

  @tensor_op('sqrt', 'Sqrt')
  def sqrt(self, FunctionClass=None)->"Tensor":
    return FunctionClass().apply(self)
  
  # """
  #   Part 3
  # """
  
  @tensor_op('__add__', 'Add')
  @scalar_to_tensor
  def __add__(self, other, FunctionClass=None)->"Tensor":
    return FunctionClass().apply(self, other)
  
  @tensor_op('__radd__', 'Add')
  @scalar_to_tensor
  def __radd__(self, other, FunctionClass=None)->"Tensor":
    return FunctionClass().apply(other, self)

  @tensor_op('__sub__', 'Sub')
  @scalar_to_tensor
  def __sub__(self, other, FunctionClass=None)->"Tensor":
    return FunctionClass().apply(self, other)
  
  @tensor_op('__rsub__', 'Sub')
  @scalar_to_tensor
  def __rsub__(self, other, FunctionClass=None)->"Tensor":
    return FunctionClass().apply(other, self)
  
  @tensor_op('__mul__', 'Mul')
  @scalar_to_tensor
  def __mul__(self, other, FunctionClass=None)->"Tensor":
    return FunctionClass().apply(self, other)
    
  @tensor_op('__rmul__', 'Mul')
  @scalar_to_tensor
  def __rmul__(self, other, FunctionClass=None)->"Tensor":
    return FunctionClass().apply(other, self)

  @tensor_op('__truediv__', 'Div')
  @scalar_to_tensor
  def __truediv__(self, other, FunctionClass=None)->"Tensor":
    return FunctionClass().apply(self, other)
  
  @tensor_op('__rtruediv__', 'Div')
  @scalar_to_tensor
  def __rtruediv__(self, other, FunctionClass=None)->"Tensor":
    return FunctionClass().apply(other, self)
  
  # """
  # Part 4
  # """
  def matmul(self, other):
    if not isinstance(other, Tensor):
      raise TypeError(f"Expected Tensor, got {type(other).__name__}")
    dtype = projection_dtype()
    if (dtype and self.is_cuda and other.is_cuda and
        self.dtype not in ("int32", "int64") and other.dtype not in ("int32", "int64")):
      return self.to(dtype=dtype)._matmul(other.to(dtype=dtype))
    return self._matmul(other)

  @tensor_op('matmul', 'MatMul')
  def _matmul(self, other, FunctionClass=None):
    return FunctionClass().apply(self, other)

  def __matmul__(self, other)->"Tensor":    
    return self.matmul(other)
  
  def __rmatmul__(self, other)->"Tensor":
    if not isinstance(other, Tensor):
      raise TypeError(f"Expected Tensor, got {type(other).__name__}")
    return other.matmul(self)
  
  # """
  # Part 5
  # """
  @tensor_op('sum', 'Sum')
  def sum(self, dim=None, keepdims=False, FunctionClass=None)->"Tensor":
    return FunctionClass().apply(self, dim, keepdims)
  
  @tensor_op('max', 'Max')
  def max(self, dim=-1, keepdims=False, FunctionClass=None)->"Tensor":
    return FunctionClass().apply(self, dim, keepdims)
  
  @tensor_op('softmax', 'Softmax')
  def softmax(self, dim=-1, FunctionClass=None)->"Tensor":
    return FunctionClass().apply(self, dim)
  
  # """
  # Part 6
  # """
  
  @tensor_op('permute', 'Permute')
  def permute(self, perm: List[int], FunctionClass=None) -> "Tensor":
      return FunctionClass().apply(self, perm)

  @tensor_op('transpose', 'Transpose')
  def transpose(self, dim0: int, dim1: int, FunctionClass=None) -> "Tensor":
      return FunctionClass().apply(self, dim0, dim1)

  @tensor_op('reshape', 'Reshape')
  def reshape(self, shape: List[int], FunctionClass=None) -> "Tensor":
      if isinstance(shape, int):
        shape = [shape]
      elif isinstance(shape, tuple):
        shape = list(shape)
      elif not isinstance(shape, list):
        raise TypeError(f"Expected list, tuple or int for shape, got {type(shape).__name__}")
      return FunctionClass().apply(self, shape)

  @tensor_op('view', 'View')
  def view(self, shape: List[int], FunctionClass=None) -> "Tensor":
      return FunctionClass().apply(self, shape)

  @tensor_op('narrow', 'Narrow')
  def narrow(self, dim: int, start: int, length: int, FunctionClass=None) -> "Tensor":
      return FunctionClass().apply(self, dim, start, length)

  @tensor_op('chunk', 'Chunk')
  def chunk(self, chunks: int, dim: int = 0, FunctionClass=None) -> List["Tensor"]:
      return FunctionClass().apply(self, chunks, dim)

  @tensor_op('split', 'Split')
  def split(self, split: Union[int, List[int]], dim: int = 0, FunctionClass=None) -> List["Tensor"]:
      return FunctionClass().apply(self, split, dim)

  @tensor_op('stack', 'Stack')
  def stack(inputs: List["Tensor"], dim: int = 0, FunctionClass=None) -> "Tensor":
      return FunctionClass().apply(*inputs, dim=dim)

  @tensor_op('cat', 'Cat')
  def cat(inputs: List["Tensor"], dim: int = 0, FunctionClass=None) -> "Tensor":
      return FunctionClass().apply(*inputs, dim=dim)

  @tensor_op('squeeze', 'Squeeze')
  def squeeze(self, dim: int = 0, FunctionClass=None) -> "Tensor":
      return FunctionClass().apply(self, dim)

  @tensor_op('unsqueeze', 'Unsqueeze')
  def unsqueeze(self, dim: int = 0, FunctionClass=None) -> "Tensor":
      return FunctionClass().apply(self, dim)

  @tensor_op('broadcast_to', 'BroadcastTo')
  def broadcast_to(self, shape: List[int], FunctionClass=None) -> "Tensor":
      return FunctionClass().apply(self, shape)

  @tensor_op('broadcast', 'Broadcast')
  def broadcast(inputs: List["Tensor"], FunctionClass=None) -> "Tensor":
      return FunctionClass().apply(*inputs)
  
  
    
  @tensor_op('mean', 'Mean')
  def mean(self, dim: int, keepdims: bool = False, FunctionClass=None) -> "Tensor":
      return FunctionClass().apply(self, dim, keepdims)
    
  @tensor_op('var', 'Var')
  def var(self, dim: int, keepdims: bool = False, unbiased: bool = True, FunctionClass=None) -> "Tensor":
      return FunctionClass().apply(self, dim, keepdims, unbiased)
      
  """
  STR
  """
  
  def __repr__(self):    
    grad_fn_name = self.grad_fn.__class__.__name__ if self.grad_fn else None
    return f"({super().__repr__()}, requires_grad={self.requires_grad}, grad_fn={grad_fn_name})"
  
def gather(input: Tensor, dim: int, index: Tensor) -> Tensor:
  return input.gather(dim, index)


def stack(inputs: List[Tensor], dim: int = 0) -> Tensor:
  return Tensor.stack(inputs, dim)

def cat(inputs: List[Tensor], dim: int = 0) -> Tensor:
  return Tensor.cat(inputs, dim)

def broadcast(inputs: List[Tensor]) -> Tensor:
  return Tensor.broadcast(inputs)

# """
#   Constructors
# """
  
def empty(shape, requires_grad=False, *, device="cpu", dtype="float32"):
  return Tensor.empty(shape, requires_grad=requires_grad, device=device, dtype=dtype)


def empty_like(tensor, requires_grad=False, *, device=None, dtype=None):
  return empty(tensor.shape, requires_grad, device=device or tensor.device, dtype=dtype or tensor.dtype)


def zeros(shape, requires_grad=False, *, device="cpu", dtype="float32"):
  return Tensor.zeros(shape, requires_grad=requires_grad, device=device, dtype=dtype)


def zeros_like(tensor, requires_grad=False, *, device=None, dtype=None):
  return zeros(tensor.shape, requires_grad, device=device or tensor.device, dtype=dtype or tensor.dtype)


def ones(shape, requires_grad=False, *, device="cpu", dtype="float32"):
  return Tensor.ones(shape, requires_grad=requires_grad, device=device, dtype=dtype)


def ones_like(tensor, requires_grad=False, *, device=None, dtype=None):
  return ones(tensor.shape, requires_grad, device=device or tensor.device, dtype=dtype or tensor.dtype)


def randn(shape, requires_grad=False, *, device="cpu", dtype="float32"):
  return Tensor.randn(shape, requires_grad=requires_grad, device=device, dtype=dtype)


def randn_like(tensor, requires_grad=False, *, device=None, dtype=None):
  return randn(tensor.shape, requires_grad, device=device or tensor.device, dtype=dtype or tensor.dtype)
