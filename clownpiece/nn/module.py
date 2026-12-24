# Core Module System

from functools import wraps
from typing import Dict, Iterable, Tuple, Optional
from clownpiece import Tensor


class Parameter(Tensor):
  def __init__(self, data):
    super().__init__(data, requires_grad=True)


class Buffer(Tensor):
  def __init__(self, data):
    super().__init__(data, requires_grad=False)


class Module(object):
  def __init_subclass__(cls, **kwargs):
    super().__init_subclass__(**kwargs)
    subclass_init = cls.__dict__.get("__init__")
    if subclass_init is None:
      return

    @wraps(subclass_init)
    def checked_init(self, *args, **kwargs):
      object.__setattr__(self, "_init_called", False)
      subclass_init(self, *args, **kwargs)
      if not self.__dict__.get("_init_called", False):
        raise RuntimeError(
          f"{type(self).__name__}.__init__() must call super().__init__()"
        )

    cls.__init__ = checked_init

  def __init__(self):
    # It's a good practice to add a mechanism to enforce that:
    #   All subclasses of Module must call super().__init__ in their __init__
    #   (User often forgets to do so!)
    # For example:
    #   add a boolean variable _init_called,
    #   and check at beginning of __setattr__ call.
    #
    # this mechanism is optional and does not account for score.

    # Bypass our overridden __setattr__ while the registries themselves are
    # being created. _init_called is deliberately set last.
    object.__setattr__(self, "training", True)
    object.__setattr__(self, "_parameters", {})
    object.__setattr__(self, "_buffers", {})
    object.__setattr__(self, "_modules", {})
    object.__setattr__(self, "_init_called", True)

  def train(self, flag: bool = True):
    # set module and submodule to training = flag
    if not isinstance(flag, bool):
      raise TypeError(f"training mode must be bool, got {type(flag).__name__}")

    self.training = flag
    for module in self._modules.values():
      if module is not None:
        module.train(flag)
    return self

  def to(self, device=None, *, dtype=None, non_blocking=False):
    """Move parameters, gradients and buffers while preserving optimizer references."""
    if device in ("float16", "float32", "bfloat16") and dtype is None:
      device, dtype = None, device
    if dtype in ("int32", "int64") or device in ("int32", "int64"):
      raise TypeError("Module parameters must be floating point")
    from clownpiece import no_grad
    pending = {}
    with no_grad():
      for tensor in (*self.parameters(), *self.buffers()):
        if id(tensor) in pending:
          continue
        target = None if tensor.dtype in ("int32", "int64") else dtype
        moved = tensor.to(device, dtype=target, non_blocking=non_blocking)
        grad = tensor.grad
        if grad is not None:
          grad = grad.to(device, dtype=target, non_blocking=non_blocking)
        pending[id(tensor)] = (tensor, moved._impl, grad)
      for tensor, impl, grad in pending.values():
        tensor._impl, tensor.grad = impl, grad
    return self

  def cuda(self, device=0, *, non_blocking=False):
    device = f"cuda:{device}" if isinstance(device, int) else device
    return self.to(device, non_blocking=non_blocking)

  def cpu(self):
    return self.to("cpu")

  def eval(self):
    # set module and submodule to inferencing mode
    return self.train(False)

  def __setattr__(self, name, value):
    if not self.__dict__.get("_init_called", False):
      raise RuntimeError(
        f"{type(self).__name__}.__init__() must call "
        "super().__init__() before assigning attributes"
      )

    if isinstance(value, Parameter):
      self.register_parameter(name, value)
    elif isinstance(value, Buffer):
      self.register_buffer(name, value)
    elif isinstance(value, Module):
      self.register_module(name, value)
    elif name in self._parameters:
      if value is not None:
        raise TypeError(
          f"cannot assign {type(value).__name__} to parameter '{name}'"
        )
      self.register_parameter(name, None)
    elif name in self._buffers:
      if value is not None:
        raise TypeError(
          f"cannot assign {type(value).__name__} to buffer '{name}'"
        )
      self.register_buffer(name, None)
    elif name in self._modules:
      if value is not None:
        raise TypeError(
          f"cannot assign {type(value).__name__} to module '{name}'"
        )
      self.register_module(name, None)
    else:
      object.__setattr__(self, name, value)

  def __getattr__(self, name):
    # __getattr__ is called only after ordinary attribute lookup fails.
    parameters = self.__dict__.get("_parameters", {})
    if name in parameters:
      return parameters[name]

    buffers = self.__dict__.get("_buffers", {})
    if name in buffers:
      return buffers[name]

    modules = self.__dict__.get("_modules", {})
    if name in modules:
      return modules[name]

    raise AttributeError(
      f"'{type(self).__name__}' object has no attribute '{name}'"
    )

  """
    Forward
  """

  def forward(self, *args, **kwargs):
    raise NotImplementedError("forward method not implemented")

  def __call__(self, *args, **kwargs):
    return self.forward(*args, **kwargs)

  """
    Parameter
  """
  def register_parameter(self, name: str, param: Optional[Parameter]):
    # why does this function even exist?
    # well, sometimes we want to register None as placeholder for disabled optioanl parameters. (e.g., bias in Linear)
    self._validate_member_name(name)
    if param is not None and not isinstance(param, Parameter):
      raise TypeError(
        f"parameter '{name}' must be Parameter or None, "
        f"got {type(param).__name__}"
      )

    self._remove_from_other_registries(name, keep="_parameters")
    self.__dict__.pop(name, None)
    self._parameters[name] = param

  def parameters(self, recursive: bool=True) -> Iterable[Parameter]:
    for parameter in self._parameters.values():
      if parameter is not None:
        yield parameter

    if recursive:
      for module in self._modules.values():
        if module is not None:
          yield from module.parameters(recursive=True)


  def named_parameters(self, recursive: bool=True) -> Iterable[Tuple[str, Parameter]]:
    # similar to parameters, but return a name along with the parameter
    # the name is obtained by joining the recurisve attr name with '.'
    # for example
    """
      class A(Module):
        a: Parameter
        b: B

      class B(Moudle)
        c: Parameter

      Then, A.named_parameters() -> [
        ("a", ...),
        ("b.c", ...)
      ]
    """
    for name, parameter in self._parameters.items():
      if parameter is not None:
        yield name, parameter

    if recursive:
      for module_name, module in self._modules.items():
        if module is None:
          continue
        for name, parameter in module.named_parameters(recursive=True):
          yield f"{module_name}.{name}", parameter

  """
    Buffer
  """

  def register_buffer(self, name: str, buffer: Optional[Buffer]):
    self._validate_member_name(name)
    if buffer is not None and not isinstance(buffer, Buffer):
      raise TypeError(
        f"buffer '{name}' must be Buffer or None, "
        f"got {type(buffer).__name__}"
      )

    self._remove_from_other_registries(name, keep="_buffers")
    self.__dict__.pop(name, None)
    self._buffers[name] = buffer

  def buffers(self, recursive: bool=True) -> Iterable[Buffer]:
    for buffer in self._buffers.values():
      if buffer is not None:
        yield buffer

    if recursive:
      for module in self._modules.values():
        if module is not None:
          yield from module.buffers(recursive=True)

  def named_buffers(self, recursive: bool=True) -> Iterable[Tuple[str, Buffer]]:
    for name, buffer in self._buffers.items():
      if buffer is not None:
        yield name, buffer

    if recursive:
      for module_name, module in self._modules.items():
        if module is None:
          continue
        for name, buffer in module.named_buffers(recursive=True):
          yield f"{module_name}.{name}", buffer

  """
    Modules
  """

  def register_module(self, name: str, module: Optional["Module"]):
    self._validate_member_name(name)
    if module is not None and not isinstance(module, Module):
      raise TypeError(
        f"module '{name}' must be Module or None, "
        f"got {type(module).__name__}"
      )

    self._remove_from_other_registries(name, keep="_modules")
    self.__dict__.pop(name, None)
    self._modules[name] = module

  def register_modules(self, *args):
    """Compatibility alias for the plural name used by the tutorial skeleton."""
    if len(args) == 1:
      name = str(len(self._modules))
      module = args[0]
    elif len(args) == 2:
      name, module = args
    else:
      raise TypeError("register_modules expects module or (name, module)")
    self.register_module(name, module)

  def modules(self, recursive: bool=True) -> Iterable["Module"]:
    yield self
    if recursive:
      for module in self._modules.values():
        if module is not None:
          yield from module.modules(recursive=True)

  def named_modules(self, recursive: bool=True) -> Iterable[Tuple[str, "Module"]]:
    yield "", self
    if recursive:
      for module_name, module in self._modules.items():
        if module is None:
          continue
        yield module_name, module
        for name, child in module.named_modules(recursive=True):
          if name:
            yield f"{module_name}.{name}", child

  """
    State Dict
  """

  def state_dict(self) -> Dict:
    state = {}
    self._save_to_state_dict(state)
    return state

  def load_state_dict(self, state: Dict[str, Tensor], strict: bool = True):
    if not isinstance(state, dict):
      raise TypeError(f"state must be dict, got {type(state).__name__}")

    expected = self.state_dict()
    expected_keys = set(expected)
    provided_keys = set(state)
    errors = []

    if strict:
      missing = sorted(expected_keys - provided_keys)
      unexpected = sorted(provided_keys - expected_keys)
      if missing:
        errors.append(f"missing keys: {missing}")
      if unexpected:
        errors.append(f"unexpected keys: {unexpected}")

    for name in sorted(expected_keys & provided_keys):
      destination = expected[name]
      source = state[name]

      if destination is None or source is None:
        if destination is not source:
          errors.append(
            f"state mismatch for '{name}': expected "
            f"{'None' if destination is None else 'Tensor'}, got "
            f"{'None' if source is None else type(source).__name__}"
          )
        continue

      if not isinstance(source, Tensor):
        errors.append(
          f"state value for '{name}' must be Tensor, "
          f"got {type(source).__name__}"
        )
        continue

      if tuple(destination.shape) != tuple(source.shape):
        errors.append(
          f"shape mismatch for '{name}': expected "
          f"{tuple(destination.shape)}, got {tuple(source.shape)}"
        )
        continue

      destination.copy_(source)

    if errors:
      raise RuntimeError(
        "Error(s) in loading state_dict:\n  " + "\n  ".join(errors)
      )
    return self

  """
    Printing
  """
  def __repr__(self) -> str:
    class_name = type(self).__name__
    extra = self.extra_repr()
    children = [
      (name, module)
      for name, module in self._modules.items()
      if module is not None
    ]

    if not children:
      return f"{class_name}({extra})" if extra else f"{class_name}()"

    lines = []
    if extra:
      lines.extend(extra.splitlines())

    for name, module in children:
      module_repr = repr(module).replace("\n", "\n  ")
      lines.append(f"({name}): {module_repr}")

    body = "\n".join(f"  {line}" for line in lines)
    return f"{class_name}(\n{body}\n)"

  def extra_repr(self) -> str:
    return ""

  def _validate_member_name(self, name: str):
    if not self.__dict__.get("_init_called", False):
      raise RuntimeError(
        f"{type(self).__name__}.__init__() must call super().__init__()"
      )
    if not isinstance(name, str):
      raise TypeError(f"member name must be str, got {type(name).__name__}")
    if not name:
      raise KeyError("member name cannot be empty")
    if "." in name:
      raise KeyError("member name cannot contain '.'")

  def _remove_from_other_registries(self, name: str, keep: str):
    for registry_name in ("_parameters", "_buffers", "_modules"):
      if registry_name != keep:
        registry = object.__getattribute__(self, registry_name)
        registry.pop(name, None)

  def _save_to_state_dict(self, destination: Dict, prefix: str = ""):
    for name, parameter in self._parameters.items():
      destination[prefix + name] = parameter
    for name, buffer in self._buffers.items():
      destination[prefix + name] = buffer
    for name, module in self._modules.items():
      if module is not None:
        module._save_to_state_dict(destination, prefix + name + ".")
