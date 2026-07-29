# Sequential, ModuleList, ModuleDict

from typing import Dict, Iterable, Iterator, Tuple

from clownpiece.nn.module import Module


def _check_module(module: Module) -> None:
  if not isinstance(module, Module):
    raise TypeError(f"expected Module, got {type(module).__name__}")


class Sequential(Module):

  def __init__(self, *modules: Module):
    super().__init__()
    for index, module in enumerate(modules):
      _check_module(module)
      self.register_module(str(index), module)

  def forward(self, input):
    for module in self._modules.values():
      input = module(input)
    return input

  def __len__(self) -> int:
    return len(self._modules)

  def __iter__(self) -> Iterator[Module]:
    return iter(self._modules.values())

  def __getitem__(self, index: int) -> Module:
    modules = list(self._modules.values())
    return modules[index]


class ModuleList(Module):

  def __init__(self, modules: Iterable[Module] = None):
    super().__init__()
    if modules is not None:
      self.extend(modules)

  def __add__(self, other: Iterable[Module]):
    result = ModuleList(self)
    result.extend(other)
    return result

  def __setitem__(self, index: int, value: Module):
    _check_module(value)
    normalized_index = self._normalize_index(index)
    self.register_module(str(normalized_index), value)

  def __getitem__(self, index: int) -> Module:
    if isinstance(index, slice):
      return ModuleList(list(self._modules.values())[index])
    return self._modules[str(self._normalize_index(index))]

  def __delitem__(self, index: int):
    modules = list(self._modules.values())
    del modules[index]
    self._rebuild(modules)

  def __len__(self):
    return len(self._modules)

  def __iter__(self) -> Iterator[Module]:
    return iter(self._modules.values())

  def append(self, module: Module):
    _check_module(module)
    self.register_module(str(len(self)), module)
    return self

  def extend(self, other: Iterable[Module]):
    if not isinstance(other, Iterable):
      raise TypeError(f"expected iterable, got {type(other).__name__}")
    for module in list(other):
      self.append(module)
    return self

  def _normalize_index(self, index: int) -> int:
    if not isinstance(index, int):
      raise TypeError(f"index must be int, got {type(index).__name__}")
    if index < 0:
      index += len(self)
    if index < 0 or index >= len(self):
      raise IndexError("ModuleList index out of range")
    return index

  def _rebuild(self, modules: Iterable[Module]) -> None:
    self._modules.clear()
    for index, module in enumerate(modules):
      self.register_module(str(index), module)


class ModuleDict(Module):

  def __init__(self, dict_: Dict[str, Module] = None):
    super().__init__()
    if dict_ is not None:
      self.update(dict_)

  def __setitem__(self, name: str, value: Module):
    _check_module(value)
    self.register_module(name, value)

  def __getitem__(self, name: str) -> Module:
    return self._modules[name]

  def __delitem__(self, name: str):
    del self._modules[name]

  def __len__(self):
    return len(self._modules)

  def __iter__(self) -> Iterator[str]:
    return iter(self._modules)

  def keys(self) -> Iterable[str]:
    return self._modules.keys()

  def values(self) -> Iterable[Module]:
    return self._modules.values()

  def items(self) -> Iterable[Tuple[str, Module]]:
    return self._modules.items()

  def update(self, dict_: Dict[str, Module]):
    if not hasattr(dict_, "items"):
      raise TypeError(f"expected mapping, got {type(dict_).__name__}")
    for name, module in list(dict_.items()):
      self[name] = module
    return self
