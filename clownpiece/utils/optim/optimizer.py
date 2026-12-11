import math
from typing import Any, Dict, Iterable, List, Optional, Union

from clownpiece.autograd import no_grad
from clownpiece.nn import Parameter
from clownpiece.nn.init import zeros_
from clownpiece.tensor import Tensor, zeros_like


def _validate_adam_options(betas, eps: float, weight_decay: float) -> None:
  if (
    not isinstance(betas, (tuple, list))
    or len(betas) != 2
    or not 0 <= betas[0] < 1
    or not 0 <= betas[1] < 1
  ):
    raise ValueError("betas must contain two values in [0, 1)")
  if eps < 0:
    raise ValueError("eps must be non-negative")
  if weight_decay < 0:
    raise ValueError("weight_decay must be non-negative")


def _adam_update(
  parameter: Parameter,
  gradient: Tensor,
  group: Dict[str, Any],
  state: Dict[str, Any],
) -> Tensor:
  beta1, beta2 = group["betas"]
  if "exp_avg" not in state:
    state["step"] = 0
    state["exp_avg"] = zeros_like(parameter)
    state["exp_avg_sq"] = zeros_like(parameter)

  state["step"] += 1
  state["exp_avg"] = (
    beta1 * state["exp_avg"]
    + (1 - beta1) * gradient
  )
  state["exp_avg_sq"] = (
    beta2 * state["exp_avg_sq"]
    + (1 - beta2) * gradient.pow(2)
  )

  step = state["step"]
  corrected_mean = state["exp_avg"] / (1 - beta1 ** step)
  corrected_variance = state["exp_avg_sq"] / (1 - beta2 ** step)
  return corrected_mean / (corrected_variance.sqrt() + group["eps"])


def _frobenius_norm(tensor: Tensor) -> Tensor:
  return tensor.pow(2).sum().sqrt()


def zeropower_via_newton_schulz5(
  matrix: Tensor,
  steps: int = 5,
  eps: float = 1e-7,
) -> Tensor:
  """Approximate the matrix zeroth power used by practical Muon."""
  if matrix.dim() != 2:
    raise ValueError("Newton-Schulz orthogonalization expects a matrix")
  if not isinstance(steps, int) or steps < 0:
    raise ValueError("steps must be a non-negative integer")

  rows, columns = matrix.shape
  transposed = rows > columns
  x = matrix.transpose(0, 1) if transposed else matrix
  x = x / (_frobenius_norm(x) + eps)

  coefficient_a = 3.4445
  coefficient_b = -4.7750
  coefficient_c = 2.0315
  for _ in range(steps):
    gram = x @ x.transpose(0, 1)
    polynomial = (
      coefficient_b * gram
      + coefficient_c * (gram @ gram)
    )
    x = coefficient_a * x + polynomial @ x

  return x.transpose(0, 1) if transposed else x


def _muon_update(
  parameter: Parameter,
  gradient: Tensor,
  group: Dict[str, Any],
  state: Dict[str, Any],
) -> Tensor:
  if parameter.dim() < 2:
    raise ValueError("Muon parameters must have at least two dimensions")

  momentum = group["momentum"]
  if "momentum_buffer" not in state:
    state["momentum_buffer"] = zeros_like(parameter)

  momentum_buffer = (
    momentum * state["momentum_buffer"]
    + (1 - momentum) * gradient
  )
  state["momentum_buffer"] = momentum_buffer

  if group["nesterov"]:
    update = (
      momentum * momentum_buffer
      + (1 - momentum) * gradient
    )
  else:
    update = momentum_buffer

  original_shape = list(update.shape)
  if update.dim() != 2:
    update = update.reshape([original_shape[0], -1])

  rows, columns = update.shape
  update = zeropower_via_newton_schulz5(
    update,
    steps=group["ns_steps"],
    eps=group["ns_eps"],
  )
  update = update * math.sqrt(max(1.0, rows / columns))
  return update.reshape(original_shape)


class Optimizer:
  param_groups: List[Dict[str, Any]]
  state: Dict[int, Dict[str, Any]]
  defaults: Dict[str, Any]

  def __init__(
    self,
    parameters: Union[Iterable[Parameter], Iterable[Dict[str, Any]]],
    defaults: Dict[str, Any],
  ):
    if not isinstance(defaults, dict):
      raise TypeError("defaults must be a dictionary")

    self.defaults = dict(defaults)
    self.param_groups = []
    self.state = {}

    parameters = list(parameters)
    if not parameters:
      raise ValueError("optimizer received an empty parameter list")

    if isinstance(parameters[0], dict):
      if not all(isinstance(group, dict) for group in parameters):
        raise TypeError("parameter groups must all be dictionaries")
      for param_group in parameters:
        self.add_param_group(param_group)
    else:
      self.add_param_group({"params": parameters})

  def add_param_group(self, param_group: Dict[str, Any]):
    """Normalize and register one parameter group."""
    if not isinstance(param_group, dict):
      raise TypeError("param_group must be a dictionary")
    if "params" not in param_group:
      raise KeyError("param_group must contain 'params'")

    group = dict(param_group)
    parameters = group["params"]
    if isinstance(parameters, Parameter):
      parameters = [parameters]
    else:
      parameters = list(parameters)
    if not parameters:
      raise ValueError("parameter group cannot be empty")
    if not all(isinstance(parameter, Parameter) for parameter in parameters):
      raise TypeError("optimizer can only optimize Parameter objects")

    registered_parameters = [
      parameter
      for existing_group in self.param_groups
      for parameter in existing_group["params"]
    ]
    for parameter in parameters:
      if any(parameter is existing for existing in registered_parameters):
        raise ValueError("a parameter cannot appear in more than one parameter group")
      if not hasattr(parameter, "param_id"):
        parameter.param_id = id(parameter)

    group["params"] = parameters
    for name, value in self.defaults.items():
      group.setdefault(name, value)
    self.param_groups.append(group)

  def compute_update(
    self,
    parameter: Parameter,
    gradient: Tensor,
    group: Dict[str, Any],
  ) -> Tensor:
    """Advance optimizer state and return an update before learning-rate scaling."""
    return self._compute_update(parameter, gradient, group)

  def _compute_update(
    self,
    parameter: Parameter,
    gradient: Tensor,
    group: Dict[str, Any],
  ) -> Tensor:
    raise NotImplementedError

  def apply_update(
    self,
    parameter: Parameter,
    update: Tensor,
    group: Dict[str, Any],
  ) -> None:
    """Apply an update direction to one parameter."""
    self._apply_update(parameter, update, group)

  def _apply_update(
    self,
    parameter: Parameter,
    update: Tensor,
    group: Dict[str, Any],
  ) -> None:
    if parameter.dtype == update.dtype and parameter.shape == update.shape:
      parameter.add_(update, alpha=-group["lr"])
    else:
      parameter.copy_(parameter - group["lr"] * update)

  def step(self):
    """Compute and apply one update for every parameter with a gradient."""
    with no_grad():
      for group in self.param_groups:
        for parameter in group["params"]:
          if parameter.grad is None:
            continue
          update = self.compute_update(parameter, parameter.grad, group)
          self.apply_update(parameter, update, group)

  def zero_grad(self, set_to_None: bool = True):
    """Clear gradients for all registered parameters."""
    if not isinstance(set_to_None, bool):
      raise TypeError("set_to_None must be bool")

    for group in self.param_groups:
      for parameter in group["params"]:
        if parameter.grad is None:
          continue
        if set_to_None:
          parameter.grad = None
        else:
          zeros_(parameter.grad)


class SGD(Optimizer):
  def __init__(
    self,
    params,
    lr: float,
    momentum: float = 0.0,
    damping: float = 0.0,
    weight_decay: float = 0.0,
  ):
    if lr < 0:
      raise ValueError("lr must be non-negative")
    if momentum < 0:
      raise ValueError("momentum must be non-negative")
    if damping < 0:
      raise ValueError("damping must be non-negative")
    if weight_decay < 0:
      raise ValueError("weight_decay must be non-negative")

    defaults = {
      "lr": lr,
      "momentum": momentum,
      "damping": damping,
      "weight_decay": weight_decay,
    }
    super().__init__(params, defaults)

  def _compute_update(self, parameter, gradient, group):
    if group["weight_decay"] != 0:
      gradient = gradient + group["weight_decay"] * parameter

    momentum = group["momentum"]
    if momentum == 0:
      return gradient

    parameter_state = self.state.setdefault(parameter.param_id, {})
    velocity = parameter_state.get("momentum_buffer")
    if velocity is None:
      velocity = gradient * (1 - group["damping"])
    else:
      velocity = (
        momentum * velocity
        + (1 - group["damping"]) * gradient
      )
    parameter_state["momentum_buffer"] = velocity
    return velocity


class Adam(Optimizer):
  def __init__(
    self,
    params,
    lr: float = 0.001,
    betas=(0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 0.0,
    decoupled_weight_decay: bool = True,
  ):
    if lr < 0:
      raise ValueError("lr must be non-negative")
    _validate_adam_options(betas, eps, weight_decay)
    defaults = {
      "lr": lr,
      "betas": tuple(betas),
      "eps": eps,
      "weight_decay": weight_decay,
      "decoupled_weight_decay": decoupled_weight_decay,
    }
    super().__init__(params, defaults)

  def _compute_update(self, parameter, gradient, group):
    if (
      not group["decoupled_weight_decay"]
      and group["weight_decay"] != 0
    ):
      gradient = gradient + group["weight_decay"] * parameter
    state = self.state.setdefault(parameter.param_id, {})
    return _adam_update(parameter, gradient, group, state)

  def _apply_update(self, parameter, update, group):
    if (
      group["decoupled_weight_decay"]
      and group["weight_decay"] != 0
    ):
      parameter.copy_(
        (1 - group["lr"] * group["weight_decay"]) * parameter
        - group["lr"] * update
      )
    else:
      super()._apply_update(parameter, update, group)


class AdamW(Adam):
  def __init__(
    self,
    params,
    lr: float = 0.001,
    betas=(0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 0.01,
  ):
    super().__init__(
      params,
      lr=lr,
      betas=betas,
      eps=eps,
      weight_decay=weight_decay,
      decoupled_weight_decay=True,
    )

  def step(self, *, grad_scale=1.0):
    """Fold scalar unscaling and clipping into the FP32 CUDA moment update."""
    from clownpiece import tensor_impl as cp

    with no_grad():
      for group in self.param_groups:
        for p in group["params"]:
          g = p.grad
          if g is None:
            continue
          if (type(self) is not AdamW or not group["decoupled_weight_decay"]
              or not p.is_cuda or p.dtype != "float32" or g.dtype != "float32"
              or not p.is_contiguous()):
            if grad_scale != 1:
              g = g * grad_scale
            self.apply_update(p, self.compute_update(p, g, group), group)
            continue
          state = self.state.setdefault(p.param_id, {})
          if "exp_avg" not in state:
            state.update(step=0, exp_avg=zeros_like(p), exp_avg_sq=zeros_like(p))
          step = state["step"] + 1
          cp.cuda_adamw_(
            p._impl, g._impl.contiguous(), state["exp_avg"]._impl, state["exp_avg_sq"]._impl,
            group["lr"], *group["betas"], group["eps"], group["weight_decay"], step, grad_scale,
          )
          state["step"] = step


class Muon(Optimizer):
  def __init__(
    self,
    params,
    lr: float = 0.02,
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    ns_eps: float = 1e-7,
    weight_decay: float = 0.0,
  ):
    if lr < 0:
      raise ValueError("lr must be non-negative")
    if not 0 <= momentum < 1:
      raise ValueError("momentum must be in [0, 1)")
    if not isinstance(ns_steps, int) or ns_steps < 0:
      raise ValueError("ns_steps must be a non-negative integer")
    if ns_eps <= 0:
      raise ValueError("ns_eps must be positive")
    if weight_decay < 0:
      raise ValueError("weight_decay must be non-negative")

    defaults = {
      "lr": lr,
      "momentum": momentum,
      "nesterov": nesterov,
      "ns_steps": ns_steps,
      "ns_eps": ns_eps,
      "weight_decay": weight_decay,
    }
    super().__init__(params, defaults)
    for group in self.param_groups:
      for parameter in group["params"]:
        if parameter.dim() < 2:
          raise ValueError("Muon only accepts matrix or higher-order parameters")

  def _compute_update(self, parameter, gradient, group):
    state = self.state.setdefault(parameter.param_id, {})
    return _muon_update(parameter, gradient, group, state)

  def _apply_update(self, parameter, update, group):
    if group["weight_decay"] != 0:
      parameter.copy_(
        (1 - group["lr"] * group["weight_decay"]) * parameter
        - group["lr"] * update
      )
    else:
      super()._apply_update(parameter, update, group)


class MuonWithAuxAdam(Optimizer):
  """Single-device Muon with explicit AdamW groups for non-Muon parameters."""

  def __init__(self, param_groups):
    groups = []
    for input_group in param_groups:
      if "use_muon" not in input_group:
        raise KeyError("each parameter group must define 'use_muon'")
      group = dict(input_group)
      if group["use_muon"]:
        group.setdefault("lr", 0.02)
        group.setdefault("momentum", 0.95)
        group.setdefault("nesterov", True)
        group.setdefault("ns_steps", 5)
        group.setdefault("ns_eps", 1e-7)
        group.setdefault("weight_decay", 0.0)
      else:
        group.setdefault("lr", 3e-4)
        group.setdefault("betas", (0.9, 0.95))
        group.setdefault("eps", 1e-10)
        group.setdefault("weight_decay", 0.0)
        group.setdefault("decoupled_weight_decay", True)
      groups.append(group)
    super().__init__(groups, {})

    for group in self.param_groups:
      if group["use_muon"]:
        for parameter in group["params"]:
          if parameter.dim() < 2:
            raise ValueError("Muon groups only accept parameters with dim >= 2")
      else:
        _validate_adam_options(
          group["betas"],
          group["eps"],
          group["weight_decay"],
        )

  def _compute_update(self, parameter, gradient, group):
    state = self.state.setdefault(parameter.param_id, {})
    if group["use_muon"]:
      return _muon_update(parameter, gradient, group, state)
    return _adam_update(parameter, gradient, group, state)

  def _apply_update(self, parameter, update, group):
    if group["weight_decay"] != 0:
      parameter.copy_(
        (1 - group["lr"] * group["weight_decay"]) * parameter
        - group["lr"] * update
      )
    else:
      super()._apply_update(parameter, update, group)


class Hyperball(Optimizer):
  """Wrap an Optimizer and constrain selected matrices to Frobenius spheres."""

  def __init__(
    self,
    base_optimizer: Optimizer,
    params: Optional[Iterable[Parameter]] = None,
    eps: float = 1e-12,
  ):
    if not isinstance(base_optimizer, Optimizer):
      raise TypeError("base_optimizer must be an Optimizer")
    if eps <= 0:
      raise ValueError("eps must be positive")

    self.base_optimizer = base_optimizer
    self.param_groups = base_optimizer.param_groups
    self.state = base_optimizer.state
    self.defaults = base_optimizer.defaults
    self.eps = eps
    self._registered_parameters = [
      parameter
      for group in self.param_groups
      for parameter in group["params"]
    ]

    if params is None:
      constrained_parameters = [
        parameter
        for group in self.param_groups
        if group.get("hyperball", False)
        for parameter in group["params"]
      ]
    else:
      constrained_parameters = list(params)
    if not constrained_parameters:
      raise ValueError("Hyperball requires explicitly selected parameters")

    self._constrained_ids = set()
    with no_grad():
      for parameter in constrained_parameters:
        self._register_constraint(parameter)

  def _register_constraint(self, parameter: Parameter) -> None:
    if not isinstance(parameter, Parameter):
      raise TypeError("Hyperball can only constrain Parameter objects")
    if not any(
      parameter is existing
      for existing in self._registered_parameters
    ):
      raise ValueError("constrained parameter is not in the base optimizer")
    if parameter.dim() != 2:
      raise ValueError("Hyperball constraints require 2D parameter matrices")
    if parameter.param_id in self._constrained_ids:
      return

    radius = _frobenius_norm(parameter).item()
    if radius <= self.eps:
      raise ValueError("Hyperball cannot constrain a zero-norm matrix")
    self._constrained_ids.add(parameter.param_id)
    parameter_state = self.state.setdefault(parameter.param_id, {})
    parameter_state["hyperball_radius"] = radius

  def add_param_group(self, param_group: Dict[str, Any]):
    self.base_optimizer.add_param_group(param_group)
    self.param_groups = self.base_optimizer.param_groups
    new_group = self.param_groups[-1]
    self._registered_parameters.extend(new_group["params"])
    if new_group.get("hyperball", False):
      with no_grad():
        for parameter in new_group["params"]:
          self._register_constraint(parameter)

  def zero_grad(self, set_to_None: bool = True):
    self.base_optimizer.zero_grad(set_to_None=set_to_None)

  def get_base_optimizer(self) -> Optimizer:
    return self.base_optimizer

  def step(self):
    with no_grad():
      for group in self.param_groups:
        for parameter in group["params"]:
          if parameter.grad is None:
            continue

          direction_group = group
          if parameter.param_id in self._constrained_ids:
            # Hyperball replaces weight decay on constrained matrices.
            direction_group = dict(group)
            direction_group["weight_decay"] = 0.0

          update = self.base_optimizer.compute_update(
            parameter,
            parameter.grad,
            direction_group,
          )
          if parameter.param_id not in self._constrained_ids:
            self.base_optimizer.apply_update(parameter, update, group)
            continue

          update_norm = _frobenius_norm(update).item()
          if update_norm <= self.eps:
            continue
          radius = self.state[parameter.param_id]["hyperball_radius"]
          trial = (
            parameter
            - group["lr"] * radius * (update / update_norm)
          )
          trial_norm = _frobenius_norm(trial).item()
          if trial_norm <= self.eps:
            raise RuntimeError("Hyperball projection produced a zero-norm matrix")
          parameter.copy_(radius * trial / trial_norm)


# Names used in the Hyperball paper for wrapped optimizers.
AdamH = Hyperball
MuonH = Hyperball
