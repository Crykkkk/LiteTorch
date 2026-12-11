# MSE, CrossEntropy

from clownpiece.nn.module import Module
from clownpiece import Tensor


def _check_reduction(reduction: str) -> None:
  if reduction not in ("none", "mean", "sum"):
    raise ValueError(f"invalid reduction: {reduction!r}")


def _reduce(loss: Tensor, reduction: str) -> Tensor:
  if reduction == "none":
    return loss
  total = loss.sum()
  if reduction == "sum":
    return total
  return total / len(loss)


class MSELoss(Module):
  def __init__(self, reduction: str = "mean"):
    super().__init__()
    _check_reduction(reduction)
    self.reduction = reduction

  def forward(self, input: Tensor, target: Tensor) -> Tensor:
    if (input.is_cuda and self.reduction != "none" and input.shape == target.shape
        and input.dtype == target.dtype):
      from clownpiece.autograd.cuda import MSELoss
      return MSELoss.dispatch(input, target, self.reduction == "mean")
    return _reduce((input - target).pow(2), self.reduction)

  def extra_repr(self) -> str:
    return f"reduction={self.reduction!r}"


class CrossEntropyLoss(Module):
  def __init__(self, reduction: str = "mean"):
    super().__init__()
    _check_reduction(reduction)
    self.reduction = reduction

  def forward(self, logits: Tensor, target: Tensor) -> Tensor:
    # logits: (..., num_classes), target: (...)
    num_classes = logits.shape[-1]
    sample_count = len(logits) // num_classes
    if len(target) != sample_count:
      raise ValueError("target shape must match logits without the class dimension")

    flat_logits = logits.reshape([sample_count, num_classes])
    max_logits, _ = flat_logits.max(-1, keepdims=True)
    shifted = flat_logits - max_logits
    log_probs = shifted - shifted.exp().sum(-1, keepdims=True).log()

    if logits.is_cuda:
      from clownpiece import ones, zeros_like
      index = target.reshape([sample_count, 1]).to(logits.device)
      one_hot = zeros_like(log_probs)
      values = ones(index.shape, dtype=logits.dtype, device=logits.device)
      one_hot.scatter_(1, index, values)
      return _reduce(-(log_probs * one_hot).sum(-1), self.reduction)

    flat_target = target.reshape([sample_count]).tolist()
    one_hot_values = []
    for value in flat_target:
      class_index = int(value)
      if class_index != value or class_index < 0 or class_index >= num_classes:
        raise ValueError(f"target contains invalid class index {value}")
      one_hot_values.append(
        [1.0 if index == class_index else 0.0 for index in range(num_classes)]
      )
    one_hot = Tensor(one_hot_values, requires_grad=False)
    losses = -(log_probs * one_hot).sum(-1)
    return _reduce(losses, self.reduction)

  def extra_repr(self) -> str:
    return f"reduction={self.reduction!r}"
