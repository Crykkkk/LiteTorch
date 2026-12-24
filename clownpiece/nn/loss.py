# MSE, CrossEntropy

from clownpiece.nn.module import Module
from clownpiece import Tensor, no_grad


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
    if num_classes == 0:
      raise ValueError("Cross entropy requires a nonempty class dimension")
    sample_count = len(logits) // num_classes
    if len(target) != sample_count:
      raise ValueError("target shape must match logits without the class dimension")

    flat_logits = logits.reshape([sample_count, num_classes])
    if (sample_count and logits.is_cuda and target.device == logits.device
        and logits.dtype in ("float32", "float16", "bfloat16")):
      from clownpiece.autograd.cuda import CrossEntropy
      try:
        losses = CrossEntropy.dispatch(flat_logits, target._impl)
      except IndexError as error:
        raise ValueError("target contains an invalid class index") from error
      return _reduce(losses, self.reduction)
    if logits.dtype in ("float16", "bfloat16"):
      flat_logits = flat_logits.to(dtype="float32")
    # The log normalizer and the selected logit shift by the same amount.
    # Their derivatives through the stabilizing maximum cancel exactly.
    with no_grad():
      peak, _ = flat_logits.max(-1, keepdims=True)
    shifted = flat_logits - peak
    index = target.reshape([sample_count, 1])
    if index.is_cuda and index.device != logits.device:
      index = index.to(logits.device)
    try:
      chosen = shifted.gather(1, index).squeeze(1)
    except IndexError as error:
      raise ValueError("target contains an invalid class index") from error
    losses = shifted.exp().sum(-1).log() - chosen
    return _reduce(losses, self.reduction)

  def extra_repr(self) -> str:
    return f"reduction={self.reduction!r}"
