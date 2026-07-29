import math
import numbers
import random

import numpy as np

from clownpiece.tensor import Tensor
from clownpiece.utils.data.dataset import Dataset


class DefaultSampler:
  def __init__(self, length, shuffle=False):
    if not isinstance(length, int) or length < 0:
      raise ValueError("sampler length must be a non-negative integer")
    self.length = length
    self.shuffle = bool(shuffle)

  def __iter__(self):
    indices = list(range(self.length))
    if self.shuffle:
      random.shuffle(indices)
    return iter(indices)

  def __len__(self):
    return self.length


def default_collate_fn(batch):
  if not batch:
    raise ValueError("cannot collate an empty batch")

  first = batch[0]
  if isinstance(first, Tensor):
    if not all(isinstance(value, Tensor) for value in batch):
      raise TypeError("batch elements must have matching types")
    return Tensor.stack(batch, dim=0)

  if isinstance(first, np.ndarray):
    tensors = [
      Tensor(np.asarray(value).tolist(), requires_grad=False)
      for value in batch
    ]
    return Tensor.stack(tensors, dim=0)

  if isinstance(first, numbers.Number):
    return Tensor(list(batch), requires_grad=False)

  if isinstance(first, tuple):
    if not all(isinstance(value, tuple) and len(value) == len(first) for value in batch):
      raise TypeError("tuple samples must have matching lengths")
    return tuple(
      default_collate_fn(list(values))
      for values in zip(*batch)
    )

  if isinstance(first, list):
    if not all(isinstance(value, list) and len(value) == len(first) for value in batch):
      raise TypeError("list samples must have matching lengths")
    return [
      default_collate_fn([value[index] for value in batch])
      for index in range(len(first))
    ]

  return list(batch)


class Dataloader:
  def __init__(
    self,
    dataset: Dataset,
    batch_size=1,
    shuffle=False,
    drop_last=False,
    sampler=None,
    collate_fn=None,
  ):
    if not hasattr(dataset, "__getitem__") or not hasattr(dataset, "__len__"):
      raise TypeError("dataset must provide __getitem__ and __len__")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
      raise ValueError("batch_size must be a positive integer")
    if sampler is not None and shuffle:
      raise ValueError("sampler and shuffle cannot be specified together")
    if sampler is not None and (
      not hasattr(sampler, "__iter__") or not hasattr(sampler, "__len__")
    ):
      raise TypeError("sampler must provide __iter__ and __len__")
    if collate_fn is not None and not callable(collate_fn):
      raise TypeError("collate_fn must be callable or None")

    self.dataset = dataset
    self.batch_size = batch_size
    self.drop_last = bool(drop_last)
    self.sampler = (
      sampler
      if sampler is not None
      else DefaultSampler(len(dataset), shuffle=shuffle)
    )
    self.collate_fn = collate_fn or default_collate_fn

  def __iter__(self):
    batch = []
    for index in self.sampler:
      batch.append(self.dataset[index])
      if len(batch) == self.batch_size:
        yield self.collate_fn(batch)
        batch = []
    if batch and not self.drop_last:
      yield self.collate_fn(batch)

  def __len__(self):
    sample_count = len(self.sampler)
    if self.drop_last:
      return sample_count // self.batch_size
    return math.ceil(sample_count / self.batch_size)


# Common alternative capitalization.
DataLoader = Dataloader
