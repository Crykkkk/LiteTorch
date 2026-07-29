from typing import Any, Callable, List, Union
import csv
import os

import numpy as np
from PIL import Image

from clownpiece.tensor import Tensor


class Dataset:

  def __init__(self):
    super().__init__()

  def __getitem__(self, index):
    """Return the item at the given index."""
    raise NotImplementedError("Dataset __getitem__ method not implemented")

  def __len__(self):
    """Return the total number of items."""
    raise NotImplementedError("Dataset __len__ method not implemented")


class CSVDataset(Dataset):

  file_path: str
  data: List[Any]
  transform: Callable

  def __init__(self, file_path: str, transform: Callable = None):
    super().__init__()
    if transform is not None and not callable(transform):
      raise TypeError("transform must be callable or None")
    self.file_path = os.fspath(file_path)
    self.transform = transform
    self.data = []
    self.load_data()

  def load_data(self):
    self.data.clear()
    with open(self.file_path, "r", newline="", encoding="utf-8") as file:
      for row in csv.reader(file):
        self.data.append(self.transform(row) if self.transform else row)

  def __getitem__(self, index):
    return self.data[index]

  def __len__(self):
    return len(self.data)


class ImageDataset(Dataset):

  file_path: str
  data: List[Union[np.ndarray, Tensor]]
  labels: List[int]
  transform: Callable
  class_to_idx: dict[str, int]

  _image_extensions = {
    ".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"
  }

  def __init__(self, file_path: str, transform: Callable = None):
    super().__init__()
    if transform is not None and not callable(transform):
      raise TypeError("transform must be callable or None")
    self.file_path = os.fspath(file_path)
    self.transform = transform
    self.data = []
    self.labels = []
    self.class_to_idx = {}
    self.load_data()

  def load_data(self):
    if not os.path.isdir(self.file_path):
      raise FileNotFoundError(f"dataset directory not found: {self.file_path}")

    self.data.clear()
    self.labels.clear()
    class_names = sorted(
      entry.name
      for entry in os.scandir(self.file_path)
      if entry.is_dir()
    )
    self.class_to_idx = {
      class_name: index
      for index, class_name in enumerate(class_names)
    }

    for class_name in class_names:
      label = self.class_to_idx[class_name]
      class_directory = os.path.join(self.file_path, class_name)
      for file_name in sorted(os.listdir(class_directory)):
        image_path = os.path.join(class_directory, file_name)
        extension = os.path.splitext(file_name)[1].lower()
        if not os.path.isfile(image_path) or extension not in self._image_extensions:
          continue
        with Image.open(image_path) as image:
          sample = np.asarray(image.convert("RGB")).copy()
        if self.transform is not None:
          sample = self.transform(sample)
        self.data.append(sample)
        self.labels.append(label)

  def __getitem__(self, index):
    return self.data[index], self.labels[index]

  def __len__(self):
    return len(self.data)


def sequential_transform(*transforms):
  for transform in transforms:
    if not callable(transform):
      raise TypeError("all transforms must be callable")

  def apply_transforms(value):
    for transform in transforms:
      value = transform(value)
    return value

  return apply_transforms


def resize_transform(size):
  if isinstance(size, int):
    output_height = output_width = size
  elif isinstance(size, (tuple, list)) and len(size) == 2:
    output_height, output_width = size
  else:
    raise TypeError("size must be an int or a pair of ints")
  if output_height <= 0 or output_width <= 0:
    raise ValueError("resize dimensions must be positive")

  def resize(image):
    array = np.asarray(image)
    pil_image = Image.fromarray(array)
    resized = pil_image.resize((output_width, output_height))
    return np.asarray(resized).copy()

  return resize


def normalize_transform(mean, std):
  mean_array = np.asarray(mean, dtype=np.float32)
  std_array = np.asarray(std, dtype=np.float32)
  if np.any(std_array == 0):
    raise ValueError("std must not contain zero")

  def normalize(image):
    array = np.asarray(image, dtype=np.float32)
    return (array - mean_array) / std_array

  return normalize


def to_tensor_transform():
  def to_tensor(value):
    if isinstance(value, Tensor):
      return value
    array = np.asarray(value)
    return Tensor(array.tolist(), requires_grad=False)

  return to_tensor
