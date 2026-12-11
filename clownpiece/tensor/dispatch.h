#pragma once

#include "tensor.h"

namespace at {

// Kernels receive validated shapes, broadcast strides and allocated outputs.
// Keep the backend boundary independent of Python and the allocator.
struct Kernels {
  void (*gemm)(const Tensor&, const Tensor&, Tensor&);
  void (*sum)(const Tensor&, int, Tensor&);
  void (*maximum)(const Tensor&, int, Tensor&, Tensor&);
  void (*softmax)(const Tensor&, int, Tensor&);
};

const Kernels& kernels(Device device);

}  // namespace at
