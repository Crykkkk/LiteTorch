#pragma once

#include "../tensor.h"

namespace at::cuda {

void residual_layer_norm(const Tensor& residual, const Tensor& branch, const Tensor& weight,
                         const Tensor& bias, float eps, Tensor& sum, Tensor& y, Tensor& stats);
void residual_layer_norm_backward(const Tensor& sum, const Tensor& weight, const Tensor& stats,
                                  const Tensor& dsum, const Tensor& dy, Tensor& dr, Tensor& dx,
                                  Tensor& dw, Tensor& db);

}  // namespace at::cuda
