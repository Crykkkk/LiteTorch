#pragma once

#include "../tensor.h"

namespace at::cuda {

void flash_attention(const Tensor& qkv, Tensor& out, Tensor& lse);
void flash_attention_backward(const Tensor& qkv, const Tensor& out, const Tensor& lse,
                              const Tensor& dy, Tensor& dqkv);
void launch_flash_fp32(const Tensor& qkv, Tensor& dst, const Tensor& lse,
                       const Tensor* dy, const Tensor* delta);

}  // namespace at::cuda
