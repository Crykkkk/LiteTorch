#pragma once

#include "../tensor.h"

namespace at::cuda {

void flash_attention(const Tensor& qkv, Tensor& out, Tensor& lse);
void flash_attention_backward(const Tensor& qkv, const Tensor& out, const Tensor& lse,
                              const Tensor& dy, Tensor& dqkv);

}  // namespace at::cuda
