#pragma once

#include "../tensor.h"
#include <array>
#include <string>
#include <vector>

namespace at::cuda {

// Policy and instrumentation belong to the calling host thread.
std::string set_matmul_backend(const std::string& name);
void start_gemm_trace();
std::vector<std::array<double, 7>> finish_gemm_trace();
void native_gemm(const Tensor& a, const Tensor& b, Tensor& output);

}  // namespace at::cuda
