#pragma once

#include "../tensor.h"
#include <array>
#include <string>
#include <vector>

namespace at::cuda {

// Policy and instrumentation belong to the calling host thread.
std::string set_matmul_backend(const std::string& name);
bool graph_backend_ready();
void begin_gemm_tuning();
void rank_gemm_tuning(int limit, int mib);
void finish_gemm_tuning(bool commit);
void clear_gemm_cache();
std::vector<std::array<int, 13>> gemm_plans();
void start_gemm_trace();
std::vector<std::array<double, 7>> finish_gemm_trace();
void native_gemm(const Tensor& a, const Tensor& b, Tensor& output);
Tensor vocab_weight_grad(const Tensor& dz, const Tensor& x);

}  // namespace at::cuda
