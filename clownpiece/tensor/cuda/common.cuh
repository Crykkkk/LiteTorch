#pragma once

#include "ops.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace at::cuda {

// All launches, copies and allocator operations on a device share this stream.
cudaStream_t stream(Device device);

template <class T>
inline T* ptr(const Tensor& t) {
    auto* base = static_cast<T*>(t.get_storage().raw());
    return base ? base + t.get_offset() : nullptr;
}

inline void check(cudaError_t code, const char* operation) {
    if (code != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(code));
    }
}

inline void check_launch(const char* operation) {
    check(cudaGetLastError(), operation);
}

}  // namespace at::cuda
