#include "flash.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
namespace {
using at::DType;
using at::Tensor;

at::shape_t check_qkv(const Tensor& x) {
    if (!x.device().is_cuda() || !x.is_contiguous() || !x.numel() || x.dim() != 5
        || x.size(2) != 3 || (x.size(4) != 64 && x.size(4) != 128)
        || (x.type() != DType::Float16 && x.type() != DType::BFloat16
            && (x.type() != DType::Float32 || x.size(4) != 64))) {
        throw std::invalid_argument(
            "Flash attention expects contiguous CUDA [B,S,3,H,D] with "
            "FP16/BF16 D=64 or 128, or FP32 D=64");
    }
    return {x.size(0), x.size(1), x.size(3)};
}

// An otherwise contiguous slice can start between 16-byte copy boundaries.
Tensor aligned(const Tensor& x) {
    int elements = x.type() == DType::Float32 ? 4 : 8;
    return x.get_offset() % elements == 0 ? x : x.clone();
}
}  // namespace

void bind_flash(py::module_& m) {
    using Release = py::call_guard<py::gil_scoped_release>;
    m.def("cuda_flash_attention", [](const Tensor& x) {
        auto shape = check_qkv(x);
        Tensor lse(shape, DType::Float32, x.device());
        shape.push_back(x.size(4));
        Tensor out(shape, x.type(), x.device());
        at::cuda::flash_attention(aligned(x), out, lse);
        return std::make_pair(out, lse);
    }, Release());
    m.def("cuda_flash_attention_backward", [](const Tensor& x, const Tensor& out,
                                              const Tensor& lse, const Tensor& dy) {
        auto shape = check_qkv(x);
        if (lse.device() != x.device() || lse.type() != DType::Float32
            || !lse.is_contiguous() || lse.get_shape() != shape)
            throw std::invalid_argument("Invalid flash attention log-sum-exp");
        shape.push_back(x.size(4));
        for (const auto* t : {&out, &dy}) {
            if (t->device() != x.device() || t->type() != x.type()
                || !t->is_contiguous() || t->get_shape() != shape)
                throw std::invalid_argument("Invalid flash attention output or upstream gradient");
        }
        auto dx = x.empty_like();
        at::cuda::flash_attention_backward(aligned(x), out, lse, aligned(dy), dx);
        return dx;
    }, Release());
}
