#include "fused.h"
#include <pybind11/pybind11.h>

namespace py = pybind11;
namespace {
using at::DType;
using at::Tensor;

void check(bool valid) {
    if (!valid) throw std::invalid_argument("Invalid CUDA residual LayerNorm inputs");
}

int check_inputs(const Tensor& residual, const Tensor& branch, const Tensor& weight) {
    check(residual.device().is_cuda() && residual.type() == DType::Float32 &&
          residual.dim() && residual.numel());
    int width = residual.size(-1);
    check(width <= 1024 && branch.device() == residual.device() && !at::is_integer(branch.type()) &&
          branch.get_shape() == residual.get_shape());
    check(weight.device() == residual.device() && weight.type() == DType::Float32 &&
          weight.dim() == 1 && weight.size(0) == width);
    return residual.numel() / width;
}

void check_like(const Tensor& value, const Tensor& ref) {
    check(value.device() == ref.device() && value.type() == ref.type() &&
          value.get_shape() == ref.get_shape());
}
}  // namespace

void bind_fused(py::module_& m) {
    using Release = py::call_guard<py::gil_scoped_release>;
    m.def("cuda_residual_layer_norm", [](const Tensor& residual, const Tensor& branch,
                                         const Tensor& weight, const Tensor& bias, float eps) {
        int rows = check_inputs(residual, branch, weight);
        check_like(bias, weight);
        check(eps >= 0.f);
        auto sum = residual.empty_like(), y = branch.empty_like();
        Tensor stats({rows, 2}, DType::Float32, residual.device());
        at::cuda::residual_layer_norm(residual.contiguous(), branch.contiguous(), weight.contiguous(),
                                      bias.contiguous(), eps, sum, y, stats);
        return std::make_tuple(sum, y, stats);
    }, Release());

    m.def("cuda_residual_layer_norm_backward", [](const Tensor& sum, const Tensor& weight,
                                                  const Tensor& stats, const Tensor& dsum,
                                                  const Tensor& dy) {
        int rows = check_inputs(sum, dy, weight);
        check_like(dsum, sum);
        check(stats.device() == sum.device() && stats.type() == DType::Float32 &&
              stats.is_contiguous() && stats.numel() == 2LL * rows && stats.get_offset() % 2 == 0);
        auto dr = sum.empty_like(), dx = dy.empty_like();
        auto dw = weight.empty_like(), db = weight.empty_like();
        at::cuda::residual_layer_norm_backward(sum.contiguous(), weight.contiguous(), stats,
                                               dsum.contiguous(), dy.contiguous(), dr, dx, dw, db);
        return std::make_tuple(dr, dx, dw, db);
    }, Release());
}
