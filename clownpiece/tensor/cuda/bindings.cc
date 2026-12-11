#include "ops.h"
#include "runtime.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <optional>

namespace py = pybind11;
namespace {
using at::Device;
using at::DType;
using at::Tensor;
using OptionalTensor = std::optional<Tensor>;

void require(bool valid, const char* message) {
    if (!valid) throw std::invalid_argument(message);
}

void compatible(const Tensor& x, const Tensor& other, bool same_shape = true) {
    require(x.device().is_cuda() && !at::is_integer(x.type()) && x.device() == other.device()
            && x.type() == other.type(), "Expected floating CUDA tensors of one device and dtype");
    if (same_shape) require(x.get_shape() == other.get_shape(), "Tensor shape mismatch");
}

void check_norm(const Tensor& x, const Tensor* weight, const Tensor* bias) {
    require(x.device().is_cuda() && !at::is_integer(x.type()) && x.dim() == 2
            && x.size(1) > 0 && x.is_contiguous(), "LayerNorm expects a contiguous CUDA matrix");
    for (const Tensor* t : {weight, bias}) {
        if (!t) continue;
        compatible(x, *t, false);
        require(t->dim() == 1 && t->size(0) == x.size(1) && t->is_contiguous(),
                "Invalid LayerNorm affine parameter");
    }
}

Tensor* output_if(OptionalTensor& output, bool needed, const Tensor& like) {
    return needed ? &output.emplace(like.get_shape(), like.type(), like.device()) : nullptr;
}

}  // namespace

void bind_cuda(py::module_& m) {
    namespace gpu = at::cuda;
    using Release = py::call_guard<py::gil_scoped_release>;
    m.def("cuda_device_count", &gpu::device_count, Release());
    m.def("cuda_device_name", [](const std::string& device) {
        return gpu::device_name(at::parse_device(device));
    }, Release());
    m.def("cuda_synchronize", [](const std::string& device) {
        gpu::synchronize(at::parse_device(device));
    }, Release());
    m.def("cuda_manual_seed", [](const std::string& device, uint64_t seed) {
        gpu::manual_seed(at::parse_device(device), seed);
    });
    py::class_<gpu::Event>(m, "CudaEvent")
        .def(py::init([](const std::string& device) { return gpu::Event(at::parse_device(device)); }))
        .def("record", &gpu::Event::record)
        .def("synchronize", &gpu::Event::synchronize, Release())
        .def("elapsed_time", &gpu::Event::elapsed_time, Release());

    m.def("cublas_matmul", &at::cublas_matmul, Release());
    // Keep input layout, precision, destination and stream identical for
    // the two implementations. Python and result allocation stay outside.
    m.def("cuda_time_gemm", [](const Tensor& a, const Tensor& b, int warmup, int repeats, int inner) {
        compatible(a, b, false);
        require(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(0), "Expected compatible matrices");
        require(warmup >= 0 && repeats > 0 && inner > 0, "Invalid GEMM timing counts");
        Tensor out({a.size(0), b.size(1)}, a.type(), a.device());
        gpu::Event start(a.device()), end(a.device());
        std::vector<double> native, reference;
        auto sample = [&](bool use_blas, bool timed) {
            auto fn = use_blas ? gpu::cublas_gemm : gpu::gemm;
            start.record();
            for (int i = 0; i < inner; ++i) fn(a, b, out);
            end.record();
            double us = 1000.0 * start.elapsed_time(end) / inner;
            if (timed) (use_blas ? reference : native).push_back(us);
        };
        for (int64_t trial = -int64_t(warmup); trial < repeats; ++trial) {
            sample(trial % 2 != 0, trial >= 0);
            sample(trial % 2 == 0, trial >= 0);
        }
        return std::make_pair(native, reference);
    }, Release());
    m.def("cuda_linear", [](const Tensor& x, const Tensor& w, const Tensor& bias) {
        compatible(x, w, false);
        compatible(x, bias, false);
        require(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1)
                && bias.dim() == 1 && bias.size(0) == w.size(0), "Invalid linear layer dimensions");
        Tensor result({x.size(0), w.size(0)}, x.type(), x.device());
        gpu::gemm_bias(x, w.transpose(0, 1), bias.contiguous(), result);
        return result;
    }, Release());

    m.def("cuda_tanh_backward", [](const Tensor& y, const Tensor& dy) {
        compatible(y, dy);
        auto dx = y.empty_like();
        gpu::tanh_backward(y.contiguous(), dy, dx);
        return dx;
    }, Release());
    m.def("cuda_softmax_backward", [](const Tensor& y, const Tensor& dy, int dim) {
        compatible(y, dy);
        if (dim < 0) dim += y.dim();
        require(dim >= 0 && dim < y.dim(), "Invalid softmax dimension");
        auto dx = y.empty_like();
        gpu::softmax_backward(y, dy, dim, dx);
        return dx;
    }, Release());
    m.def("cuda_max_backward", [](const at::shape_t& shape, int dim,
                                  const Tensor& index, const Tensor& dy) {
        require(dy.device().is_cuda() && index.device() == dy.device()
                && index.type() == DType::Int64 && !at::is_integer(dy.type())
                && dim >= 0 && dim < int(shape.size()) && shape[dim] > 0,
                "Invalid max backward inputs");
        auto reduced = shape;
        reduced[dim] = 1;
        require(index.get_shape() == reduced && dy.get_shape() == reduced, "Invalid max gradient shape");
        Tensor dx(shape, dy.type(), dy.device());
        dx.fill_(0.f);
        gpu::scatter_max_indices(dx, dim, index, dy);
        return dx;
    }, Release());

    m.def("cuda_layer_norm", [](const Tensor& x, const Tensor* w, const Tensor* b, float eps) {
        check_norm(x, w, b);
        require(eps >= 0, "Invalid LayerNorm epsilon");
        auto y = x.empty_like();
        Tensor mean({x.size(0)}, DType::Float32, x.device());
        Tensor rstd = mean.empty_like();
        gpu::layer_norm(x, w, b, eps, y, mean, rstd);
        return std::make_tuple(y, mean, rstd);
    }, Release());
    m.def("cuda_layer_norm_backward", [](const Tensor& x, const Tensor& dy, const Tensor* w,
                                         const Tensor& mean, const Tensor& rstd,
                                         bool need_x, bool need_w, bool need_b) {
        check_norm(x, w, nullptr);
        compatible(x, dy);
        require(!need_w || w, "Missing LayerNorm weight");
        for (const Tensor* stat : {&mean, &rstd}) {
            require(stat->device() == x.device() && stat->type() == DType::Float32
                    && stat->is_contiguous() && stat->numel() == x.size(0), "Invalid LayerNorm statistics");
        }
        OptionalTensor dx, dw, db;
        if (need_w) dw.emplace(at::shape_t{x.size(1)}, x.type(), x.device());
        if (need_b) db.emplace(at::shape_t{x.size(1)}, x.type(), x.device());
        gpu::layer_norm_backward(x, dy.contiguous(), w, mean, rstd, output_if(dx, need_x, x),
                                 dw ? &*dw : nullptr, db ? &*db : nullptr);
        return std::make_tuple(dx, dw, db);
    }, Release());

    m.def("cuda_mse", [](const Tensor& x, const Tensor& target, bool mean) {
        compatible(x, target);
        Tensor loss(at::shape_t{}, DType::Float32, x.device());
        gpu::mse(x.contiguous(), target.contiguous(), mean, loss);
        return loss;
    }, Release());
    m.def("cuda_mse_backward", [](const Tensor& x, const Tensor& target, const Tensor& grad,
                                  bool mean, bool need_x, bool need_target) {
        compatible(x, target);
        require(grad.numel() == 1 && grad.type() == DType::Float32 && grad.device() == x.device(),
                "MSE expects a scalar FP32 upstream gradient");
        OptionalTensor dx, dt;
        gpu::mse_backward(x.contiguous(), target.contiguous(), grad, mean,
                          output_if(dx, need_x, x), output_if(dt, need_target, target));
        return std::make_pair(dx, dt);
    }, Release());
}
