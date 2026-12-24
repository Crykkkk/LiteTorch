#include "ops.h"
#include "gemm_control.h"
#include "graph.h"
#include "runtime.h"
#include "training.h"
#include <climits>
#include <cmath>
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

// Only the loss is public. The projection buffer can therefore become dLogits
// in place. A second backward on a retained graph rematerializes it on demand.
struct VocabLoss {
    Tensor x, table, ids, stats;
    OptionalTensor weight, scores;

    void project() {
        int cols = table.size(0);
        int64_t pitch = (int64_t(cols) + 63) & ~int64_t(63);
        if (pitch * std::max(x.size(0), x.size(1)) > INT_MAX) pitch = cols;
        if (x.type() == DType::Float32 && cols == pitch) {
            weight = table;
            scores = at::matmul(x, table.transpose(0, 1));
            return;
        }
        // Padding never participates in softmax.
        weight.emplace(at::shape_t{int(pitch), x.size(1)}, x.type(), x.device());
        weight->narrow(0, 0, cols).copy_(table);
        if (cols < pitch) weight->narrow(0, cols, int(pitch) - cols).fill_(0);
        scores = at::matmul(x, weight->transpose(0, 1));
    }

    std::pair<Tensor, Tensor> backward(const Tensor& grad) {
        require(grad.device() == x.device() && grad.type() == DType::Float32
                && grad.numel() == x.size(0), "Invalid vocabulary loss gradient");
        if (!scores) project();
        int cols = table.size(0);
        // Release the table before dW. The fallback casts only after dz dies.
        auto gradients = [&] {
            auto dz = *scores;
            scores.reset();
            auto valid = dz.narrow(1, 0, cols);
            at::cuda::cross_entropy_backward(valid, ids, stats, grad.contiguous(), valid);
            if (cols < dz.size(1)) dz.narrow(1, cols, dz.size(1) - cols).fill_(0);
            auto dx = at::matmul(dz, *weight);
            weight.reset();
            auto dw = at::cuda::vocab_weight_grad(dz, x).narrow(0, 0, cols);
            return std::make_pair(dx, dw);
        };
        auto [dx, dw] = gradients();
        return {dx, dw.cast(DType::Float32)};
    }
};

std::pair<Tensor, VocabLoss> vocab_loss(const Tensor& x, const Tensor& table, const Tensor& targets) {
    require(x.device().is_cuda() && x.dim() == 2 && x.numel() > 0
            && (x.type() == DType::Float32 || x.type() == DType::Float16 || x.type() == DType::BFloat16)
            && table.device() == x.device() && table.type() == DType::Float32
            && table.dim() == 2 && table.size(0) > 0 && table.size(1) == x.size(1)
            && targets.device() == x.device() && targets.numel() == x.size(0),
            "Invalid vocabulary projection inputs");
    int rows = x.size(0), cols = table.size(0);
    VocabLoss state{x, table, Tensor({rows}, DType::Int32, x.device()),
                    Tensor({rows, 2}, DType::Float32, x.device()), {}, {}};
    at::cuda::prepare_indices(targets, cols, state.ids);
    state.project();
    Tensor losses({rows}, DType::Float32, x.device());
    at::cuda::cross_entropy(state.scores->narrow(1, 0, cols), state.ids, losses, state.stats);
    return {losses, std::move(state)};
}

}  // namespace

void bind_flash(py::module_& m);
void bind_fused(py::module_& m);

void bind_cuda(py::module_& m) {
    namespace gpu = at::cuda;
    using Release = py::call_guard<py::gil_scoped_release>;
    m.def("cuda_graph_ready", &gpu::graph_backend_ready);
    m.def("_capture_adamw", &gpu::capture_adamw);
    py::class_<gpu::StepGraph>(m, "_CudaStepGraph")
        .def(py::init([](const std::vector<Tensor>& inputs, const std::vector<Tensor>& weights,
                         std::optional<float> lr, bool fuse, py::function record) {
            return gpu::StepGraph(inputs, weights, lr, fuse, [&] { return record().cast<std::vector<Tensor>>(); });
        }))
        .def("replay", &gpu::StepGraph::replay, Release())
        .def("stats", &gpu::StepGraph::stats);
    bind_flash(m);
    bind_fused(m);
    py::class_<VocabLoss>(m, "_VocabLoss").def("backward", &VocabLoss::backward);
    m.def("cuda_vocab_loss", &vocab_loss, Release());
    m.def("cuda_begin_gemm_tuning", &gpu::begin_gemm_tuning);
    m.def("cuda_rank_gemm_tuning", &gpu::rank_gemm_tuning);
    m.def("cuda_finish_gemm_tuning", &gpu::finish_gemm_tuning);
    m.def("cuda_clear_gemm_cache", &gpu::clear_gemm_cache);
    m.def("cuda_gemm_plans", &gpu::gemm_plans);
    m.def("cuda_set_matmul_backend", &gpu::set_matmul_backend);
    m.def("cuda_start_gemm_trace", &gpu::start_gemm_trace);
    m.def("cuda_finish_gemm_trace", &gpu::finish_gemm_trace, Release());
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

    m.def("cuda_attention_softmax", [](const Tensor& x, const Tensor& mask, float scale,
                                       OptionalTensor dy, OptionalTensor stats) {
        require(x.device().is_cuda() && x.dim() == 4 && x.numel() && x.is_contiguous()
                && !at::is_integer(x.type()) && x.size(-2) == x.size(-1) && x.size(-1) <= 1024
                && mask.device() == x.device() && mask.type() == DType::Float32
                && mask.dim() == 2 && mask.size(0) == x.size(-1) && mask.size(1) == x.size(-1)
                && mask.is_contiguous() && bool(dy) == bool(stats), "Invalid attention softmax inputs");
        int rows = x.numel() / x.size(-1);
        if (dy) {
            compatible(x, *dy);
            require(dy->is_contiguous() && stats->device() == x.device()
                    && stats->type() == DType::Float32 && stats->is_contiguous()
                    && stats->numel() == 2LL * rows, "Invalid attention softmax gradients");
        } else {
            stats.emplace(at::shape_t{rows, 2}, DType::Float32, x.device());
        }
        auto out = x.empty_like();
        gpu::attention_softmax(x, mask, scale, dy ? &*dy : nullptr, *stats, out);
        return std::make_pair(out, *stats);
    }, Release());
    m.def("cuda_cross_entropy", [](const Tensor& x, const Tensor& target) {
        require(x.device().is_cuda() && x.dim() == 2 && x.numel() > 0 && x.is_contiguous()
                && !at::is_integer(x.type()) && target.device() == x.device()
                && target.numel() == x.size(0), "Invalid cross entropy inputs");
        Tensor ids({x.size(0)}, DType::Int32, x.device());
        gpu::prepare_indices(target, x.size(1), ids);
        Tensor loss({x.size(0)}, DType::Float32, x.device());
        Tensor stats({x.size(0), 2}, DType::Float32, x.device());
        gpu::cross_entropy(x, ids, loss, stats);
        return std::make_tuple(loss, ids, stats);
    }, Release());
    m.def("cuda_cross_entropy_backward", [](const Tensor& x, const Tensor& ids,
                                            const Tensor& stats, const Tensor& grad) {
        require(x.device().is_cuda() && x.dim() == 2 && x.numel() > 0 && x.is_contiguous()
                && !at::is_integer(x.type()), "Invalid cross entropy logits");
        int rows = x.size(0), cols = x.size(1);
        require(ids.device() == x.device() && ids.type() == DType::Int32 && ids.is_contiguous()
                && ids.numel() == rows && stats.device() == x.device() && stats.is_contiguous()
                && stats.type() == DType::Float32 && stats.numel() == 2LL * rows
                && stats.get_offset() % 2 == 0 && grad.device() == x.device()
                && grad.type() == DType::Float32 && grad.numel() == rows,
                "Invalid cross entropy backward inputs");
        // A view with an aligned physical row pitch lets both projection gradients
        // use 128-bit loads, even when the vocabulary ends in a partial tile.
        int64_t pitch = (int64_t(cols) + 63) & ~int64_t(63);
        if (cols < 1024 || pitch * rows > INT_MAX) pitch = cols;
        Tensor buffer({rows, int(pitch)}, x.type(), x.device());
        auto dx = pitch == cols ? buffer : buffer.narrow(1, 0, cols);
        gpu::cross_entropy_backward(x, ids, stats, grad.contiguous(), dx);
        return dx;
    }, Release());

    m.def("cuda_squared_norm", [](const std::vector<Tensor>& grads, float scale) {
        require(!grads.empty(), "Expected at least one gradient");
        for (const auto& x : grads) {
            require(x.device().is_cuda() && x.device() == grads.front().device()
                    && x.type() == DType::Float32 && x.is_contiguous(),
                    "Expected contiguous FP32 gradients on the same GPU");
        }
        return gpu::squared_norm(grads, scale);
    }, Release());
    m.def("cuda_adamw_", [](const Tensor& p, const Tensor& g, const Tensor& m, const Tensor& v,
                            double lr, double beta1, double beta2, double eps, double decay,
                            int64_t step, float grad_scale) {
        require(step > 0 && p.type() == DType::Float32 && p.is_contiguous(),
                "Expected a contiguous FP32 parameter and a positive step");
        for (const Tensor* t : {&g, &m, &v}) {
            compatible(p, *t);
            require(t->is_contiguous(), "AdamW requires contiguous FP32 gradients and moments");
        }
        if (!p.numel()) return;
        const Tensor* inputs[] = {&p, &m, &v, &g};
        for (int i = 0; i < 3; ++i)
            for (int j = i + 1; j < 4; ++j)
                require(!inputs[i]->get_storage().shares(inputs[j]->get_storage()),
                        "AdamW parameters, gradients and moments must not alias");
        gpu::adamw(p, g, m, v, {float(beta1), float(beta2), float(1 - beta1), float(1 - beta2),
                   float(1 - std::pow(beta1, step)), float(1 - std::pow(beta2, step)),
                   float(eps), float(lr), float(1 - lr * decay), grad_scale});
        for (const Tensor* t : {&p, &m, &v}) t->get_storage().mark_written();
    }, Release());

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
            auto fn = use_blas ? gpu::cublas_gemm : gpu::native_gemm;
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
