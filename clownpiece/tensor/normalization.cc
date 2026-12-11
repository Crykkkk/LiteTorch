#include "autograd.h"
#include "cpu.h"
#ifdef LT_WITH_CUDA
#include "cuda/ops.h"
#include "cuda/training.h"
#endif
#include <cmath>

namespace at::autograd {
namespace {

void normalize_cpu(const Tensor& x, const Tensor* weight, const Tensor* bias,
                   float eps, Tensor& y, Tensor& mean, Tensor& inv_std) {
    const int width = x.size(1);
    const float* w = weight ? weight->data() : nullptr;
    const float* b = bias ? bias->data() : nullptr;
    parallel_detail::parallel_for(0, x.size(0), [&](size_t i) {
        const auto* src = x.data() + i * width;
        float* dst = y.data() + i * width;
        // Center before squaring to avoid catastrophic cancellation. Pairwise
        // partial sums also shorten the dependency chain for wide rows.
        double sums[4] = {};
        for (int j = 0; j < width; ++j) sums[j%4] += src[j];
        const float mu = float((sums[0]+sums[1]+sums[2]+sums[3]) / width);
        double squares[4] = {};
        for (int j = 0; j < width; ++j) {
            const double d = double(src[j]) - mu;
            squares[j%4] += d*d;
        }
        const float inv = 1.f / std::sqrt(float((squares[0]+squares[1]+squares[2]+squares[3]) / width) + eps);
        mean.data()[i] = mu;
        inv_std.data()[i] = inv;
        if (w) {
            for (int j = 0; j < width; ++j) dst[j] = (src[j]-mu) * inv * w[j] + b[j];
        } else {
            for (int j = 0; j < width; ++j) dst[j] = (src[j]-mu) * inv;
        }
    }, std::max(2, 32768 / width));
}

void normalize_grad_cpu(const Tensor& x, const Tensor& dy, const Tensor* weight,
                        const Tensor& mean, const Tensor& inv_std, Tensor* dx, Tensor* dw, Tensor* db) {
    const int width = x.size(1);
    const float* w = weight ? weight->data() : nullptr;
    if (dw) dw->fill_(0);
    if (db) db->fill_(0);
    for (int i = 0; i < x.size(0); ++i) {
        const float* src = x.data() + i * width;
        const float* grad = dy.data() + i * width;
        const float mu = mean.data()[i], inv = inv_std.data()[i];
        if (dw) {
            float* scale = dw->data();
            for (int j = 0; j < width; ++j) scale[j] += grad[j] * ((src[j] - mu) * inv);
        }
        if (db) {
            float* shift = db->data();
            for (int j = 0; j < width; ++j) shift[j] += grad[j];
        }
        if (!dx) continue;
        float* dst = dx->data() + i * width;
        double sum = 0, dot = 0;
        for (int j = 0; j < width; ++j) {
            float g = w ? grad[j] * w[j] : grad[j];
            dst[j] = g;
            sum += g;
            dot += g * ((src[j] - mu) * inv);
        }
        const float avg = float(sum / width), coeff = float(dot / width);
        for (int j = 0; j < width; ++j)
            dst[j] = inv * (dst[j] - avg - ((src[j]-mu) * inv) * coeff);
    }
}

}  // namespace

Tensor layer_norm(const std::vector<Tensor>& args, int width, float eps, Rule* rule) {
    const auto& input = args.front();
    if (width <= 0 || input.numel() % width || !(eps >= 0) || is_integer(input.type()) ||
        (input.device() == Device::CPU && input.type() != DType::Float32))
        throw std::invalid_argument("Invalid LayerNorm input");
    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i].device() != input.device() || args[i].type() != input.type() ||
            args[i].dim() != 1 || args[i].size(0) != width)
            throw std::invalid_argument("Invalid LayerNorm affine parameter");
    }
    const int rows = input.numel() / width;
    Tensor x = input.contiguous().view({rows, width});
    Tensor y = x.empty_like();
    Tensor mean({rows}, DType::Float32, x.device());
    Tensor inv_std = mean.empty_like();
    Grad w, b;
    if (args.size() == 3) {
        w = args[1].contiguous();
        b = args[2].contiguous();
    }
#ifdef LT_WITH_CUDA
    if (x.device().is_cuda())
        cuda::layer_norm(x, w ? &*w : nullptr, b ? &*b : nullptr, eps, y, mean, inv_std);
    else
#endif
        normalize_cpu(x, w ? &*w : nullptr, b ? &*b : nullptr, eps, y, mean, inv_std);
    if (rule) {
        rule->saved.emplace_back(x);
        rule->saved.emplace_back(mean);
        rule->saved.emplace_back(inv_std);
        if (w && rule->needs(0)) rule->saved.emplace_back(*w);
    }
    return y.view(input.get_shape());
}

Grads layer_norm_backward(const Rule& rule, const Tensor& grad) {
    const auto& saved = rule.saved;
    const Tensor& x = saved[0].tensor;
    const auto& mean = saved[1].tensor;
    const auto& inv_std = saved[2].tensor;
    const Tensor* weight = saved.size() > 3 ? &saved[3].tensor : nullptr;
    Tensor dy = grad.contiguous().view(x.get_shape());
    Grads result(rule.inputs.size());
    auto allocate = [&](size_t i) -> Tensor* {
        if (!rule.needs(i)) return nullptr;
        const auto& shape = i == 0 ? x.get_shape() : rule.inputs[i].shape;
        return &result[i].emplace(shape, x.type(), x.device());
    };
    Tensor* dx = allocate(0);
    Tensor* dw = allocate(1);
    Tensor* db = allocate(2);
#ifdef LT_WITH_CUDA
    if (x.device().is_cuda())
        cuda::layer_norm_backward(x, dy, weight, mean, inv_std, dx, dw, db);
    else
#endif
        normalize_grad_cpu(x, dy, weight, mean, inv_std, dx, dw, db);
    if (dx) result[0] = dx->view(rule.inputs[0].shape);
    return result;
}

Tensor gelu(const Tensor& input, Rule* rule) {
#ifdef LT_WITH_CUDA
    if (input.device().is_cuda()) {
        auto x = input.contiguous();
        auto out = x.empty_like();
        cuda::gelu(x, nullptr, out);
        if (rule) rule->saved.emplace_back(x);
        return out;
    }
#endif
    if (input.device().is_cuda() || input.type() != DType::Float32)
        throw std::invalid_argument("Expected FP32 CPU input");
    Tensor x = input.contiguous();
    Tensor t = x.empty_like();
    const float* src = x.data();
    float* tmp = t.data();
    for (int i = 0; i < x.numel(); ++i)
        tmp[i] = 0.79788456f * src[i] * (1.f + 0.044715f * src[i] * src[i]);
    cpu::tanh_contiguous(t, t);
    if (rule) {
        rule->saved.emplace_back(x);
        rule->saved.emplace_back(t);
    }
    Tensor result = rule ? x.empty_like() : t;
    float* dst = result.data();
    for (int i = 0; i < x.numel(); ++i) dst[i] = 0.5f * src[i] * (1.f + tmp[i]);
    return result;
}

Tensor gelu_backward(const Tensor& x, const Tensor& t, const Tensor& grad) {
    Tensor dy = grad.contiguous();
    Tensor dx = x.empty_like();
#ifdef LT_WITH_CUDA
    if (x.device().is_cuda()) {
        cuda::gelu(x, &dy, dx);
        return dx;
    }
#endif
    const float* src = x.data();
    const float* g = dy.data();
    const float* tanh = t.data();
    float* dst = dx.data();
    for (int i = 0; i < x.numel(); ++i) {
        float v = src[i], a = tanh[i];
        float slope = 0.79788456f * (1.f + 3.f * 0.044715f * v * v);
        dst[i] = 0.5f * g[i] * (1.f + a + v * (1.f - a*a) * slope);
    }
    return dx;
}

}  // namespace at::autograd
