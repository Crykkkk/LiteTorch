#include "autograd.h"
#ifdef LT_WITH_CUDA
#include "cuda/ops.h"
#include "cuda/graph.h"
#endif
#include <numeric>

namespace at::autograd {
namespace {

int rows(const shape_t& shape) {
    int64_t n = 1;
    for (auto it = shape.begin(); it != shape.end() - 1; ++it) {
        n *= *it;
        if (n > INT32_MAX) throw std::overflow_error("Too many projection rows");
    }
    return static_cast<int>(n);
}

Tensor matrix(const Tensor& x) {
    return x.dim() == 2 ? x : x.reshape({rows(x.get_shape()), x.size(-1)});
}

Tensor convert(const Tensor& x, Device device, DType dtype, bool async = false) {
    if (device == Device::CPU) return x.cast(dtype).to(device);
    return x.to(device, async).cast(dtype);
}

Tensor sum_to(Tensor grad, const shape_t& target) {
    if (grad.get_shape() == target) return grad;
    const int extra = grad.dim() - static_cast<int>(target.size());
    if (extra < 0) throw std::invalid_argument("Gradient rank too small");
    // Flatten the whole leading reduction, e.g. [B,T,C] -> [C], to avoid
    // an intermediate tensor and repeated low-precision roundings.
    if (extra > 0 && grad.is_contiguous() && target.size() == 1 && grad.size(-1) == target[0])
        return matrix(grad).sum(0);
    for (int i = 0; i < grad.dim(); ++i) {
        if (i < extra || (target[i-extra] == 1 && grad.size(i) != 1))
            grad = grad.sum(i, true);
    }
    return grad.reshape(target);
}

Tensor projection_dw(const Tensor& x, const Tensor& dy) {
    return matmul(matrix(dy).transpose(0, 1), matrix(x));
}

// The dense attention case only needs a row dot product and one output
// pass. Avoid two full batch x heads x sequence x sequence temporaries.
Tensor softmax_grad_rows(const Tensor& y, const Tensor& grad) {
    Tensor dx = y.empty_like();
    if (!y.numel()) return dx;
    const int width = y.size(-1);
    const float* prob = y.data();
    const float* upstream = grad.data();
    float* output = dx.data();
    parallel_detail::parallel_for(0, y.numel() / width, [&](size_t row) {
        const float* p = prob + row * width;
        const float* g = upstream + row * width;
        float* dst = output + row * width;
        float sums[8] = {};
        int i = 0;
        for (; i <= width-8; i += 8)
            for (int j = 0; j < 8; ++j) sums[j] += p[i+j] * g[i+j];
        float dot = 0;
        for (auto value : sums) dot += value;
        for (; i < width; ++i) dot += p[i] * g[i];
        for (i = 0; i < width; ++i) dst[i] = p[i] * (g[i]-dot);
    }, std::max(2, 32768 / width));
    return dx;
}

Grads matmul_backward(const Rule& r, const Tensor& grad) {
    const auto& left = r.inputs[0];
    const auto& right = r.inputs[1];
    const bool av = left.shape.size() == 1;
    const bool bv = right.shape.size() == 1;
    Grads result(2);
    Tensor dy = grad;
    if (bv) dy = dy.unsqueeze(-1);
    if (av) dy = dy.unsqueeze(-2);
    if (left.needed) {
        const Tensor& b = r.saved.front().tensor;
        auto dx = matmul(dy, (bv ? b.unsqueeze(-1) : b).transpose(-1,-2));
        result[0] = left.reduce(av ? dx.squeeze(-2) : dx);
    }
    if (right.needed) {
        const Tensor& a = r.saved.back().tensor;
        if (!av && right.shape.size() == 2) {
            // Contract all shared batch dimensions in one GEMM. With a
            // transposed weight produce its gradient in parameter order.
            if (r.dims[0]) result[1] = projection_dw(a, dy).transpose(0,1);
            else result[1] = matmul(matrix(a).transpose(0,1), matrix(dy));
        } else {
            auto dw = matmul((av ? a.unsqueeze(0) : a).transpose(-1,-2), dy);
            result[1] = right.reduce(bv ? dw.squeeze(-1) : dw);
        }
    }
    return result;
}

}  // namespace

Tensor Input::reduce(Tensor grad) const {
    return convert(sum_to(grad, shape), device, dtype);
}

void Rule::validate(const std::string& name) const {
    for (const auto& value : saved) {
        if (value.tensor.get_storage().version() != value.version)
            throw std::runtime_error(name + " backward: a saved tensor was modified in-place");
    }
}

Tensor linear(const Tensor& x, const Tensor& weight, const Tensor& bias) {
    if (!x.dim() || weight.dim() != 2 || bias.dim() != 1 || weight.size(0) != bias.size(0) ||
        weight.size(1) != x.size(-1) || weight.device() != x.device() || bias.device() != x.device() ||
        weight.type() != x.type() || bias.type() != x.type() || is_integer(x.type()))
        throw std::invalid_argument("Linear expects matching input, matrix weight and vector bias");
    auto shape = x.get_shape();
    shape.back() = weight.size(0);
    auto a = matrix(x);
    auto b = weight.transpose(0,1);
    auto c = bias.contiguous();
#ifdef LT_WITH_CUDA
    if (x.device().is_cuda()) {
        Tensor out({a.size(0), b.size(1)}, x.type(), x.device());
        cuda::gemm_bias(a, b, c, out);
        return out.view(shape);
    }
#endif
    auto out = matmul(a, b);
    if (x.type() != DType::Float32) return (out + c).view(shape);
    const int width = weight.size(0);
    // Own the GEMM destination: a bias epilogue needs no second allocation.
    if (width && out.numel()) {
        float* dst = out.data();
        const float* add = c.data();
        for (int row = 0; row < a.size(0); ++row)
            for (int j = 0; j < width; ++j) dst[row*width+j] += add[j];
    }
    return out.view(shape);
}

Tensor Rule::forward(const std::vector<Tensor>& args) {
    const Tensor& x = args[0];
    auto save_output = [&](const Tensor& result) {
        saved.emplace_back(result);
        return result;
    };
    switch (op) {
        case Op::Add: return x + args[1];
        case Op::Sub: return x - args[1];
        case Op::Mul:
        case Op::Div:
        case Op::MatMul:
        case Op::Linear: {
            const auto& b = args[1];
            if (needs(0) || (op == Op::Div && needs(1))) saved.emplace_back(b);
            if (needs(1)) saved.emplace_back(x);
            if (op == Op::Mul) return x * b;
            if (op == Op::Div) return x / b;
            if (op == Op::Linear) return linear(x, b, args[2]);
            dims = {b.dim() == 2 && b.get_stride()[0] == 1};
            return matmul(x, b);
        }
        case Op::Neg: return -x;
        case Op::Tanh: return save_output(x.tanh());
        case Op::Log: saved.emplace_back(x); return x.log();
        case Op::Exp: return save_output(x.exp());
        case Op::Sqrt: return save_output(x.sqrt());
        case Op::Pow: saved.emplace_back(x); return x.pow(scalar);
        case Op::Transpose: return x.transpose(dims[0], dims[1]);
        case Op::Reshape: return x.reshape(dims);
        case Op::View: return x.view(dims);
        case Op::Contiguous: return x.contiguous();
        case Op::Clone: return x.clone();
        case Op::BroadcastTo: return x.broadcast_to(dims);
        case Op::Squeeze: return x.squeeze(dims[0]);
        case Op::Unsqueeze: return x.unsqueeze(dims[0]);
        case Op::Softmax: return save_output(x.softmax(dims[0]));
        case Op::Mean: return x.mean(dims[0], keepdims);
        case Op::Sum: {
            if (dims.empty()) return x.clone();
            if (int(dims.size()) == x.dim() && x.device().is_cuda() && x.is_contiguous()) {
                Tensor out = x.view({x.numel()}).sum(0);
                return keepdims ? out.view(shape_t(x.dim(), 1)) : out;
            }
            Tensor out = x;
            for (auto it = dims.rbegin(); it != dims.rend(); ++it) out = out.sum(*it, keepdims);
            return out;
        }
        case Op::IndexedRead: {
            auto [out, ids] = indexed_read(x, args[1], dims[0], mode);
            saved.emplace_back(ids);
            return out;
        }
        case Op::Cast:
#ifdef LT_WITH_CUDA
            if (dtype == DType::BFloat16 && device == x.device() && x.dim() == 2) {
                if (auto w = cuda::projection_buffer(x)) return *w;
            }
#endif
            return convert(x, device, dtype, non_blocking);
        case Op::LayerNorm: return layer_norm(args, dims[0], scalar, this);
        case Op::GELU: return gelu(x, this);
    }
    throw std::logic_error("Missing native forward rule");
}

// A tied LM head often reaches the embedding leaf first. Scatter the lookup
// contribution into its exclusively owned projection gradient. For GPT-2 this
// avoids a second 50,257 x 768 tensor, a zero-fill and a full-table addition.
bool Rule::add_embedding_grad(const Tensor& grad, Tensor& destination) const {
    if (mode != IndexMode::Embedding || destination.type() != DType::Float32 ||
        grad.type() != DType::Float32 || destination.device() != grad.device() ||
        !destination.get_storage().unique() || !destination.is_contiguous() ||
        destination.get_shape() != inputs[0].shape)
        return false;
    const auto& ids = saved.front().tensor;
    if (ids.numel() == 0) return true;
    destination.get_storage().mark_written();
#ifdef LT_WITH_CUDA
    if (grad.device().is_cuda()) {
        cuda::indexed_backward(grad, ids, 0, mode, destination, true);
        return true;
    }
#endif
    const int width = destination.size(1);
    const Tensor values = grad.contiguous();
    const auto* indices = static_cast<const int32_t*>(ids.get_storage().host()) + ids.get_offset();
    for (int row = 0; row < ids.numel(); ++row) {
        float* dst = destination.data() + size_t(indices[row]) * width;
        const float* src = values.data() + size_t(row) * width;
        for (int i = 0; i < width; ++i) dst[i] += src[i];
    }
    return true;
}

Grads Rule::backward(const Tensor& grad) const {
    const Input& x = inputs[0];
    Grads result(inputs.size());
    const auto first = [&]() -> const Tensor& { return saved.front().tensor; };
    const auto last = [&]() -> const Tensor& { return saved.back().tensor; };
    switch (op) {
        case Op::Add:
        case Op::Sub:
            if (needs(0)) result[0] = x.reduce(grad);
            if (needs(1)) result[1] = inputs[1].reduce(op == Op::Add ? grad : -grad);
            break;
        case Op::Mul:
            if (needs(0)) result[0] = x.reduce(grad * first());
            if (needs(1)) result[1] = inputs[1].reduce(grad * last());
            break;
        case Op::Div:
            if (needs(0)) result[0] = x.reduce(grad / first());
            if (needs(1)) result[1] = inputs[1].reduce(-grad * last() / first().pow(2));
            break;
        case Op::MatMul: return matmul_backward(*this, grad);
        case Op::Linear:
            if (needs(0)) result[0] = matmul(matrix(grad), first()).view(x.shape);
            if (needs(1)) {
#ifdef LT_WITH_CUDA
                // dX was the last reader of this private BF16 weight.
                if (needs(0) && cuda::recycled_buffer(first())) {
                    result[1] = first();
                    cuda::gemm(matrix(grad).transpose(0, 1), matrix(last()), *result[1]);
                } else
#endif
                result[1] = projection_dw(last(), grad);
            }
            if (needs(2)) result[2] = matrix(grad).sum(0);
            break;
        case Op::Neg: result[0] = -grad; break;
        case Op::Log: result[0] = grad / first(); break;
        case Op::Exp: result[0] = grad * first(); break;
        case Op::Sqrt: result[0] = grad / (Tensor(2.f) * first()); break;
        case Op::Pow:
            result[0] = scalar == 0.f ? grad.zeros_like() : grad * Tensor(scalar) * first().pow(scalar - 1.f);
            break;
        case Op::Transpose: result[0] = grad.transpose(dims[0], dims[1]); break;
        case Op::Clone:
        case Op::Contiguous: result[0] = grad; break;
        case Op::Reshape:
        case Op::View:
        case Op::Squeeze:
        case Op::Unsqueeze: result[0] = grad.reshape(x.shape); break;
        case Op::BroadcastTo: result[0] = x.reduce(grad); break;
        case Op::Mean:
        case Op::Sum: {
            Tensor dy = grad;
            if (!keepdims) for (int dim : dims) dy = dy.unsqueeze(dim);
            if (op == Op::Mean) dy = dy / Tensor(float(x.shape[dims[0]]));
            result[0] = dy.broadcast_to(x.shape);
            break;
        }
        case Op::Softmax:
        case Op::Tanh: {
            const auto& y = first();
#ifdef LT_WITH_CUDA
            if (y.device().is_cuda()) {
                Tensor dx = y.empty_like();
                if (op == Op::Softmax) cuda::softmax_backward(y, grad, dims[0], dx);
                else cuda::tanh_backward(y.contiguous(), grad, dx);
                result[0] = dx;
                break;
            }
#endif
            if (op == Op::Tanh) result[0] = grad * (Tensor(1.f) - y.pow(2));
            else if (dims[0] == y.dim() - 1 && y.type() == DType::Float32 &&
                     y.is_contiguous() && grad.is_contiguous())
                result[0] = softmax_grad_rows(y, grad);
            else result[0] = y * (grad - (grad * y).sum(dims[0], true));
            break;
        }
        case Op::IndexedRead:
            result[0] = indexed_backward(grad, first(), x.shape, dims[0], mode);
            break;
        case Op::Cast: result[0] = convert(grad, x.device, x.dtype); break;
        case Op::LayerNorm: return layer_norm_backward(*this, grad);
        case Op::GELU: result[0] = gelu_backward(first(), last(), grad); break;
    }
    return result;
}

}  // namespace at::autograd
