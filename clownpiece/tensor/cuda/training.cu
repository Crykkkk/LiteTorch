#include "common.cuh"
#include "training.h"
#include <algorithm>
#include <climits>
#include <math_constants.h>

namespace at::cuda {
namespace {

constexpr int threads = 256;

template<class F>
void floating_type(DType dtype, F op) {
    switch (dtype) {
        case DType::Float32: return op(static_cast<float*>(nullptr));
        case DType::Float16: return op(static_cast<__half*>(nullptr));
        case DType::BFloat16: return op(static_cast<__nv_bfloat16*>(nullptr));
        default: throw std::invalid_argument("Expected a floating-point tensor");
    }
}

template<class T, int width>
struct alignas(sizeof(T) * width) Pack {
    T lanes[width];
};

template<class T, int width, bool broadcast>
__global__ void tanh_grad(const T* y, const T* dy, T* dx, int n) {
    unsigned i = (blockDim.x * blockIdx.x + threadIdx.x) * width;
    if (i >= n) return;
    if (i + width <= n) {
        using V = Pack<T, width>;
        auto value = *reinterpret_cast<const V*>(y + i);
        V grad;
        if constexpr (!broadcast) grad = *reinterpret_cast<const V*>(dy + i);
        #pragma unroll
        for (int j = 0; j < width; ++j) {
            float v = float(value.lanes[j]);
            float g = broadcast ? float(dy[0]) : float(grad.lanes[j]);
            value.lanes[j] = T(g * fmaf(-v, v, 1.f));
        }
        *reinterpret_cast<V*>(dx + i) = value;
    } else {
        for (; i < n; ++i) {
            float v = float(y[i]);
            dx[i] = T(float(dy[broadcast ? 0 : i]) * fmaf(-v, v, 1.f));
        }
    }
}

__device__ float block_sum(float value) {
    __shared__ float warps[threads / 32];
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    #pragma unroll
    for (int i = 16; i; i /= 2) value += __shfl_down_sync(0xffffffff, value, i);
    if (lane == 0) warps[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = lane < threads / 32 ? warps[lane] : 0.f;
        #pragma unroll
        for (int i = threads / 64; i; i /= 2) value += __shfl_down_sync(0xffffffff, value, i);
    }
    return value;
}

// Only one FP32 partial per CTA is materialized. Scaling after the final
// reduction avoids both half overflow and rounding each squared residual.
template<class T, bool residual>
__global__ void loss_reduce(const T* x, const T* target, unsigned n, float scale, float* out) {
    unsigned start = blockIdx.x * threads + threadIdx.x;
    unsigned step = gridDim.x * threads;
    float acc[4] = {};
    for (unsigned i = start; i < n; i += 4 * step) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned k = i + j * step;
            if (k < n) {
                float v = float(x[k]);
                if constexpr (residual) {
                    v -= float(target[k]);
                    acc[j] = fmaf(v, v, acc[j]);
                } else {
                    acc[j] += v;
                }
            }
        }
    }
    float sum = block_sum((acc[0] + acc[1]) + (acc[2] + acc[3]));
    if (threadIdx.x == 0) out[blockIdx.x] = sum * scale;
}

template<class T>
__global__ void loss_grad(const T* x, const T* target, const float* grad, int n,
                          float factor, T* dx, T* dt) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = (factor * grad[0]) * (float(x[i]) - float(target[i]));
    if (dx) dx[i] = T(g);
    if (dt) dt[i] = T(-g);
}

struct PatchLayout {
    int channels, h, w, kh, kw, top, left, oh, ow;
};

template<class T, bool fold>
__global__ void patch_kernel(const T* src, T* out, int n, PatchLayout p) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int area = p.kh * p.kw;
    int patch = p.channels * area;
    if constexpr (!fold) {
        int k = i % patch;
        int pos = i / patch;
        int x = pos % p.ow - p.left + k % p.kw;
        int y = (pos / p.ow) % p.oh - p.top + (k / p.kw) % p.kh;
        int plane = (pos / p.ow / p.oh) * p.channels + k / area;
        out[i] = unsigned(x) < unsigned(p.w) && unsigned(y) < unsigned(p.h)
            ? src[(plane * p.h + y) * p.w + x] : T(0.f);
    } else {
        // Gather per image element: overlapping patches need no atomic writes.
        int plane = i / p.w / p.h;
        int batch = plane / p.channels;
        int channel = plane % p.channels;
        int x = i % p.w;
        int y = (i / p.w) % p.h;
        float sum = 0;
        for (int ky = 0; ky < p.kh; ++ky) {
            int row = y - ky + p.top;
            if (unsigned(row) >= unsigned(p.oh)) continue;
            for (int kx = 0; kx < p.kw; ++kx) {
                int col = x - kx + p.left;
                if (unsigned(col) >= unsigned(p.ow)) continue;
                int pos = (batch * p.oh + row) * p.ow + col;
                sum += float(src[pos * patch + channel * area + ky * p.kw + kx]);
            }
        }
        out[i] = T(sum);
    }
}

}  // namespace

void tanh_backward(const Tensor& y, const Tensor& dy, Tensor& dx) {
    if (!y.numel()) return;
    auto queue = stream(y.device());
    bool broadcast = true;
    for (int i = 0; i < dy.dim(); ++i)
        if (dy.size(i) > 1 && dy.get_stride()[i]) broadcast = false;
    const auto grad = broadcast ? dy : dy.contiguous();
    floating_type(y.type(), [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        auto* src = ptr<T>(y);
        auto* g = ptr<T>(grad);
        auto* dst = ptr<T>(dx);
        constexpr int lanes = 16 / sizeof(T);
        unsigned n = y.numel();
        unsigned blocks = (n + threads * lanes - 1) / (threads * lanes);
        auto align = uintptr_t(src) | uintptr_t(dst) | (broadcast ? 0 : uintptr_t(g));
        if (align % 16) {
            blocks = (n + threads - 1) / threads;
            if (broadcast) tanh_grad<T, 1, true><<<blocks, threads, 0, queue>>>(src, g, dst, n);
            else tanh_grad<T, 1, false><<<blocks, threads, 0, queue>>>(src, g, dst, n);
        } else if (broadcast) {
            tanh_grad<T, lanes, true><<<blocks, threads, 0, queue>>>(src, g, dst, n);
        } else {
            tanh_grad<T, lanes, false><<<blocks, threads, 0, queue>>>(src, g, dst, n);
        }
    });
    check_launch("tanh backward");
}

void mse(const Tensor& x, const Tensor& target, bool mean, Tensor& loss) {
    auto queue = stream(x.device());
    unsigned n = x.numel();
    int blocks = std::max(1, std::min(1024, int((n + 4 * threads - 1) / (4 * threads))));
    Tensor scratch = blocks == 1 ? loss : Tensor({blocks}, DType::Float32, x.device());
    float scale = mean ? 1.f / float(n) : 1.f;
    floating_type(x.type(), [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        loss_reduce<T, true><<<blocks, threads, 0, queue>>>(ptr<T>(x), ptr<T>(target), n,
            blocks == 1 ? scale : 1.f, ptr<float>(scratch));
    });
    check_launch("MSE partials");
    if (blocks > 1) {
        loss_reduce<float, false><<<1, threads, 0, queue>>>(ptr<float>(scratch), nullptr,
                                                            blocks, scale, ptr<float>(loss));
        check_launch("MSE final reduction");
    }
}

void mse_backward(const Tensor& x, const Tensor& target, const Tensor& grad, bool mean,
                  Tensor* dx, Tensor* dt) {
    if (!x.numel() || (!dx && !dt)) return;
    auto queue = stream(x.device());
    unsigned blocks = (unsigned(x.numel()) + threads - 1) / threads;
    floating_type(x.type(), [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        loss_grad<<<blocks, threads, 0, queue>>>(ptr<T>(x), ptr<T>(target), ptr<float>(grad),
            x.numel(), mean ? 2.f / x.numel() : 2.f, dx ? ptr<T>(*dx) : nullptr, dt ? ptr<T>(*dt) : nullptr);
    });
    check_launch("MSE backward");
}

void patches(const Tensor& input, Tensor& output, int kh, int kw, int top, int left,
             int oh, int ow, bool fold) {
    if (!output.numel()) return;
    auto queue = stream(input.device());
    const Tensor& image = fold ? output : input;
    PatchLayout layout{image.size(1), image.size(2), image.size(3), kh, kw, top, left, oh, ow};
    unsigned blocks = (unsigned(output.numel()) + threads - 1) / threads;
    floating_type(input.type(), [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        if (fold) patch_kernel<T, true><<<blocks, threads, 0, queue>>>(
            ptr<T>(input), ptr<T>(output), output.numel(), layout);
        else patch_kernel<T, false><<<blocks, threads, 0, queue>>>(
            ptr<T>(input), ptr<T>(output), output.numel(), layout);
    });
    check_launch("image patches");
}

namespace {

template<class T, bool backward>
__global__ void gelu_kernel(const T* x, const T* dy, T* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = float(x[i]);
    float v2 = v * v;
    float t = tanhf(0.79788456f * v * fmaf(0.044715f, v2, 1.f));
    if constexpr (backward) {
        float slope = 0.79788456f * fmaf(3.f * 0.044715f, v2, 1.f);
        out[i] = T(0.5f * float(dy[i]) * (1.f + t + v * fmaf(-t, t, 1.f) * slope));
    } else {
        out[i] = T(0.5f * v * (1.f + t));
    }
}

__device__ float block_max(float maximum) {
    __shared__ float partial[threads / 32];
    __shared__ float peak;
    #pragma unroll
    for (int d = 16; d; d >>= 1)
        maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, d));
    if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = maximum;
    __syncthreads();
    if (threadIdx.x < 32) {
        maximum = threadIdx.x < threads / 32 ? partial[threadIdx.x] : -CUDART_INF_F;
        #pragma unroll
        for (int d = threads / 64; d; d >>= 1)
            maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, d));
        if (threadIdx.x == 0) peak = maximum;
    }
    __syncthreads();
    return peak;
}

// One CTA per attention row. Keep logits in registers through normalization.
// The backward pass reconstructs FP32 probabilities from two scalars per row,
// so no dense FP32 probability matrix needs to survive the forward pass.
template<class T, bool Backward, int Items>
__global__ void attention_row(const T* x, const float* mask, const T* dy, T* out,
                              float* stats, unsigned width, float scale) {
    unsigned row = blockIdx.x;
    unsigned start = row * width;
    unsigned mask_start = (row % width) * width;
    float v[Items], g[Items];
    float maximum = -CUDART_INF_F;
    #pragma unroll
    for (unsigned j = 0; j < Items; ++j) {
        unsigned i = j * threads + threadIdx.x;
        v[j] = i < width ? fmaf(float(x[start + i]), scale, mask[mask_start + i]) : -CUDART_INF_F;
        if constexpr (Backward) g[j] = i < width ? float(dy[start + i]) : 0.f;
        else maximum = fmaxf(maximum, v[j]);
    }
    if constexpr (Backward) maximum = stats[2 * row];
    else maximum = block_max(maximum);
    float sum = 0;
    float inv = 0;
    if constexpr (Backward) inv = stats[2 * row + 1];
    #pragma unroll
    for (unsigned j = 0; j < Items; ++j) {
        v[j] = expf(v[j] - maximum);
        if constexpr (Backward) {
            v[j] *= inv;
            sum = fmaf(g[j], v[j], sum);
        } else {
            sum += v[j];
        }
    }
    __shared__ float reduced;
    float total = block_sum(sum);
    if (threadIdx.x == 0) {
        if constexpr (Backward) reduced = total;
        else {
            reduced = 1.f / total;
            stats[2 * row] = maximum;
            stats[2 * row + 1] = reduced;
        }
    }
    __syncthreads();
    #pragma unroll
    for (unsigned j = 0; j < Items; ++j) {
        unsigned i = j * threads + threadIdx.x;
        if (i < width) {
            if constexpr (Backward) out[start + i] = T((g[j] - reduced) * v[j] * scale);
            else out[start + i] = T(v[j] * reduced);
        }
    }
}

template<class T, bool Backward>
void launch_attention(const Tensor& x, const Tensor& mask, float scale, const Tensor* dy,
                      const Tensor& stats, Tensor& out) {
    auto queue = stream(x.device());
    int width = x.size(-1);
    auto run = [&](auto items) {
        attention_row<T, Backward, decltype(items)::value><<<x.numel() / width, threads, 0, queue>>>(
            ptr<T>(x), ptr<float>(mask), dy ? ptr<T>(*dy) : nullptr, ptr<T>(out),
            ptr<float>(stats), width, scale);
    };
    if (width <= threads) run(std::integral_constant<int, 1>{});
    else run(std::integral_constant<int, 4>{});
    check_launch("scaled masked softmax");
}

// Each CTA owns a row. Keep the maximum separate from log(sum) so a large
// common shift cannot consume the mantissa of the log normalizer.
template<class T>
__global__ void ce_forward(const T* x, const int* ids, float* losses, float2* stats,
                           unsigned cols, unsigned pitch) {
    unsigned row = blockIdx.x;
    x += row * pitch;
    float maximum = -CUDART_INF_F;
    for (unsigned i = threadIdx.x; i < cols; i += threads)
        maximum = fmaxf(maximum, float(x[i]));
    float peak = block_max(maximum);
    float sum = 0;
    for (unsigned i = threadIdx.x; i < cols; i += threads)
        sum += expf(float(x[i]) - peak);
    sum = block_sum(sum);
    if (threadIdx.x == 0) {
        losses[row] = logf(sum) - (float(x[ids[row]]) - peak);
        stats[row] = make_float2(peak, 1.f / sum);
    }
}

template<class T>
__global__ void ce_backward(const T* x, const int* ids, const float2* stats, const float* grad,
                            T* dx, unsigned cols, unsigned input_pitch, unsigned pitch) {
    unsigned row = blockIdx.x;
    float2 s = stats[row];
    unsigned id = ids[row];
    float g = grad[row];
    // Backward has no row reduction. Give distant column ranges to
    // independent blocks instead of serializing a large vocabulary.
    for (unsigned i = blockIdx.y * threads + threadIdx.x; i < cols; i += gridDim.y * threads) {
        float p = expf(float(x[row * input_pitch + i]) - s.x) * s.y;
        dx[row * pitch + i] = T(g * (p - float(i == id)));
    }
}

template<class T>
__device__ __forceinline__ void norm_block(const T* x, float* out, unsigned n, float scale, unsigned blocks) {
    unsigned i = blockIdx.x * threads + threadIdx.x;
    float sum = 0;
    for (; i < n; i += blocks * threads) {
        float v = float(x[i]) * scale;
        sum = fmaf(v, v, sum);
    }
    sum = block_sum(sum);
    if (!threadIdx.x) out[blockIdx.x] = sum;
}

template<class T>
__global__ void norm_partials(const T* x, float* out, unsigned n, float scale) {
    norm_block(x, out, n, scale, gridDim.x);
}

__device__ __forceinline__ float update(float& p, float grad, float& m, float& v, AdamWOptions opt) {
    grad *= opt.grad_scale;
    m = fmaf(opt.beta1, m, opt.alpha1 * grad);
    v = fmaf(opt.beta2, v, opt.alpha2 * (grad * grad));
    float delta = (m / opt.correction1) / (sqrtf(v / opt.correction2) + opt.eps);
    return p = fmaf(-opt.lr, delta, opt.decay * p);
}

__device__ __forceinline__ bool load_step(AdamWOptions& opt, const float* control) {
    if (control) {
        opt.grad_scale = control[2];
        if (opt.grad_scale < 0) return false;
        opt.correction1 = control[3];
        opt.correction2 = control[4];
    }
    return true;
}

template<class T>
__global__ void adamw_kernel(float* p, T* g, float* m, float* v,
                             unsigned n, AdamWOptions opt, const float* control, bool recycle) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !load_step(opt, control)) return;
    float next = update(p[i], float(g[i]), m[i], v[i], opt);
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        if (recycle) g[i] = __float2bfloat16_rn(next);
    }
}

// Kernel arguments are copied into the graph at capture. No device table
// allocation, host upload on replay, or model-wide parameter flattening.
struct Batch { AdamVector entries[64]; };
static_assert(sizeof(Batch) < 3900);

template<bool norm>
__global__ void vectors_kernel(const __grid_constant__ Batch batch, float* partials, float scale,
                               AdamWOptions opt, const float* control) {
    const auto& t = batch.entries[blockIdx.y];
    auto* bf = static_cast<const __nv_bfloat16*>(t.g);
    auto* fp = static_cast<const float*>(t.g);
    if constexpr (norm) {
        // Retain the original reduction tree, including tensor order.
        unsigned blocks = (t.count + 1023) / 1024;
        if (blockIdx.x >= blocks) return;
        if (t.compact) norm_block(bf, partials + t.offset, t.count, scale, blocks);
        else norm_block(fp, partials + t.offset, t.count, scale, blocks);
    } else {
        unsigned i = blockIdx.x * threads + threadIdx.x;
        if (i < t.count && load_step(opt, control))
            update(t.p[i], t.compact ? float(bf[i]) : fp[i], t.m[i], t.v[i], opt);
    }
}

template<bool norm>
void launch_vectors(const std::vector<AdamVector>& vectors, cudaStream_t queue, float* partials,
                    float scale, AdamWOptions opt, const float* control) {
    for (size_t start = 0; start < vectors.size(); start += 64) {
        Batch batch{};
        unsigned n = std::min<size_t>(64, vectors.size() - start), width = 0;
        for (unsigned j = 0; j < n; ++j) {
            batch.entries[j] = vectors[start + j];
            width = std::max(width, batch.entries[j].count);
        }
        constexpr unsigned span = norm ? 1024 : threads;
        dim3 grid((width + span - 1) / span, n);
        vectors_kernel<norm><<<grid, threads, 0, queue>>>(batch, partials, scale, opt, control);
        check_launch("batched vector optimizer");
    }
}

}  // namespace

void gelu(const Tensor& x, const Tensor* dy, Tensor& out) {
    if (!x.numel()) return;
    auto queue = stream(x.device());
    unsigned blocks = (unsigned(x.numel()) + threads - 1) / threads;
    floating_type(x.type(), [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        if (dy) gelu_kernel<T, true><<<blocks, threads, 0, queue>>>(
            ptr<T>(x), ptr<T>(*dy), ptr<T>(out), x.numel());
        else gelu_kernel<T, false><<<blocks, threads, 0, queue>>>(
            ptr<T>(x), nullptr, ptr<T>(out), x.numel());
    });
    check_launch("GELU");
}

void attention_softmax(const Tensor& x, const Tensor& mask, float scale, const Tensor* dy,
                       const Tensor& stats, Tensor& out) {
    floating_type(x.type(), [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        if (dy) launch_attention<T, true>(x, mask, scale, dy, stats, out);
        else launch_attention<T, false>(x, mask, scale, nullptr, stats, out);
    });
}

void cross_entropy(const Tensor& x, const Tensor& ids, Tensor& losses, Tensor& stats) {
    auto queue = stream(x.device());
    floating_type(x.type(), [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        ce_forward<<<x.size(0), threads, 0, queue>>>(ptr<T>(x), ptr<int>(ids),
            ptr<float>(losses), reinterpret_cast<float2*>(ptr<float>(stats)), x.size(1), x.get_stride()[0]);
    });
    check_launch("cross entropy");
}

void cross_entropy_backward(const Tensor& x, const Tensor& ids, const Tensor& stats,
                            const Tensor& grad, Tensor& dx) {
    auto queue = stream(x.device());
    floating_type(x.type(), [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        dim3 grid(x.size(0), std::min(64, 1 + (x.size(1) - 1) / 4096));
        ce_backward<<<grid, threads, 0, queue>>>(ptr<T>(x), ptr<int>(ids),
            reinterpret_cast<const float2*>(ptr<float>(stats)), ptr<float>(grad), ptr<T>(dx),
            x.size(1), x.get_stride()[0], dx.get_stride()[0]);
    });
    check_launch("cross entropy backward");
}

Tensor squared_norm(const std::vector<Tensor>& gradients, float scale, std::vector<AdamVector>* vectors) {
    auto device = gradients.front().device();
    auto queue = stream(device);
    auto blocks = [](const Tensor& x) { return std::min(1024, int((unsigned(x.numel()) + 1023) / 1024)); };
    int64_t count = 0;
    for (const Tensor& x : gradients) count += blocks(x);
    if (count > INT_MAX) throw std::overflow_error("Too many gradient partials");
    Tensor partials({int(count)}, DType::Float32, device);
    Tensor total({}, DType::Float32, device);
    int offset = 0;
    size_t next = 0;
    for (size_t i = 0; i < gradients.size(); ++i) {
        const auto& x = gradients[i];
        if (!x.numel()) continue;
        if (vectors && next < vectors->size() && (*vectors)[next].index == i) {
            (*vectors)[next++].offset = offset;
            offset += blocks(x);
            continue;
        }
        floating_type(x.type(), [&](auto* tag) {
            using T = std::remove_pointer_t<decltype(tag)>;
            norm_partials<<<blocks(x), threads, 0, queue>>>(ptr<T>(x),
                ptr<float>(partials) + offset, x.numel(), scale);
        });
        offset += blocks(x);
    }
    if (vectors) launch_vectors<true>(*vectors, queue, ptr<float>(partials), scale, {}, nullptr);
    loss_reduce<float, false><<<1, threads, 0, queue>>>(ptr<float>(partials), nullptr,
                                                       offset, 1.f, ptr<float>(total));
    check_launch("global squared gradient norm");
    return total;
}

void adamw_vectors(const std::vector<AdamVector>& vectors, AdamWOptions options, const Tensor& control) {
    launch_vectors<false>(vectors, stream(control.device()), nullptr, 1.f, options, ptr<float>(control));
}

void adamw(const Tensor& p, const Tensor& g, const Tensor& m, const Tensor& v, AdamWOptions options,
           const Tensor* control, bool recycle) {
    if (!p.numel()) return;
    auto queue = stream(p.device());
    unsigned blocks = (unsigned(p.numel()) + threads - 1) / threads;
    floating_type(g.type(), [&](auto* tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        adamw_kernel<<<blocks, threads, 0, queue>>>(ptr<float>(p), ptr<T>(g), ptr<float>(m),
            ptr<float>(v), p.numel(), options, control ? ptr<float>(*control) : nullptr, recycle);
    });
    check_launch("AdamW");
}

}  // namespace at::cuda
