#include "common.cuh"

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

}  // namespace at::cuda
