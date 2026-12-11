#include "fused.h"
#include "common.cuh"

namespace at::cuda {
namespace {

// A warp owns a token. Keep the row in registers across the two reductions
// so variance can be computed from centered values without rereading the sum.
__device__ float warp_sum(float value) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) value += __shfl_xor_sync(0xffffffff, value, d);
    return value;
}

template<class T, int Items>
__global__ void forward(const float* residual, const T* branch, const float* w, const float* b,
                        float eps, float* sum, T* y, float2* stats, int rows, int width) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    int base = row * width;
    float values[Items], total = 0.f;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        int col = threadIdx.x + 32 * i;
        if (col < width) {
            float value = residual[base + col] + float(branch[base + col]);
            sum[base + col] = values[i] = value;
            total += value;
        }
    }
    float mean = warp_sum(total) / width;
    float squares = 0.f, correction = 0.f;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        if (threadIdx.x + 32 * i < width) {
            float d = values[i] - mean;
            correction += d;
            squares = fmaf(d, d, squares);
        }
    }
    // Correct the rounded mean as well as the variance. Without this step
    // even a constant row can pick up a spurious offset after normalization.
    correction = warp_sum(correction) / width;
    mean += correction;
    float variance = fmaf(-correction, correction, warp_sum(squares) / width);
    float inv = rsqrtf(fmaxf(variance, 0.f) + eps);
    if (threadIdx.x == 0) stats[row] = {mean, inv};
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        int col = threadIdx.x + 32 * i;
        if (col < width) y[base + col] = T(fmaf((values[i] - mean) * inv, w[col], b[col]));
    }
}

template<class T, int Items>
__global__ void backward(const float* sum, const float* w, const float2* stats,
                         const float* dsum, const T* dy, float* dr, T* dx, int rows, int width) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    int base = row * width;
    float2 s = stats[row];
    float norm[Items], grad[Items], total = 0.f, dot = 0.f;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        int col = threadIdx.x + 32 * i;
        if (col < width) {
            norm[i] = (sum[base + col] - s.x) * s.y;
            grad[i] = float(dy[base + col]) * w[col];
            total += grad[i];
            dot = fmaf(grad[i], norm[i], dot);
        }
    }
    float avg = warp_sum(total) / width;
    float coeff = warp_sum(dot) / width;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        int col = threadIdx.x + 32 * i;
        if (col < width) {
            int k = base + col;
            float g = fmaf(-norm[i], coeff, grad[i] - avg) * s.y + dsum[k];
            dr[k] = g;
            dx[k] = T(g);
        }
    }
}

// Split the token dimension so the affine reduction has enough parallelism.
// The last pass combines the small FP32 partials in a fixed order.
template<class T, bool Final>
__global__ void affine(const float* sum, const T* dy, const float2* stats, int rows, int width,
                       float2* partial, float* dw, float* db) {
    __shared__ float2 tile[8][32];
    int col = blockIdx.x * 32 + threadIdx.x;
    int lane = threadIdx.y;
    float2 acc{};
    if (col < width) {
        for (int row = blockIdx.y * 8 + lane; row < rows; row += 8 * gridDim.y) {
            int k = row * width + col;
            if constexpr (Final) {
                float2 p = partial[k];
                acc.x += p.x;
                acc.y += p.y;
            } else {
                float2 s = stats[row];
                float g = float(dy[k]);
                acc.x = fmaf(g, (sum[k] - s.x) * s.y, acc.x);
                acc.y += g;
            }
        }
    }
    tile[lane][threadIdx.x] = acc;
    __syncthreads();
    if (lane || col >= width) return;
    #pragma unroll
    for (int i = 1; i < 8; ++i) {
        acc.x += tile[i][threadIdx.x].x;
        acc.y += tile[i][threadIdx.x].y;
    }
    if (gridDim.y > 1) {
        partial[blockIdx.y * width + col] = acc;
    } else {
        dw[col] = acc.x;
        db[col] = acc.y;
    }
}

template<class F>
void dispatch(DType type, int width, F launch) {
    auto select = [&](auto* tag) {
        if (width <= 128) launch(tag, std::integral_constant<int, 4>{});
        else if (width <= 384) launch(tag, std::integral_constant<int, 12>{});
        else if (width <= 768) launch(tag, std::integral_constant<int, 24>{});
        else launch(tag, std::integral_constant<int, 32>{});
    };
    switch (type) {
        case DType::Float32: return select(static_cast<float*>(nullptr));
        case DType::Float16: return select(static_cast<__half*>(nullptr));
        case DType::BFloat16: return select(static_cast<__nv_bfloat16*>(nullptr));
        default: throw std::invalid_argument("Expected a floating-point branch");
    }
}

}  // namespace

void residual_layer_norm(const Tensor& residual, const Tensor& branch, const Tensor& weight,
                         const Tensor& bias, float eps, Tensor& sum, Tensor& y, Tensor& stats) {
    auto queue = stream(sum.device());
    int rows = stats.size(0), width = weight.size(0);
    dispatch(branch.type(), width, [&](auto* tag, auto items) {
        using T = std::remove_pointer_t<decltype(tag)>;
        forward<T, decltype(items)::value><<<(rows + 3) / 4, dim3(32, 4), 0, queue>>>(
            ptr<float>(residual), ptr<T>(branch), ptr<float>(weight), ptr<float>(bias), eps,
            ptr<float>(sum), ptr<T>(y), reinterpret_cast<float2*>(ptr<float>(stats)), rows, width);
    });
    check_launch("Residual LayerNorm");
}

void residual_layer_norm_backward(const Tensor& sum, const Tensor& weight, const Tensor& stats,
                                  const Tensor& dsum, const Tensor& dy, Tensor& dr, Tensor& dx,
                                  Tensor& dw, Tensor& db) {
    auto queue = stream(sum.device());
    int width = weight.size(0), rows = sum.numel() / width;
    auto* moments = reinterpret_cast<const float2*>(ptr<float>(stats));
    int splits = std::min(64, (rows + 31) / 32);
    Tensor scratch({splits > 1 ? splits : 0, width, 2}, DType::Float32, sum.device());
    auto* partial = reinterpret_cast<float2*>(ptr<float>(scratch));
    int tiles = (width + 31) / 32;
    dispatch(dy.type(), width, [&](auto* tag, auto items) {
        using T = std::remove_pointer_t<decltype(tag)>;
        backward<T, decltype(items)::value><<<(rows + 3) / 4, dim3(32, 4), 0, queue>>>(
            ptr<float>(sum), ptr<float>(weight), moments, ptr<float>(dsum), ptr<T>(dy),
            ptr<float>(dr), ptr<T>(dx), rows, width);
        check_launch("Residual LayerNorm input gradients");
        affine<T, false><<<dim3(tiles, splits), dim3(32, 8), 0, queue>>>(
            ptr<float>(sum), ptr<T>(dy), moments, rows, width, partial, ptr<float>(dw), ptr<float>(db));
    });
    check_launch("Residual LayerNorm affine gradients");
    if (splits > 1) {
        affine<float, true><<<tiles, dim3(32, 8), 0, queue>>>(
            nullptr, nullptr, nullptr, splits, width, partial, ptr<float>(dw), ptr<float>(db));
        check_launch("Residual LayerNorm affine reduction");
    }
}

}  // namespace at::cuda
