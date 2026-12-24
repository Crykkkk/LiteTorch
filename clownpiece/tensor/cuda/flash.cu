#include "flash.h"
#include "mma.cuh"
#include <math_constants.h>

namespace at::cuda {
namespace {

// A warp owns 16 rows for their entire causal range. Each group of four
// lanes holds two rows (r, r+8), two columns per lane in each 16x8 MMA.
constexpr int threads = 128;
constexpr int rows = 16 * (threads / 32);
enum Pass { Forward, GradQ, GradKV };

template<int N>
struct Tile {
    float x[N / 8][4];
};

template<class T>
__device__ __forceinline__ unsigned pack(float lo, float hi) {
    unsigned pair;
    if constexpr (std::is_same_v<T, __half>)
        asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(pair) : "f"(lo), "f"(hi));
    else
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(pair) : "f"(lo), "f"(hi));
    return pair;
}

// Swizzle 16-byte groups so the eight rows read by ldmatrix use distinct
// banks. The same panel supplies both X @ Y.T and weights @ Y.
template<int N, int D>
struct Panel {
    uint4 data[N][D / 8];

    __device__ __forceinline__ unsigned address(int r, int c) const {
        return __cvta_generic_to_shared(&data[r][(c / 8) ^ (r & 7)]);
    }

    template<class T>
    __device__ __forceinline__ void stage(const T* x, int stride, int start, int length) {
        #pragma unroll
        for (int i = threadIdx.x; i < N * D / 8; i += threads) {
            int r = i / (D / 8), c = i % (D / 8) * 8;
            bool valid = start + r < length;
            const T* src = valid ? x + (start + r) * stride + c : x;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(address(r, c)), "l"(src), "r"(valid ? 16 : 0) : "memory");
        }
    }

    template<bool Transpose>
    __device__ __forceinline__ uint2 load(int r, int c) const {
        uint2 b;
        int lane = threadIdx.x % 16;
        if constexpr (Transpose) {
            asm("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                : "=r"(b.x), "=r"(b.y) : "r"(address(r + lane, c)) : "memory");
        } else {
            asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                : "=r"(b.x), "=r"(b.y) : "r"(address(r + lane % 8, c + (lane / 8) * 8)) : "memory");
        }
        return b;
    }
};

template<class T, int D>
struct Fixed {
    uint4 a[D / 16];

    __device__ __forceinline__ void load(const T* x, int stride, int row, int length) {
        #pragma unroll
        for (int k = 0; k < D / 16; ++k) {
            int col = 16 * k + (threadIdx.x % 4) * 2;
            const auto* p = reinterpret_cast<const unsigned*>(x + col);
            a[k].x = row < length ? p[row * (stride / 2)] : 0;
            a[k].y = row + 8 < length ? p[(row + 8) * (stride / 2)] : 0;
            a[k].z = row < length ? p[row * (stride / 2) + 4] : 0;
            a[k].w = row + 8 < length ? p[(row + 8) * (stride / 2) + 4] : 0;
        }
    }

    template<int N>
    __device__ __forceinline__ Tile<N> dot(const Panel<N, D>& y) const {
        Tile<N> acc{};
        #pragma unroll
        for (int k = 0; k < D / 16; ++k) {
            #pragma unroll
            for (int n = 0; n < N / 8; ++n)
                mma<T>(acc.x[n], a[k], y.template load<false>(8 * n, 16 * k));
        }
        return acc;
    }
};

template<class T, int N, int D>
__device__ __forceinline__ void accumulate(Tile<D>& acc, const Tile<N>& weights,
                                           const Panel<N, D>& y) {
    #pragma unroll
    for (int k = 0; k < N / 16; ++k) {
        const float* u = weights.x[2 * k];
        const float* v = weights.x[2 * k + 1];
        uint4 a = {pack<T>(u[0], u[1]), pack<T>(u[2], u[3]),
                   pack<T>(v[0], v[1]), pack<T>(v[2], v[3])};
        #pragma unroll
        for (int n = 0; n < D / 8; ++n)
            mma<T>(acc.x[n], a, y.template load<true>(16 * k, 8 * n));
    }
}

template<class T, int D>
__device__ __forceinline__ void store(const Tile<D>& acc, T* dst, int stride,
                                      int row, int length, float scale0, float scale1) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int r = row + 8 * i;
        float scale = i ? scale1 : scale0;
        if (r >= length) continue;
        #pragma unroll
        for (int n = 0; n < D / 8; ++n) {
            T* p = dst + r * stride + 8 * n + 2 * (threadIdx.x % 4);
            *reinterpret_cast<unsigned*>(p) =
                pack<T>(acc.x[n][2 * i] * scale, acc.x[n][2 * i + 1] * scale);
        }
    }
}

// Rebase the running softmax and the unnormalized output together. The
// powers of two below use scores already scaled by log2(e) / sqrt(D).
template<int N, int D>
__device__ __forceinline__ void online(Tile<N>& p, Tile<D>& out, int row, int start,
                                       float (&maximum)[2], float (&sum)[2], float scale) {
    // Every panel before the diagonal is fully visible to this warp.
    if (start + N > (row & ~15)) {
        #pragma unroll
        for (int n = 0; n < N / 8; ++n) {
            #pragma unroll
            for (int t = 0; t < 4; ++t)
                if (start + n * 8 + (threadIdx.x % 4) * 2 + t % 2 > row + (t / 2) * 8)
                    p.x[n][t] = -CUDART_INF_F;
        }
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        float m = maximum[i];
        #pragma unroll
        for (int n = 0; n < N / 8; ++n) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                auto& score = p.x[n][2 * i + j];
                score *= scale;
                m = fmaxf(m, score);
            }
        }
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
        float old = exp2f(maximum[i] - m);
        maximum[i] = m;
        float subtotal = 0;
        #pragma unroll
        for (int n = 0; n < N / 8; ++n) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                auto& value = p.x[n][2 * i + j];
                value = exp2f(value - m);
                subtotal += value;
            }
        }
        subtotal += __shfl_xor_sync(0xffffffff, subtotal, 1);
        subtotal += __shfl_xor_sync(0xffffffff, subtotal, 2);
        sum[i] = sum[i] * old + subtotal;
        #pragma unroll
        for (int n = 0; n < D / 8; ++n) {
            out.x[n][2 * i] *= old;
            out.x[n][2 * i + 1] *= old;
        }
    }
}

// One row per warp. The softmax Jacobian needs only delta = dot(O, dO).
template<class T, int D>
__global__ void row_delta(const T* out, const T* dy, float* delta, int count) {
    int row = (blockIdx.x * threads + threadIdx.x) / 32;
    if (row >= count) return;
    float dot = 0;
    #pragma unroll
    for (int d = threadIdx.x % 32; d < D; d += 32)
        dot += float(out[row * D + d]) * float(dy[row * D + d]);
    #pragma unroll
    for (int step = 16; step; step >>= 1) dot += __shfl_down_sync(0xffffffff, dot, step);
    if (threadIdx.x % 32 == 0) delta[row] = dot;
}

// Forward and dQ scan keys. The dK/dV sweep swaps both products, so that
// P^T and dS^T are born in registers and no block needs an atomic add.
template<class T, int D, Pass pass>
__global__ void attention(const T* qkv, const T* dy, float* lse, const float* delta,
                          T* dst, int length, int heads, int tiles, int groups) {
    constexpr bool kv = pass == GradKV;
    constexpr int N = (pass == Forward ? 4096 : 2048) / D;
    constexpr float scale = D == 64 ? 0.125f : 0.08838834764831844f;
    constexpr float scale2 = scale * 1.4426950408889634f;
    __shared__ Panel<N, D> panels[2][2];

    // Launch the longest causal ranges across heads first, for all three passes.
    int bh = blockIdx.x % groups, tile = blockIdx.x / groups;
    int base = (bh / heads) * length * heads, head = bh % heads;
    int first = (kv ? tile : tiles - 1 - tile) * rows;
    int row = first + (threadIdx.x / 32) * 16 + (threadIdx.x % 32) / 4;
    int width = heads * D, stride = 3 * width;
    const T* q = qkv + (3 * base + head) * D;
    const T* k = q + width;
    const T* v = k + width;
    lse += base + head;
    if constexpr (pass != Forward) {
        dy += (base + head) * D;
        delta += base + head;
    }
    dst += ((pass == Forward ? 1 : 3) * base + head) * D;

    Fixed<T, D> x, g;
    x.load(kv ? k : q, stride, row, length);
    if constexpr (pass != Forward) g.load(kv ? v : dy, kv ? stride : width, row, length);
    Tile<D> result{}, dv{};
    float maximum[2] = {-CUDART_INF_F, -CUDART_INF_F}, sum[2] = {};

    int start = kv ? first : 0;
    int end = kv ? length : min(first + rows, length);
    auto stage = [&](int buffer, int col) {
        panels[buffer][0].stage(kv ? q : k, stride, col, length);
        panels[buffer][1].stage(kv ? dy : v, kv ? width : stride, col, length);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    stage(0, start);
    for (int buffer = 0; start < end; start += N, buffer ^= 1) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (start + N < end) stage(buffer ^ 1, start + N);
        auto& a = panels[buffer][0];
        auto& b = panels[buffer][1];
        auto p = x.dot(a);
        if constexpr (pass == Forward) {
            online(p, result, row, start, maximum, sum, scale2);
            accumulate<T>(result, p, b);
        } else {
            auto ds = g.dot(b);
            #pragma unroll
            for (int n = 0; n < N / 8; ++n) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    int r = row + (t / 2) * 8;
                    int c = start + n * 8 + (threadIdx.x % 4) * 2 + t % 2;
                    int query = kv ? c : r, key = kv ? r : c;
                    bool valid = key <= query && query < length;
                    int index = query * heads;
                    float prob = valid ? exp2f(p.x[n][t] * scale2 - lse[index]) : 0.f;
                    p.x[n][t] = prob;
                    ds.x[n][t] = valid ? prob * (ds.x[n][t] - delta[index]) : 0.f;
                }
            }
            if constexpr (kv) accumulate<T>(dv, p, b);
            accumulate<T>(result, ds, a);
        }
    }
    if constexpr (pass == Forward) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int r = row + i * 8;
            if (threadIdx.x % 4 == 0 && r < length)
                lse[r * heads] = maximum[i] + __log2f(sum[i]);
        }
        store(result, dst, width, row, length, 1.f / sum[0], 1.f / sum[1]);
    } else {
        store(result, kv ? dst + width : dst, stride, row, length, scale, scale);
        if constexpr (kv) store(dv, dst + 2 * width, stride, row, length, 1.f, 1.f);
    }
}

template<class T, int D>
Tensor launch_delta(const Tensor& out, const Tensor& dy, const Tensor& lse, cudaStream_t queue) {
    auto delta = lse.empty_like();
    row_delta<T, D><<<(lse.numel() + threads / 32 - 1) / (threads / 32), threads, 0, queue>>>(
        ptr<T>(out), ptr<T>(dy), ptr<float>(delta), lse.numel());
    check_launch("flash attention row delta");
    return delta;
}

template<class T, int D>
void launch(const Tensor& x, Tensor& dst, const Tensor& lse, const Tensor* out, const Tensor* dy) {
    auto queue = stream(x.device());
    int length = x.size(1), heads = x.size(3), tiles = (length + rows - 1) / rows;
    int groups = x.size(0) * heads, blocks = groups * tiles;
    if (!dy) {
        attention<T, D, Forward><<<blocks, threads, 0, queue>>>(
            ptr<T>(x), nullptr, ptr<float>(lse), nullptr, ptr<T>(dst), length, heads, tiles, groups);
        check_launch("flash attention");
        return;
    }
    auto delta = launch_delta<T, D>(*out, *dy, lse, queue);
    attention<T, D, GradQ><<<blocks, threads, 0, queue>>>(
        ptr<T>(x), ptr<T>(*dy), ptr<float>(lse), ptr<float>(delta), ptr<T>(dst), length, heads, tiles, groups);
    check_launch("flash attention dQ");
    attention<T, D, GradKV><<<blocks, threads, 0, queue>>>(
        ptr<T>(x), ptr<T>(*dy), ptr<float>(lse), ptr<float>(delta), ptr<T>(dst), length, heads, tiles, groups);
    check_launch("flash attention dK/dV");
}

void dispatch(const Tensor& x, Tensor& dst, const Tensor& lse, const Tensor* out, const Tensor* dy) {
    if (x.type() == DType::Float32) {
        if (dy) {
            auto delta = launch_delta<float, 64>(*out, *dy, lse, stream(x.device()));
            launch_flash_fp32(x, dst, lse, dy, &delta);
        } else {
            launch_flash_fp32(x, dst, lse, nullptr, nullptr);
        }
        return;
    }
    auto fn = x.type() == DType::Float16
        ? (x.size(4) == 64 ? launch<__half, 64> : launch<__half, 128>)
        : (x.size(4) == 64 ? launch<__nv_bfloat16, 64> : launch<__nv_bfloat16, 128>);
    fn(x, dst, lse, out, dy);
}

}  // namespace

void flash_attention(const Tensor& qkv, Tensor& out, Tensor& lse) {
    dispatch(qkv, out, lse, nullptr, nullptr);
}

void flash_attention_backward(const Tensor& qkv, const Tensor& out, const Tensor& lse,
                              const Tensor& dy, Tensor& dqkv) {
    dispatch(qkv, dqkv, lse, &out, &dy);
}

}  // namespace at::cuda
