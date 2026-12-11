#include "flash.h"
#include "common.cuh"
#include <math_constants.h>

namespace at::cuda {
namespace {

constexpr int dim = 64;
constexpr int threads = 128;
constexpr int rows = 32;
constexpr int columns = 16;
constexpr float scale = 0.125f;
constexpr float scale2 = scale * 1.4426950408889634f;
enum Pass { Forward, GradQ, GradKV };

template<int N>
struct Panel {
    float4 data[N][dim / 4];

    // Different rows read at the same feature use different shared banks.
    __device__ __forceinline__ float4& at(int row, int feature) {
        return data[row][feature ^ (row % 8)];
    }

    __device__ __forceinline__ void stage(const float* src, int stride, int start, int length) {
        #pragma unroll
        for (int i = threadIdx.x; i < N * dim / 4; i += threads) {
            int row = start + i / (dim / 4), feature = i % (dim / 4);
            bool valid = row < length;
            const float* input = valid ? src + row * stride + 4 * feature : src;
            unsigned shared = __cvta_generic_to_shared(&at(i / (dim / 4), feature));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(shared), "l"(input), "r"(valid ? 16 : 0) : "memory");
        }
    }
};

struct Scores {
    float x[2][2];
};

// Groups of eight lanes each own two query rows and two scores per row.
__device__ __forceinline__ Scores dot(Panel<rows>& a, Panel<columns>& b, int row, int col) {
    Scores score{};
    #pragma unroll 4
    for (int d = 0; d < dim / 4; ++d) {
        float4 u[2] = {a.at(row, d), a.at(row + 4, d)};
        float4 v[2] = {b.at(col, d), b.at(col + 8, d)};
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                float& z = score.x[r][c];
                z = fmaf(u[r].x, v[c].x, z);
                z = fmaf(u[r].y, v[c].y, z);
                z = fmaf(u[r].z, v[c].z, z);
                z = fmaf(u[r].w, v[c].w, z);
            }
        }
    }
    return score;
}

struct Output {
    float4 x[2][2];

    __device__ __forceinline__ void rebase(int row, float norm) {
        #pragma unroll
        for (int d = 0; d < 2; ++d) {
            auto& z = x[row][d];
            z = {z.x * norm, z.y * norm, z.z * norm, z.w * norm};
        }
    }

    __device__ __forceinline__ void accumulate(const Scores& weights, Panel<columns>& panel,
                                               int lane) {
        #pragma unroll
        for (int c = 0; c < columns; ++c) {
            float w0 = __shfl_sync(0xffffffff, weights.x[0][c / 8], c % 8, 8);
            float w1 = __shfl_sync(0xffffffff, weights.x[1][c / 8], c % 8, 8);
            #pragma unroll
            for (int d = 0; d < 2; ++d) {
                float4 v = panel.at(c, lane + 8 * d);
                auto& z0 = x[0][d];
                auto& z1 = x[1][d];
                z0 = {fmaf(w0, v.x, z0.x), fmaf(w0, v.y, z0.y),
                      fmaf(w0, v.z, z0.z), fmaf(w0, v.w, z0.w)};
                z1 = {fmaf(w1, v.x, z1.x), fmaf(w1, v.y, z1.y),
                      fmaf(w1, v.z, z1.z), fmaf(w1, v.w, z1.w)};
            }
        }
    }

    __device__ __forceinline__ void store(float* dst, int stride, int row, int length, int lane) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            int current = row + 4 * r;
            if (current >= length) continue;
            auto* vec = reinterpret_cast<float4*>(dst + current * stride);
            vec[lane] = x[r][0];
            vec[lane + 8] = x[r][1];
        }
    }
};

__device__ __forceinline__ void online(Scores& p, Output& out, int row, int col, int length,
                                       float (&maximum)[2], float (&sum)[2]) {
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        auto& a = p.x[r][0];
        auto& b = p.x[r][1];
        int query = row + 4 * r;
        a = col <= query && col < length ? a * scale2 : -CUDART_INF_F;
        b = col + 8 <= query && col + 8 < length ? b * scale2 : -CUDART_INF_F;
        float m = fmaxf(maximum[r], fmaxf(a, b));
        #pragma unroll
        for (int step = 4; step; step >>= 1)
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, step));
        float old = exp2f(maximum[r] - m);
        maximum[r] = m;
        a = exp2f(a - m);
        b = exp2f(b - m);
        float subtotal = a + b;
        #pragma unroll
        for (int step = 4; step; step >>= 1)
            subtotal += __shfl_xor_sync(0xffffffff, subtotal, step);
        sum[r] = fmaf(sum[r], old, subtotal);
        out.rebase(r, old);
    }
}

template<Pass pass>
__global__ void attention(const float* qkv, const float* dy, float* lse, const float* delta,
                          float* dst, int length, int heads, int tiles) {
    constexpr bool kv = pass == GradKV;
    __shared__ Panel<rows> fixed[pass == Forward ? 1 : 2];
    __shared__ Panel<columns> panels[2][2];

    int bh = blockIdx.x / tiles, tile = blockIdx.x % tiles;
    int base = (bh / heads) * length * heads, head = bh % heads;
    int first = (kv ? tile : tiles - 1 - tile) * rows;
    int lane = threadIdx.x % 8;
    int row = (threadIdx.x / 32) * 8 + (threadIdx.x % 32) / 8;
    int width = heads * dim, stride = 3 * width;
    const float* q = qkv + (3 * base + head) * dim;
    const float* k = q + width;
    const float* v = k + width;
    lse += base + head;
    if constexpr (pass != Forward) {
        dy += (base + head) * dim;
        delta += base + head;
    }
    dst += ((pass == Forward ? 1 : 3) * base + head) * dim;

    Output result{}, dv{};
    float maximum[2] = {-CUDART_INF_F, -CUDART_INF_F}, sum[2] = {};
    int start = kv ? first : 0;
    int end = kv ? length : min(first + rows, length);
    auto stage = [&](int buffer, int pos) {
        panels[buffer][0].stage(kv ? q : k, stride, pos, length);
        panels[buffer][1].stage(kv ? dy : v, kv ? width : stride, pos, length);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    fixed[0].stage(kv ? k : q, stride, first, length);
    if constexpr (pass != Forward)
        fixed[1].stage(kv ? v : dy, kv ? stride : width, first, length);
    stage(0, start);

    for (int buffer = 0; start < end; start += columns, buffer ^= 1) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (start + columns < end) stage(buffer ^ 1, start + columns);
        auto& a = panels[buffer][0];
        auto& b = panels[buffer][1];
        auto p = dot(fixed[0], a, row, lane);
        if constexpr (pass == Forward) {
            online(p, result, first + row, start + lane, length, maximum, sum);
            result.accumulate(p, b, lane);
        } else {
            auto ds = dot(fixed[1], b, row, lane);
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    int i = first + row + 4 * r, j = start + lane + 8 * c;
                    int query = kv ? j : i, key = kv ? i : j;
                    bool valid = key <= query && query < length;
                    int index = query * heads;
                    float prob = valid ? exp2f(__fmul_rn(p.x[r][c], scale2) - lse[index]) : 0.f;
                    p.x[r][c] = prob;
                    ds.x[r][c] = valid ? prob * (ds.x[r][c] - delta[index]) : 0.f;
                }
            }
            if constexpr (kv) dv.accumulate(p, b, lane);
            result.accumulate(ds, a, lane);
        }
    }

    row += first;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        if constexpr (pass == Forward) {
            if (lane == 0 && row + 4 * r < length)
                lse[(row + 4 * r) * heads] = maximum[r] + log2f(sum[r]);
            result.rebase(r, 1.f / sum[r]);
        } else {
            result.rebase(r, scale);
        }
    }
    result.store(kv ? dst + width : dst, pass == Forward ? width : stride, row, length, lane);
    if constexpr (kv) dv.store(dst + 2 * width, stride, row, length, lane);
}

}  // namespace

void launch_flash_fp32(const Tensor& x, Tensor& dst, const Tensor& lse,
                       const Tensor* dy, const Tensor* delta) {
    auto queue = stream(x.device());
    int length = x.size(1), heads = x.size(3), tiles = (length + rows - 1) / rows;
    int blocks = x.size(0) * heads * tiles;
    if (!dy) {
        attention<Forward><<<blocks, threads, 0, queue>>>(
            ptr<float>(x), nullptr, ptr<float>(lse), nullptr, ptr<float>(dst), length, heads, tiles);
        check_launch("FP32 flash attention");
        return;
    }
    attention<GradQ><<<blocks, threads, 0, queue>>>(
        ptr<float>(x), ptr<float>(*dy), ptr<float>(lse), ptr<float>(*delta), ptr<float>(dst),
        length, heads, tiles);
    check_launch("FP32 flash attention dQ");
    attention<GradKV><<<blocks, threads, 0, queue>>>(
        ptr<float>(x), ptr<float>(*dy), ptr<float>(lse), ptr<float>(*delta), ptr<float>(dst),
        length, heads, tiles);
    check_launch("FP32 flash attention dK/dV");
}

}  // namespace at::cuda
