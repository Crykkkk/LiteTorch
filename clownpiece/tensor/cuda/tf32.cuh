#pragma once

#include "gemm_kernels.cuh"

namespace at::cuda::gemm_detail {

constexpr int tf32_tile = 64;
constexpr int tf32_depth = 16;

// The shared layout keeps the contiguous global axis and swizzles its
// four-float chunks so each warp fragment load uses distinct banks.
template <bool KContiguous>
struct Tf32Panel {
  static constexpr int width = 4;
  static constexpr int size = tf32_tile * tf32_depth;

  __device__ static __forceinline__ int slot(int outer, int k) {
    if constexpr (KContiguous) {
      const int mask = ((outer >> 1) & 3) * width;
      return outer * tf32_depth + (k ^ mask);
    } else {
      return panel_slot<tf32_tile>(k, outer);
    }
  }

  __device__ static __forceinline__ void copy(float* panel, const float* src, int stride, int outer0, int k0) {
    constexpr int chunks = (KContiguous ? tf32_depth : tf32_tile) / width;
    src += int64_t{KContiguous ? outer0 : k0} * stride + (KContiguous ? k0 : outer0);
    #pragma unroll
    for (int i = threadIdx.x; i < size / width; i += block_threads) {
      const int major = i / chunks;
      const int minor = i % chunks * width;
      const int index = KContiguous ? slot(major, minor) : slot(minor, major);
      async_copy_16(panel + index, src + int64_t{major} * stride + minor);
    }
  }

  __device__ static __forceinline__ unsigned load(const float* panel, int outer, int k) {
    unsigned result;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(result) : "f"(panel[slot(outer, k)]));
    return result;
  }
};

__device__ __forceinline__ void mma_tf32(float (&acc)[4], uint4 a, uint2 b) {
  asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

// Dispatch requires aligned operands, complete M/N/K tiles, and one batch.
template <bool AColumns, bool BColumns>
__global__ __launch_bounds__(block_threads) void tf32_gemm(const float* a, const float* b, const float* bias,
                                                          float* out, const __grid_constant__ Problem p,
                                                          FlatGrid grid) {
  using Left = Tf32Panel<!AColumns>;
  using Right = Tf32Panel<BColumns>;
  constexpr int warp_tile = tf32_tile / 2;  // 2x2 warp grid
  constexpr int mma_rows = 16, mma_cols = 8, mma_depth = 8;
  constexpr int panel_size = Left::size + Right::size;
  __shared__ __align__(16) float panels[2][panel_size];
  float acc[warp_tile / mma_rows][warp_tile / mma_cols][4]{};

  const Tile tile = grid.tile<tf32_tile, tf32_tile>();
  const int warp = threadIdx.x / warp_threads;
  const int lane = threadIdx.x % warp_threads;
  const int group = lane / 4;
  const int row = (warp / 2) * warp_tile + group;
  const int col = (warp % 2) * warp_tile;
  const int k_lane = lane % 4;

  auto prefetch = [&](int stage, int k) {
    Left::copy(panels[stage], a, AColumns ? p.a.col : p.a.row, tile.row, k);
    Right::copy(panels[stage] + Left::size, b, BColumns ? p.b.col : p.b.row, tile.col, k);
    async_commit();
  };
  prefetch(0, 0);
  int stage = 0;
  for (int k0 = 0; k0 < p.k; k0 += tf32_depth) {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    // All warps have finished reading the panel about to be reused.
    __syncthreads();
    if (k0 + tf32_depth < p.k) prefetch(stage ^ 1, k0 + tf32_depth);
    const float* left = panels[stage];
    const float* right = left + Left::size;

    #pragma unroll
    for (int k8 = 0; k8 < tf32_depth; k8 += mma_depth) {
      const int k = k8 + k_lane;
      uint4 lhs[warp_tile / mma_rows];
      uint2 rhs[warp_tile / mma_cols];
      #pragma unroll
      for (int i = 0; i < warp_tile / mma_rows; ++i) {
        const int r = row + i * mma_rows;
        lhs[i] = {Left::load(left, r, k), Left::load(left, r + 8, k),
                  Left::load(left, r, k + 4), Left::load(left, r + 8, k + 4)};
      }
      #pragma unroll
      for (int j = 0; j < warp_tile / mma_cols; ++j) {
        const int c = col + j * mma_cols + group;
        rhs[j] = {Right::load(right, c, k), Right::load(right, c, k + 4)};
      }
      #pragma unroll
      for (int i = 0; i < warp_tile / mma_rows; ++i) {
        #pragma unroll
        for (int j = 0; j < warp_tile / mma_cols; ++j) mma_tf32(acc[i][j], lhs[i], rhs[j]);
      }
    }
    stage ^= 1;
  }

  // Each lane writes two adjacent columns in two rows eight apart.
  #pragma unroll
  for (int j = 0; j < warp_tile / mma_cols; ++j) {
    const int c = tile.col + col + j * mma_cols + k_lane * 2;
    const float bias0 = bias ? bias[c] : 0.f;
    const float bias1 = bias ? bias[c + 1] : 0.f;
    #pragma unroll
    for (int i = 0; i < warp_tile / 8; ++i) {
      const int r = tile.row + row + i * 8;
      const float* pair = &acc[i / 2][j][(i % 2) * 2];
      const float x = bias ? pair[0] + bias0 : pair[0];
      const float y = bias ? pair[1] + bias1 : pair[1];
      *reinterpret_cast<float2*>(out + int64_t{r} * p.n + c) = make_float2(x, y);
    }
  }
}

}  // namespace at::cuda::gemm_detail
