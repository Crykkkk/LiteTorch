#pragma once

#include "gemm_kernels.cuh"

namespace at::cuda::gemm_detail {

constexpr int simt_depth = 16;
constexpr int simt_pack = 4;

template <int Lanes>
__device__ __forceinline__ int simt_lane_offset(int value) {
  return value / simt_pack * (Lanes * simt_pack) + value % simt_pack;
}

template <int Span, bool ContiguousK>
struct FastSimtPanel {
  static constexpr int size = Span * simt_depth;
  static constexpr int packs = size / (simt_pack * block_threads);
  static constexpr int packs_per_row = (ContiguousK ? simt_depth : Span) / simt_pack;

  const float* source;
  int64_t next_panel;
  int64_t next_pack;
  int destination;

  __device__ __forceinline__ FastSimtPanel(const float* tile, int outer_stride, int k_stride) {
    const int major = threadIdx.x / packs_per_row;
    const int minor = threadIdx.x % packs_per_row * simt_pack;
    const int major_stride = ContiguousK ? outer_stride : k_stride;
    source = tile + int64_t{major} * major_stride + minor;
    next_panel = int64_t{simt_depth} * k_stride;
    next_pack = int64_t{block_threads / packs_per_row} * major_stride;
    destination = ContiguousK ? slot(major, minor) : slot(minor, major);
  }

  __device__ __forceinline__ void prefetch(float* panel) const {
    #pragma unroll
    for (int i = 0; i < packs; ++i) {
      async_copy_16(panel + destination + i * block_threads * simt_pack, source + i * next_pack);
    }
  }

  template <int Lanes, int Values>
  __device__ __forceinline__ static void load_k_pack(const float* panel, int outer, int k,
                                                    float (&fragment)[simt_pack][Values]) {
    static_assert(ContiguousK);
    #pragma unroll
    for (int i = 0; i < Values; ++i) {
      const float4 v = load(panel + slot(outer + simt_lane_offset<Lanes>(i), k));
      fragment[0][i] = v.x;
      fragment[1][i] = v.y;
      fragment[2][i] = v.z;
      fragment[3][i] = v.w;
    }
  }

  template <int Lanes, int Values>
  __device__ __forceinline__ static void load_outer_packs(const float* panel, int outer, int k,
                                                         float (&fragment)[Values]) {
    static_assert(!ContiguousK);
    #pragma unroll
    for (int i = 0; i < Values; i += simt_pack) {
      const float4 v = load(panel + slot(outer + simt_lane_offset<Lanes>(i), k));
      fragment[i + 0] = v.x;
      fragment[i + 1] = v.y;
      fragment[i + 2] = v.z;
      fragment[i + 3] = v.w;
    }
  }

 private:
  __device__ __forceinline__ static int slot(int outer, int k) {
    if constexpr (ContiguousK) {
      // Arrange each 32-wide block as [K pack][value within an outer pack][outer pack].
      // XOR the low pack bits so both copies along K and reads across outer packs
      // reach distinct shared-memory bank groups.
      const int k_pack = k / simt_pack;
      const int value = outer % simt_pack;
      const int outer_pack = outer / simt_pack % 8;
      const int bank = outer_pack ^ (2 * k_pack + (value & 1));
      return outer / 32 * (32 * simt_depth) + ((k_pack * simt_pack + value) * 8 + bank) * simt_pack;
    } else {
      return k * Span + outer;
    }
  }

  __device__ __forceinline__ static float4 load(const float* source) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(source));
    float4 v;
    asm("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
    return v;
  }
};

// Dispatch requires complete tiles, a nonzero multiple of 16 along K and
// 16-byte alignment throughout the inputs and row-major output.
template <int M, int N, bool AColumns, bool BColumns>
__global__ __launch_bounds__(block_threads) void fast_simt(const float* a, const float* b, const float* bias,
                                                          float* out, const __grid_constant__ Problem p,
                                                          FlatGrid grid) {
  constexpr int lane_rows = M > N ? 8 : 4;
  constexpr int lane_cols = warp_threads / lane_rows;
  constexpr int rows_per_lane = M / (2 * lane_rows);
  constexpr int cols_per_lane = N / (2 * lane_cols);
  static_assert(rows_per_lane % simt_pack == 0 && cols_per_lane % simt_pack == 0);
  using Left = FastSimtPanel<M, !AColumns>;
  using Right = FastSimtPanel<N, BColumns>;
  __shared__ __align__(16) float left[2][Left::size];
  __shared__ __align__(16) float right[2][Right::size];

  const Tile tile = grid.tile<M, N>();
  const BatchOffsets offsets = p.offsets(tile.batch);
  Left copy_a(a + offsets.left + int64_t{tile.row} * p.a.row, p.a.row, p.a.col);
  Right copy_b(b + offsets.right + int64_t{tile.col} * p.b.col, p.b.col, p.b.row);
  const int warp = threadIdx.x / warp_threads;
  const int lane = threadIdx.x % warp_threads;
  const int row = warp / 2 * (M / 2) + lane / lane_cols * simt_pack;
  const int col = warp % 2 * (N / 2) + lane % lane_cols * simt_pack;
  float acc[rows_per_lane][cols_per_lane]{};

  auto prefetch = [&](int stage) {
    copy_a.prefetch(left[stage]);
    copy_b.prefetch(right[stage]);
    async_commit();
  };
  prefetch(0);
  int stage = 0;
  for (int panels = p.k / simt_depth; panels > 0; --panels) {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    // At each handoff all threads have finished reading the previous stage.
    __syncthreads();
    if (panels > 1) {
      copy_a.source += copy_a.next_panel;
      copy_b.source += copy_b.next_panel;
      prefetch(stage ^ 1);
    }

    #pragma unroll
    for (int k = 0; k < simt_depth; k += simt_pack) {
      float lhs[simt_pack][rows_per_lane];
      float rhs[simt_pack][cols_per_lane];
      if constexpr (!AColumns) Left::template load_k_pack<lane_rows>(left[stage], row, k, lhs);
      if constexpr (BColumns) Right::template load_k_pack<lane_cols>(right[stage], col, k, rhs);

      #pragma unroll
      for (int s = 0; s < simt_pack; ++s) {
        if constexpr (AColumns) Left::template load_outer_packs<lane_rows>(left[stage], row, k + s, lhs[s]);
        if constexpr (!BColumns) Right::template load_outer_packs<lane_cols>(right[stage], col, k + s, rhs[s]);
        #pragma unroll
        for (int i = 0; i < rows_per_lane; ++i) {
          #pragma unroll
          for (int j = 0; j < cols_per_lane; ++j) acc[i][j] = fmaf(lhs[s][i], rhs[s][j], acc[i][j]);
        }
      }
    }
    stage ^= 1;
  }

  out += (int64_t{tile.batch} * p.m + tile.row + row) * p.n + tile.col + col;
  #pragma unroll
  for (int j = 0; j < cols_per_lane; j += simt_pack) {
    const int c = simt_lane_offset<lane_cols>(j);
    float4 add{};
    if (bias) {
      const float* src = bias + tile.col + col + c;
      add = make_float4(src[0], src[1], src[2], src[3]);
    }
    #pragma unroll
    for (int i = 0; i < rows_per_lane; ++i) {
      float4 v = make_float4(acc[i][j], acc[i][j + 1], acc[i][j + 2], acc[i][j + 3]);
      if (bias) v = make_float4(v.x + add.x, v.y + add.y, v.z + add.z, v.w + add.w);
      float* dst = out + int64_t{simt_lane_offset<lane_rows>(i)} * p.n + c;
      *reinterpret_cast<float4*>(dst) = v;
    }
  }
}

}  // namespace at::cuda::gemm_detail
