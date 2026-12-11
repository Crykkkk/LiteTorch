#pragma once

#include "common.cuh"

#include <mma.h>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace at::cuda::gemm_detail {

struct MatrixStrides {
  int row;
  int col;
};

struct BatchAxis {
  int size;
  int left;
  int right;
};

struct BatchOffsets {
  int64_t left;
  int64_t right;
};

struct Problem {
  int m, n, k;
  MatrixStrides a, b;
  int batches;
  int axes = 0;
  // Nonempty output has int-sized numel(), and every retained axis has size >= 2.
  BatchAxis batch[std::numeric_limits<int>::digits - 1]{};

  __host__ __device__ __forceinline__ BatchOffsets offsets(int index) const {
    BatchOffsets result{};
    for (int i = 0; i + 1 < axes; ++i) {
      const int coord = index % batch[i].size;
      index /= batch[i].size;
      result.left += int64_t{coord} * batch[i].left;
      result.right += int64_t{coord} * batch[i].right;
    }
    if (axes != 0) {
      result.left += int64_t{index} * batch[axes - 1].left;
      result.right += int64_t{index} * batch[axes - 1].right;
    }
    return result;
  }
};

struct Tile {
  int row, col, batch;
};

struct FlatGrid {
  int rows, cols;

  template <int Rows, int Cols>
  __device__ Tile tile() const {
    if (cols == 0) {
      return {int(blockIdx.y) * Rows, int(blockIdx.x) * Cols, int(blockIdx.z)};
    }
    const int block = blockIdx.x;
    const int row_group = block / cols;
    return {(row_group % rows) * Rows, (block % cols) * Cols, row_group / rows};
  }
};

template <typename T>
__device__ __forceinline__ float to_float(T value) {
  if constexpr (std::is_same_v<T, __half>) return __half2float(value);
  else if constexpr (std::is_same_v<T, __nv_bfloat16>) return __bfloat162float(value);
  else return value;
}

template <typename T>
__device__ __forceinline__ T from_float(float value) {
  if constexpr (std::is_same_v<T, __half>) return __float2half_rn(value);
  else if constexpr (std::is_same_v<T, __nv_bfloat16>) return __float2bfloat16_rn(value);
  else return value;
}

template <typename T>
__device__ __forceinline__ T gemm_value(float value, const T* bias, int col) {
  return from_float<T>(bias ? value + to_float(bias[col]) : value);
}

__host__ __device__ inline int64_t matrix_offset(MatrixStrides strides, int row, int col) {
  return int64_t{row} * strides.row + int64_t{col} * strides.col;
}

constexpr int block_threads = 128;
constexpr int warp_threads = 32;
constexpr int block_warps = block_threads / warp_threads;

// Each warp reduces one dot product, coalescing along K for contiguous vectors.
template <typename T>
__global__ void gemv_dots(const T* a, const T* b, const T* bias, T* out,
                          const __grid_constant__ Problem p, int count) {
  const int job = int(blockIdx.x) * block_warps + threadIdx.x / warp_threads;
  if (job >= count) return;
  const int lane = threadIdx.x % warp_threads;
  const int width = p.m == 1 ? p.n : p.m;
  const int index = job % width;
  const BatchOffsets offsets = p.offsets(job / width);
  a += offsets.left + (p.m == 1 ? 0 : int64_t{index} * p.a.row);
  b += offsets.right + (p.m == 1 ? int64_t{index} * p.b.col : 0);
  float acc = 0;
  for (int64_t k = lane; k < p.k; k += warp_threads) {
    acc = fmaf(to_float(a[k * p.a.col]), to_float(b[k * p.b.row]), acc);
  }
  for (int step = warp_threads / 2; step > 0; step /= 2) {
    acc += __shfl_down_sync(0xffffffffu, acc, step);
  }
  if (lane == 0) out[job] = gemm_value(acc, bias, p.m == 1 ? index : 0);
}

// When the matrix is contiguous across outputs, coalesce along that axis.
// Each warp accumulates a different partition of K, then warp zero writes C.
template <typename T, bool RowVector>
__global__ void gemv_outputs(const T* a, const T* b, const T* bias, T* out,
                             const __grid_constant__ Problem p, FlatGrid grid) {
  const Tile tile = RowVector ? grid.tile<1, warp_threads>() : grid.tile<warp_threads, 1>();
  const BatchOffsets offsets = p.offsets(tile.batch);
  const int lane = threadIdx.x % warp_threads;
  const int warp = threadIdx.x / warp_threads;
  const int row = tile.row + (RowVector ? 0 : lane);
  const int col = tile.col + (RowVector ? lane : 0);
  __shared__ float partial[block_warps][warp_threads];
  float acc = 0;
  if (row < p.m && col < p.n) {
    a += offsets.left + int64_t{row} * p.a.row;
    b += offsets.right + int64_t{col} * p.b.col;
    for (int64_t k = warp; k < p.k; k += block_warps) {
      acc = fmaf(to_float(a[k * p.a.col]), to_float(b[k * p.b.row]), acc);
    }
  }
  partial[warp][lane] = acc;
  __syncthreads();
  if (warp == 0 && row < p.m && col < p.n) {
    #pragma unroll
    for (int w = 1; w < block_warps; ++w) acc += partial[w][lane];
    out[(int64_t{tile.batch} * p.m + row) * p.n + col] = gemm_value(acc, bias, col);
  }
}

// A thread owns one or two float4 groups. Carry the next panel in
// registers while the current panel feeds the FMA loop. Loading follows
// global density, while the shared layout makes K the outer dimension.
template <bool InputColumns, bool SharedColumns, int Rows, int Cols>
struct SimtPanel {
  static constexpr int width = 4;
  static constexpr int pitch = (SharedColumns ? Rows : Cols) + 2;
  static constexpr int chunks = (InputColumns ? Rows : Cols) / width;
  static constexpr int packs = Rows * Cols / (width * block_threads);
  static_assert(Rows * Cols % (width * block_threads) == 0);
  float values[packs][width];

  __device__ __forceinline__ void load(const float* input, MatrixStrides strides,
                                       int row0, int col0, int rows, int cols) {
    const int major0 = InputColumns ? col0 : row0;
    const int minor0 = InputColumns ? row0 : col0;
    const int major_limit = InputColumns ? cols : rows;
    const int minor_limit = InputColumns ? rows : cols;
    const int major_stride = InputColumns ? strides.col : strides.row;
    const int minor_stride = InputColumns ? strides.row : strides.col;
    const bool vectorized = minor_stride == 1 && major_stride % width == 0 &&
        (reinterpret_cast<uintptr_t>(input) & 15u) == 0;
    #pragma unroll
    for (int group = 0; group < packs; ++group) {
      const int i = threadIdx.x + group * block_threads;
      const int major = major0 + i / chunks;
      const int minor = minor0 + (i % chunks) * width;
      const int64_t base = int64_t{major} * major_stride;
      if (vectorized && major < major_limit && minor_limit - minor >= width) {
        const float4 pack = *reinterpret_cast<const float4*>(input + base + minor);
        values[group][0] = pack.x;
        values[group][1] = pack.y;
        values[group][2] = pack.z;
        values[group][3] = pack.w;
      } else {
        #pragma unroll
        for (int j = 0; j < width; ++j) {
          values[group][j] = major < major_limit && j < minor_limit - minor
              ? input[base + int64_t{minor + j} * minor_stride] : 0.f;
        }
      }
    }
  }

  __device__ __forceinline__ void publish(float* panel) const {
    #pragma unroll
    for (int group = 0; group < packs; ++group) {
      const int i = threadIdx.x + group * block_threads;
      const int major = i / chunks;
      const int minor = (i % chunks) * width;
      #pragma unroll
      for (int j = 0; j < width; ++j) {
        const int row = InputColumns ? minor + j : major;
        const int col = InputColumns ? major : minor + j;
        panel[SharedColumns ? col * pitch + row : row * pitch + col] = values[group][j];
      }
    }
  }
};

template <int M, int N, bool AColumns, bool BColumns>
__global__ __launch_bounds__(block_threads) void simt_gemm(const float* a, const float* b, const float* bias,
                                                          float* out, const __grid_constant__ Problem p,
                                                          FlatGrid grid) {
  constexpr int depth = 16;
  constexpr int lane_rows = 4;
  constexpr int lane_cols = warp_threads / lane_rows;
  constexpr int rows_per_lane = M / (2 * lane_rows);
  constexpr int cols_per_lane = N / (2 * lane_cols);
  __shared__ float left[2][depth * (M + 2)];
  __shared__ float right[2][depth * (N + 2)];
  const Tile tile = grid.tile<M, N>();
  const BatchOffsets offsets = p.offsets(tile.batch);
  a += offsets.left;
  b += offsets.right;
  const int warp = threadIdx.x / warp_threads;
  const int lane = threadIdx.x % warp_threads;
  const int row = (warp / 2) * (M / 2) + lane / lane_cols;
  const int col = (warp % 2) * (N / 2) + lane % lane_cols;
  float accum[rows_per_lane][cols_per_lane]{};
  SimtPanel<AColumns, true, M, depth> next_a;
  SimtPanel<BColumns, false, depth, N> next_b;
  next_a.load(a, p.a, tile.row, 0, p.m, p.k);
  next_b.load(b, p.b, 0, tile.col, p.k, p.n);
  int stage = 0;
  for (int k0 = 0; ; k0 += depth) {
    next_a.publish(left[stage]);
    next_b.publish(right[stage]);
    __syncthreads();
    const bool has_next = p.k - k0 > depth;
    if (has_next) {
      next_a.load(a, p.a, tile.row, k0 + depth, p.m, p.k);
      next_b.load(b, p.b, k0 + depth, tile.col, p.k, p.n);
    }
    #pragma unroll
    for (int k = 0; k < depth; ++k) {
      float rhs[cols_per_lane];
      #pragma unroll
      for (int j = 0; j < cols_per_lane; ++j) rhs[j] = right[stage][k * (N + 2) + col + j * lane_cols];
      #pragma unroll
      for (int i = 0; i < rows_per_lane; ++i) {
        const float lhs = left[stage][k * (M + 2) + row + i * lane_rows];
        #pragma unroll
        for (int j = 0; j < cols_per_lane; ++j) accum[i][j] = fmaf(lhs, rhs[j], accum[i][j]);
      }
    }
    if (!has_next) break;
    stage = 1 - stage;
  }

  #pragma unroll
  for (int j = 0; j < cols_per_lane; ++j) {
    const int c = tile.col + col + j * lane_cols;
    if (c >= p.n) continue;
    const float add = bias ? bias[c] : 0.f;
    #pragma unroll
    for (int i = 0; i < rows_per_lane; ++i) {
      const int r = tile.row + row + i * lane_rows;
      if (r < p.m) out[(int64_t{tile.batch} * p.m + r) * p.n + c] = bias ? accum[i][j] + add : accum[i][j];
    }
  }
}

__device__ __forceinline__ void async_copy_16(void* destination, const void* source) {
  const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(destination));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(address), "l"(source) : "memory");
}

__device__ __forceinline__ void async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void async_wait() {
  asm volatile("cp.async.wait_group 0;" ::: "memory");
}

// Preserve each operand's row-major or column-major orientation in shared
// memory. Aligned 16-byte groups use direct async copies, including full
// groups in an edge tile. Scalar gathers cover misalignment and all tails.
template <bool Columns, int Rows, int Cols, bool Full, typename T>
__device__ __forceinline__ void wmma_panel(T* panel, const T* input, MatrixStrides strides,
                                         int row0, int col0, int rows, int cols) {
  constexpr int major_size = Columns ? Cols : Rows;
  constexpr int minor_size = Columns ? Rows : Cols;
  constexpr int width = 16 / sizeof(T);
  constexpr int pitch = minor_size + width;
  constexpr int chunks = minor_size / width;
  const int major0 = Columns ? col0 : row0;
  const int minor0 = Columns ? row0 : col0;
  const int major_limit = Columns ? cols : rows;
  const int minor_limit = Columns ? rows : cols;
  const int major_stride = Columns ? strides.col : strides.row;
  const int minor_stride = Columns ? strides.row : strides.col;
  const bool vectorized = minor_stride == 1 && major_stride % width == 0 &&
      (reinterpret_cast<uintptr_t>(input) & 15u) == 0;
  #pragma unroll
  for (int i = threadIdx.x; i < major_size * chunks; i += block_threads) {
    const int major = i / chunks;
    const int minor = (i % chunks) * width;
    const int mi = minor0 + minor;
    const bool valid_major = major0 + major < major_limit;
    const int64_t base = int64_t{major0 + major} * major_stride;
    T* destination = panel + major * pitch + minor;
    if (Full || (vectorized && valid_major && minor_limit - mi >= width)) {
      async_copy_16(destination, input + base + mi);
    } else {
      #pragma unroll
      for (int j = 0; j < width; ++j) {
        destination[j] = valid_major && j < minor_limit - mi
            ? input[base + int64_t{mi + j} * minor_stride] : from_float<T>(0.f);
      }
    }
  }
}

template <bool Columns, typename T>
__device__ __forceinline__ const T* wmma_origin(const T* panel, int pitch, int row, int col) {
  return panel + (Columns ? col * pitch + row : row * pitch + col);
}

template <typename T>
struct alignas(16) ResultPack {
  T values[8];
};

template <typename T, int M, int N, bool AColumns, bool BColumns, bool Full = false>
__global__ __launch_bounds__(block_threads) void tensor_gemm(const T* a, const T* b, const T* bias, T* out,
                                                            const __grid_constant__ Problem p, FlatGrid grid) {
  namespace wmma = nvcuda::wmma;
  constexpr int depth = 32;
  constexpr int fragment = 16;
  constexpr int warp_rows = M / 2;
  constexpr int warp_cols = N / 2;
  constexpr int m_fragments = warp_rows / fragment;
  constexpr int n_fragments = warp_cols / fragment;
  constexpr int a_pitch = (AColumns ? M : depth) + 8;
  constexpr int b_pitch = (BColumns ? depth : N) + 8;
  constexpr int a_elements = (AColumns ? depth : M) * a_pitch;
  constexpr int b_elements = (BColumns ? N : depth) * b_pitch;
  constexpr int input_bytes = 2 * (a_elements + b_elements) * sizeof(T);
  constexpr int output_bytes = M * N * sizeof(float);
  __shared__ __align__(32) unsigned char buffer[input_bytes > output_bytes ? input_bytes : output_bytes];
  auto* input = reinterpret_cast<T*>(buffer);
  using ALayout = std::conditional_t<AColumns, wmma::col_major, wmma::row_major>;
  using BLayout = std::conditional_t<BColumns, wmma::col_major, wmma::row_major>;
  wmma::fragment<wmma::accumulator, fragment, fragment, fragment, float> acc[m_fragments][n_fragments];
  #pragma unroll
  for (int i = 0; i < m_fragments; ++i) {
    #pragma unroll
    for (int j = 0; j < n_fragments; ++j) wmma::fill_fragment(acc[i][j], 0.f);
  }

  const Tile tile = grid.tile<M, N>();
  const BatchOffsets offsets = p.offsets(tile.batch);
  a += offsets.left;
  b += offsets.right;
  const int warp = threadIdx.x / warp_threads;
  const int row = (warp / 2) * warp_rows;
  const int col = (warp % 2) * warp_cols;

  wmma_panel<AColumns, M, depth, Full>(input, a, p.a, tile.row, 0, p.m, p.k);
  wmma_panel<BColumns, depth, N, Full>(input + a_elements, b, p.b, 0, tile.col, p.k, p.n);
  async_commit();
  async_wait();
  __syncthreads();
  int stage = 0;
  for (int k0 = 0; ; k0 += depth) {
    const bool has_next = p.k - k0 > depth;
    const int next_stage = 1 - stage;
    if (has_next) {
      T* next = input + next_stage * (a_elements + b_elements);
      wmma_panel<AColumns, M, depth, Full>(next, a, p.a, tile.row, k0 + depth, p.m, p.k);
      wmma_panel<BColumns, depth, N, Full>(next + a_elements, b, p.b, k0 + depth, tile.col, p.k, p.n);
      async_commit();
    }
    const T* left = input + stage * (a_elements + b_elements);
    const T* right = left + a_elements;
    #pragma unroll
    for (int k = 0; k < depth; k += fragment) {
      wmma::fragment<wmma::matrix_a, fragment, fragment, fragment, T, ALayout> lhs[m_fragments];
      wmma::fragment<wmma::matrix_b, fragment, fragment, fragment, T, BLayout> rhs[n_fragments];
      #pragma unroll
      for (int i = 0; i < m_fragments; ++i) {
        wmma::load_matrix_sync(lhs[i], wmma_origin<AColumns>(left, a_pitch, row + i * fragment, k), a_pitch);
      }
      #pragma unroll
      for (int j = 0; j < n_fragments; ++j) {
        wmma::load_matrix_sync(rhs[j], wmma_origin<BColumns>(right, b_pitch, k, col + j * fragment), b_pitch);
      }
      #pragma unroll
      for (int i = 0; i < m_fragments; ++i) {
        #pragma unroll
        for (int j = 0; j < n_fragments; ++j) wmma::mma_sync(acc[i][j], lhs[i], rhs[j], acc[i][j]);
      }
    }
    if (!has_next) break;
    async_wait();
    __syncthreads();
    stage = next_stage;
  }

  // Reuse the shared staging allocation for a coalesced, bounds-checked store.
  __syncthreads();
  auto* result = reinterpret_cast<float*>(buffer);
  #pragma unroll
  for (int i = 0; i < m_fragments; ++i) {
    #pragma unroll
    for (int j = 0; j < n_fragments; ++j) {
      float* origin = result + (row + i * fragment) * N + col + j * fragment;
      wmma::store_matrix_sync(origin, acc[i][j], N, wmma::mem_row_major);
    }
  }
  __syncthreads();
  // Each lane converts eight FP32 accumulators. An aligned projection
  // writes one 128-bit vector per lane, including at the bottom edge.
  constexpr int elements = 8;
  if (p.n % elements == 0 && (!bias || (reinterpret_cast<uintptr_t>(bias) & 15u) == 0)) {
    #pragma unroll
    for (int j = threadIdx.x; j < M * N / elements; j += block_threads) {
      const int i = j * elements;
      const int r = tile.row + i / N;
      const int c = tile.col + i % N;
      if (!Full && (r >= p.m || c >= p.n)) continue;
      ResultPack<T> converted, add;
      if (bias) add = *reinterpret_cast<const ResultPack<T>*>(bias + c);
      const auto* src = reinterpret_cast<const float4*>(result + i);
      #pragma unroll
      for (int k = 0; k < 2; ++k) {
        const float4 v = src[k];
        float values[] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
          const int index = 4 * k + l;
          converted.values[index] = from_float<T>(bias ? values[l] + to_float(add.values[index]) : values[l]);
        }
      }
      T* dst = out + (int64_t{tile.batch} * p.m + r) * p.n + c;
      *reinterpret_cast<ResultPack<T>*>(dst) = converted;
    }
  } else {
    #pragma unroll
    for (int i = threadIdx.x; i < M * N; i += block_threads) {
      const int r = tile.row + i / N;
      const int c = tile.col + i % N;
      if (r < p.m && c < p.n) out[(int64_t{tile.batch} * p.m + r) * p.n + c] = gemm_value(result[i], bias, c);
    }
  }
}

}  // namespace at::cuda::gemm_detail
