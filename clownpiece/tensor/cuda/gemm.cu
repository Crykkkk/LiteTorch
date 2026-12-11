#include "common.cuh"
#include "gemm_control.h"
#include "runtime.h"
#include "gemm_kernels.cuh"

#include <cublas_v2.h>

#include <algorithm>
#include <optional>
#include <unordered_map>

namespace at::cuda {
namespace {

using namespace gemm_detail;

Problem gemm_problem(const Tensor& a, const Tensor& b, int count) {
  const int rank = a.dim();
  const int m = a.size(-2);
  const int n = b.size(-1);
  const auto& a_strides = a.get_stride();
  const auto& b_strides = b.get_stride();
  Problem p{m, n, a.size(-1), {a_strides[rank - 2], a_strides[rank - 1]},
                            {b_strides[rank - 2], b_strides[rank - 1]}, count / m / n};
  for (int dim = rank - 3; dim >= 0; --dim) {
    const int size = a.get_shape()[dim];
    if (size == 1) continue;
    const int left = a_strides[dim];
    const int right = b_strides[dim];
    if (p.axes != 0) {
      BatchAxis& inner = p.batch[p.axes - 1];
      if (left == int64_t{inner.size} * inner.left && right == int64_t{inner.size} * inner.right) {
        inner.size *= size;
        continue;
      }
    }
    p.batch[p.axes++] = {size, left, right};
  }

  // Linear with shared weights can use a taller matrix. Its adjacent input
  // batches become adjacent rows, so even small token blocks fill each CTA.
  while (p.axes != 0) {
    const BatchAxis inner = p.batch[0];
    if (inner.right != 0 || (p.m != 1 && inner.left != int64_t{p.m} * p.a.row)) break;
    if (p.m == 1) p.a.row = inner.left;
    p.m *= inner.size;
    p.batches /= inner.size;
    --p.axes;
    for (int axis = 0; axis < p.axes; ++axis) p.batch[axis] = p.batch[axis + 1];
  }
  return p;
}

int blocks(int count, int width) {
  return 1 + (count - 1) / width;
}

struct LaunchGrid {
  dim3 shape;
  FlatGrid flat;
};

template <int M, int N>
LaunchGrid launch_grid(const Problem& p) {
  const int rows = blocks(p.m, M);
  const int cols = blocks(p.n, N);
  // Sweep the short axis first. In a wide vocabulary projection,
  // adjacent CTAs can reuse one weight tile instead of streaming the
  // entire table again for each group of token rows.
  if (cols > rows && cols <= 65535 && p.batches <= 65535) {
    return {dim3(rows, cols, p.batches), {0, 0, true}};
  }
  if (rows <= 65535 && p.batches <= 65535) {
    return {dim3(cols, rows, p.batches), {0, 0}};
  }
  return {dim3(cols * rows * p.batches), {rows, cols}};
}

bool prefer_columns(MatrixStrides strides) {
  if (strides.row == 1 || strides.col == 1) return strides.row == 1 && strides.col != 1;
  const int64_t row = strides.row;
  const int64_t col = strides.col;
  return (row < 0 ? -row : row) < (col < 0 ? -col : col);
}

template <typename T, int M, int N, bool AColumns, bool BColumns>
void launch_tile(const T* a, const T* b, const T* bias, T* out, const Problem& p, cudaStream_t active) {
  const LaunchGrid grid = launch_grid<M, N>(p);
  if constexpr (std::is_same_v<T, float>) {
    simt_gemm<M, N, AColumns, BColumns><<<grid.shape, block_threads, 0, active>>>(a, b, bias, out, p, grid.flat);
  } else {
    // Hoist alignment and tail tests out of the K loop. Batch strides
    // must preserve both base alignments, including broadcasted axes.
    if constexpr (M == 64 && N >= 64) {
      auto aligned = [](const T* base, MatrixStrides s, bool columns) {
        return (reinterpret_cast<uintptr_t>(base) & 15u) == 0 &&
               (columns ? s.row : s.col) == 1 && (columns ? s.col : s.row) % 8 == 0;
      };
      // A truncated M/N panel is safe when the tail falls on the
      // major dimension. No 16-byte read then crosses a row boundary.
      bool full = (!AColumns || p.m % M == 0) && (BColumns || p.n % N == 0) && p.k % 32 == 0 &&
                  aligned(a, p.a, AColumns) && aligned(b, p.b, BColumns);
      for (int i = 0; full && i < p.axes; ++i)
        full = p.batch[i].left % 8 == 0 && p.batch[i].right % 8 == 0;
      if (full) {
        tensor_gemm<T, M, N, AColumns, BColumns, true>
            <<<grid.shape, block_threads, 0, active>>>(a, b, bias, out, p, grid.flat);
        return;
      }
    }
    tensor_gemm<T, M, N, AColumns, BColumns><<<grid.shape, block_threads, 0, active>>>(a, b, bias, out, p, grid.flat);
  }
}

template <typename T, int M, int N, bool AColumns>
void launch_right_layout(const T* a, const T* b, const T* bias, T* out, const Problem& p, cudaStream_t active) {
  if (prefer_columns(p.b)) launch_tile<T, M, N, AColumns, true>(a, b, bias, out, p, active);
  else launch_tile<T, M, N, AColumns, false>(a, b, bias, out, p, active);
}

template <typename T, int M, int N>
void launch_layouts(const T* a, const T* b, const T* bias, T* out, const Problem& p, cudaStream_t active) {
  if (prefer_columns(p.a)) launch_right_layout<T, M, N, true>(a, b, bias, out, p, active);
  else launch_right_layout<T, M, N, false>(a, b, bias, out, p, active);
}

template <typename T>
__global__ void direct_gemm(const T* a, const T* b, const T* bias, T* out,
                            const __grid_constant__ Problem p, int count) {
  const int job = int(blockIdx.x) * block_threads + threadIdx.x;
  if (job >= count) return;
  const int row = job / p.n % p.m;
  const int col = job % p.n;
  const BatchOffsets offsets = p.offsets(job / p.n / p.m);
  a += offsets.left + int64_t{row} * p.a.row;
  b += offsets.right + int64_t{col} * p.b.col;
  float result = 0;
  for (int64_t k = 0; k < p.k; ++k) {
    result = fmaf(to_float(a[k * p.a.col]), to_float(b[k * p.b.row]), result);
  }
  out[job] = gemm_value(result, bias, col);
}

template <typename T>
__global__ void repeat_bias(T* out, const T* bias, int columns, int count) {
  const int job = int(blockIdx.x) * block_threads + threadIdx.x;
  if (job < count) out[job] = bias[job % columns];
}

template <typename T>
void launch_native(const T* a, const T* b, const T* bias, T* out, const Problem& p, int count, cudaStream_t active) {
  if (p.k <= 8) {
    direct_gemm<<<blocks(count, block_threads), block_threads, 0, active>>>(a, b, bias, out, p, count);
  } else if (p.m == 1 && p.n >= warp_threads && p.b.col == 1 && p.b.row != 1) {
    const LaunchGrid grid = launch_grid<1, warp_threads>(p);
    gemv_outputs<T, true><<<grid.shape, block_threads, 0, active>>>(a, b, bias, out, p, grid.flat);
  } else if (p.n == 1 && p.m >= warp_threads && p.a.row == 1 && p.a.col != 1) {
    const LaunchGrid grid = launch_grid<warp_threads, 1>(p);
    gemv_outputs<T, false><<<grid.shape, block_threads, 0, active>>>(a, b, bias, out, p, grid.flat);
  } else if (p.m == 1 || p.n == 1) {
    gemv_dots<<<blocks(count, block_warps), block_threads, 0, active>>>(a, b, bias, out, p, count);
  } else if (p.m <= 32 && p.n <= 32) {
    launch_layouts<T, 32, 32>(a, b, bias, out, p, active);
  } else if (p.m <= 32) {
    launch_layouts<T, 32, 64>(a, b, bias, out, p, active);
  } else if (p.n <= 32) {
    launch_layouts<T, 64, 32>(a, b, bias, out, p, active);
  } else if (p.n >= 128 && p.k >= 64 && count / (64 * 128) >=
             (std::is_same_v<T, float> ? 192 : 384)) {
    // Larger tiles amortize A-panel loads when the grid has enough work.
    launch_layouts<T, 64, 128>(a, b, bias, out, p, active);
  } else {
    launch_layouts<T, 64, 64>(a, b, bias, out, p, active);
  }
  check_launch("LiteTorch GEMM launch");
}

void check_blas(cublasStatus_t status, const char* operation) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(operation) + " failed with cuBLAS status " + std::to_string(status));
  }
}

struct CublasHandle {
  cublasHandle_t value{};
  int ordinal;

  CublasHandle(int device, cudaStream_t active) : ordinal(device) {
    check_blas(cublasCreate(&value), "cublasCreate");
    try {
      check_blas(cublasSetStream(value, active), "cublasSetStream");
      check_blas(cublasSetMathMode(value, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION), "cublasSetMathMode");
    } catch (...) {
      cublasDestroy(value);
      throw;
    }
  }

  CublasHandle(const CublasHandle&) = delete;
  CublasHandle& operator=(const CublasHandle&) = delete;

  ~CublasHandle() {
    int previous;
    if (cudaGetDevice(&previous) != cudaSuccess) return;
    if (previous != ordinal && cudaSetDevice(ordinal) != cudaSuccess) return;
    cublasDestroy(value);
    if (previous != ordinal) cudaSetDevice(previous);
  }
};

cublasHandle_t cublas_handle(Device device, cudaStream_t active) {
  // Calls from distinct host threads keep independent cuBLAS handle state.
  thread_local std::unordered_map<int, CublasHandle> handles;
  return handles.try_emplace(device.index(), device.index(), active).first->second.value;
}

template <typename T>
__global__ void pack_matrix(const T* input, T* output, MatrixStrides strides, int cols, int64_t count) {
  const int64_t step = int64_t{gridDim.x} * blockDim.x;
  for (int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x; i < count; i += step) {
    output[i] = input[matrix_offset(strides, i / cols, i % cols)];
  }
}

template <typename T>
struct CublasMatrix {
  const T* data;
  MatrixStrides strides;
  int rows, cols, leading;
  cublasOperation_t operation;
  std::optional<Tensor> packed;
  std::optional<int64_t> packed_offset;

  CublasMatrix(const Tensor& matrix, MatrixStrides layout, int m, int n)
      : data(ptr<T>(matrix)), strides(layout), rows(m), cols(n) {
    // The reference computes C^T in cuBLAS column-major order. Row-major
    // input already represents the transposed operand in memory.
    if ((cols == 1 || strides.col == 1) && (rows == 1 || strides.row >= cols)) {
      operation = CUBLAS_OP_N;
      leading = rows == 1 ? cols : strides.row;
    } else if ((rows == 1 || strides.row == 1) && (cols == 1 || strides.col >= rows)) {
      operation = CUBLAS_OP_T;
      leading = cols == 1 ? rows : strides.col;
    } else {
      operation = CUBLAS_OP_N;
      leading = cols;
      packed.emplace(shape_t{rows, cols}, matrix.type(), matrix.device());
    }
  }

  const T* batch(int64_t offset, cudaStream_t active) {
    if (!packed) return data + offset;
    T* work = ptr<T>(*packed);
    if (packed_offset != offset) {
      const int64_t count = int64_t{rows} * cols;
      constexpr int threads = 256;
      const int grid = std::min<int64_t>(65535, 1 + (count - 1) / threads);
      pack_matrix<<<grid, threads, 0, active>>>(data + offset, work, strides, cols, count);
      check_launch("cuBLAS reference packing launch");
      packed_offset = offset;
    }
    return work;
  }
};

template <typename T>
void launch_reference(const Tensor& a, const Tensor& b, Tensor& output, const Problem& p, cudaStream_t active) {
  const cublasHandle_t handle = cublas_handle(output.device(), active);
  constexpr cudaDataType_t type = std::is_same_v<T, float> ? CUDA_R_32F
      : std::is_same_v<T, __half> ? CUDA_R_16F : CUDA_R_16BF;
  CublasMatrix<T> left(a, p.a, p.m, p.k);
  CublasMatrix<T> right(b, p.b, p.k, p.n);
  T* out = ptr<T>(output);
  const float alpha = 1.f;
  const float beta = 0.f;
  const int64_t output_stride = int64_t{p.m} * p.n;

  if (p.axes == 1 && p.batch[0].left > 0 && p.batch[0].right > 0 && !left.packed && !right.packed) {
    check_blas(cublasGemmStridedBatchedEx(handle, right.operation, left.operation, p.n, p.m, p.k,
        &alpha, right.data, type, right.leading, p.batch[0].right, left.data, type, left.leading, p.batch[0].left,
        &beta, out, type, p.n, output_stride, p.batches, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
        "cublasGemmStridedBatchedEx");
    return;
  }

  for (int batch = 0; batch < p.batches; ++batch) {
    const BatchOffsets offsets = p.offsets(batch);
    const T* a_matrix = left.batch(offsets.left, active);
    const T* b_matrix = right.batch(offsets.right, active);
    check_blas(cublasGemmEx(handle, right.operation, left.operation, p.n, p.m, p.k,
        &alpha, b_matrix, type, right.leading, a_matrix, type, left.leading,
        &beta, out + batch * output_stride, type, p.n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "cublasGemmEx");
  }
}

template <bool Reference, typename T>
void gemm_of_type(const Tensor& a, const Tensor& b, const Tensor* bias, Tensor& output) {
  const int count = output.numel();
  if (count == 0) return;
  const cudaStream_t active = stream(output.device());
  const T* bias_data = bias ? ptr<T>(*bias) : nullptr;
  T* out = ptr<T>(output);
  if (a.size(-1) == 0) {
    if (bias_data) {
      repeat_bias<<<blocks(count, block_threads), block_threads, 0, active>>>(out, bias_data, b.size(-1), count);
      check_launch("GEMM bias broadcast launch");
    } else {
      check(cudaMemsetAsync(out, 0, size_t(count) * sizeof(T), active), "GEMM zero fill");
    }
    return;
  }
  const Problem p = gemm_problem(a, b, count);
  if constexpr (Reference) launch_reference<T>(a, b, output, p, active);
  else launch_native(ptr<T>(a), ptr<T>(b), bias_data, out, p, count, active);
}

template <bool Reference>
void gemm_dispatch(const Tensor& a, const Tensor& b, const Tensor* bias, Tensor& output) {
  switch (a.type()) {
    case DType::Float32: return gemm_of_type<Reference, float>(a, b, bias, output);
    case DType::Float16: return gemm_of_type<Reference, __half>(a, b, bias, output);
    case DType::BFloat16: return gemm_of_type<Reference, __nv_bfloat16>(a, b, bias, output);
    default: throw std::invalid_argument("CUDA GEMM expects float32, float16 or bfloat16");
  }
}

enum class Backend { Native, Split, Blas, Hybrid };
thread_local Backend backend = Backend::Native;

struct Record {
  Event begin, end;
  std::array<double, 7> values;
  explicit Record(Device device) : begin(device), end(device) {}
};

thread_local bool tracing = false;
thread_local std::vector<Record> records;

template<class T>
__global__ void add_bias(T* output, const T* bias, unsigned cols, unsigned count) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) output[i] = from_float<T>(to_float(output[i]) + to_float(bias[i % cols]));
}

void selected_gemm(const Tensor& a, const Tensor& b, const Tensor* bias, Tensor& output) {
  if (!output.numel()) return;
  // Keep odd half-precision contractions on the native path. In particular
  // the tied vocabulary can be odd in M, N or K depending on the pass.
  const bool blas = backend == Backend::Blas ||
      (backend == Backend::Hybrid && (a.type() == DType::Float32 ||
       ((a.size(-2) | b.size(-1) | a.size(-1)) & 7) == 0));
  if (tracing) {
    auto& record = records.emplace_back(output.device());
    auto p = gemm_problem(a, b, output.numel());
    record.values = {double(p.m), double(p.n), double(p.k), double(p.batches),
                     double(bias != nullptr), double(blas), 0.0};
    record.begin.record();
  }
  if (backend == Backend::Native) {
    gemm_dispatch<false>(a, b, bias, output);
  } else {
    // Both split modes round the product to the output dtype before
    // adding bias. This isolates the GEMM change from epilogue fusion.
    if (blas) gemm_dispatch<true>(a, b, nullptr, output);
    else gemm_dispatch<false>(a, b, nullptr, output);
    if (bias) {
      auto run = [&](auto* dst) {
        using T = std::remove_pointer_t<decltype(dst)>;
        add_bias<<<blocks(output.numel(), 256), 256, 0, stream(output.device())>>>(
            dst, ptr<T>(*bias), b.size(-1), output.numel());
      };
      if (a.type() == DType::Float32) run(ptr<float>(output));
      else if (a.type() == DType::Float16) run(ptr<__half>(output));
      else run(ptr<__nv_bfloat16>(output));
      check_launch("GEMM split bias");
    }
  }
  if (tracing) records.back().end.record();
}

}  // namespace

std::string set_matmul_backend(const std::string& name) {
  const char* previous = backend == Backend::Native ? "native" :
                         backend == Backend::Split ? "native-split" :
                         backend == Backend::Hybrid ? "hybrid" : "cublas";
  if (name == "native") backend = Backend::Native;
  else if (name == "native-split") backend = Backend::Split;
  else if (name == "cublas") backend = Backend::Blas;
  else if (name == "hybrid") backend = Backend::Hybrid;
  else throw std::invalid_argument("Expected native, native-split, cublas or hybrid");
  return previous;
}

void start_gemm_trace() {
  if (tracing) throw std::logic_error("A GEMM trace is already active");
  records.clear();
  tracing = true;
}

std::vector<std::array<double, 7>> finish_gemm_trace() {
  tracing = false;
  std::vector<std::array<double, 7>> result;
  for (auto& r : records) {
    r.values.back() = r.begin.elapsed_time(r.end);
    result.push_back(r.values);
  }
  records.clear();
  return result;
}

void gemm(const Tensor& a, const Tensor& b, Tensor& output) {
  selected_gemm(a, b, nullptr, output);
}

void gemm_bias(const Tensor& a, const Tensor& b, const Tensor& bias, Tensor& output) {
  selected_gemm(a, b, &bias, output);
}

void native_gemm(const Tensor& a, const Tensor& b, Tensor& output) {
  gemm_dispatch<false>(a, b, nullptr, output);
}

void cublas_gemm(const Tensor& a, const Tensor& b, Tensor& output) {
  gemm_dispatch<true>(a, b, nullptr, output);
}

}  // namespace at::cuda
