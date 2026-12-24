#include "pointwise_layout.cuh"

namespace at::cuda {
namespace {

using namespace pointwise;

// The index selects one coordinate. The other coordinates come from
// the output and may cover only a prefix of the corresponding input axes.
struct GatherMap {
  Divider inner, entries;
  unsigned extent, stride;
  bool dense;
  Layout<2> rows;

  __device__ __forceinline__ size_t operator()(unsigned i, int id) const {
    unsigned col, slot;
    const unsigned group = inner.divmod(i, col);
    const unsigned outer = entries.divmod(group, slot);
    if (dense) return (size_t(outer) * extent + id) * inner.extent + col;
    const unsigned row = outer * inner.extent + col;
    return rows(row).address[1] + size_t(id) * stride;
  }
};

GatherMap gather_map(const Tensor& table, const Tensor& ids, int dim) {
  unsigned inner = 1;
  bool dense = table.is_contiguous();
  for (int d = 0; d < ids.dim(); ++d) {
    if (d > dim) inner *= ids.size(d);
    if (d != dim && ids.size(d) != table.size(d)) dense = false;
  }
  GatherMap map{Divider::make(inner), Divider::make(ids.size(dim)), unsigned(table.size(dim)),
                unsigned(table.get_stride()[dim]), dense, {}};
  if (!dense) map.rows = make_layout<2>({&ids, &table}, dim);
  return map;
}

template<class T>
__global__ void gather_values(const T* src, const int* ids, T* dst, unsigned count,
                              const __grid_constant__ GatherMap map) {
  for (unsigned i = thread_index(); i < count; i += grid_stride()) {
    dst[i] = src[map(i, ids[i])];
  }
}

template<class T>
__global__ void read_rows(const T* table, const int* ids, T* dst, unsigned count,
                          Divider width, unsigned row_stride, unsigned feature_stride) {
  for (unsigned i = thread_index(); i < count; i += grid_stride()) {
    unsigned col;
    const unsigned row = width.divmod(i, col);
    dst[i] = table[size_t(ids[row]) * row_stride + size_t(col) * feature_stride];
  }
}

template<class T>
void read_values(const Tensor& x, const Tensor& ids, int dim, IndexMode mode,
                 Tensor& out, cudaStream_t queue) {
  auto* src = ptr<T>(x);
  auto* dst = ptr<T>(out);
  auto* index = ptr<int>(ids);
  unsigned count = out.numel();
  if (mode == IndexMode::Gather) {
    gather_values<<<blocks_for(count), kThreads, 0, queue>>>(
        src, index, dst, count, gather_map(x, ids, dim));
    return;
  }

  // A table row is one run of features. A stride between rows is legal
  // even for the vector path, provided every row starts on a 16-byte boundary.
  constexpr unsigned lanes = sizeof(uint4) / sizeof(T);
  unsigned width = x.size(1);
  unsigned pitch = x.get_stride()[0];
  if (x.get_stride()[1] == 1 && width % lanes == 0 && pitch % lanes == 0 &&
      (reinterpret_cast<uintptr_t>(src) & 15u) == 0) {
    read_rows<<<blocks_for(count / lanes), kThreads, 0, queue>>>(
        reinterpret_cast<const uint4*>(src), index, reinterpret_cast<uint4*>(dst),
        count / lanes, Divider::make(width / lanes), pitch / lanes, 1);
  } else {
    read_rows<<<blocks_for(count), kThreads, 0, queue>>>(
        src, index, dst, count, Divider::make(width), pitch, x.get_stride()[1]);
  }
}

struct EmbeddingMap {
  Divider width;
  unsigned extent;
  __device__ __forceinline__ size_t operator()(unsigned i, int id) const {
    return size_t(id) * width.extent + i;
  }
};

// Different tokens can select the same row. Accumulate directly in the
// logical input layout, then round to the parameter dtype once per element.
template<class T, class Mapping>
__global__ void accumulate(const T* grad, const int* ids, float* dx, unsigned count,
                           const __grid_constant__ Mapping map, bool scalar, bool unique) {
  for (unsigned i = thread_index(); i < count; i += grid_stride()) {
    unsigned entry = i, feature = i;
    if constexpr (std::is_same_v<Mapping, EmbeddingMap>) {
      entry = map.width.divmod(i, feature);
    }
    int id = ids[entry];
    if (unsigned(id) >= map.extent) continue;
    float value = float(grad[scalar ? 0 : i]);
    float* dest = dx + map(feature, id);
    if (unique) *dest = value;
    else atomicAdd(dest, value);
  }
}

// For short batches, one CTA per candidate row ballots matching positions.
// Only the first occurrence writes. The same input order is used on every
// replay, including the scatter into an existing tied-head gradient.
__global__ void ordered_rows(const float* grad, const int* ids, float* dx, int n, int width, int extent) {
  __shared__ unsigned matches[64];  // at most 2048 positions
  const int row = blockIdx.x, id = ids[row];
  if (unsigned(id) >= unsigned(extent)) return;
  bool earlier = false, later = false;
  for (int base = 0; base < n; base += blockDim.x) {
    const int i = base + threadIdx.x;
    const bool hit = i < n && ids[i] == id;
    earlier |= hit && i < row;
    later |= hit && i > row;
    unsigned mask = __ballot_sync(0xffffffff, hit && i > row);
    if (threadIdx.x % 32 == 0) matches[i / 32] = mask;
  }
  if (__syncthreads_or(earlier)) return;
  const bool repeated = __syncthreads_or(later);
  for (int col = threadIdx.x; col < width; col += blockDim.x) {
    float sum = dx[id * width + col] + grad[row * width + col];
    if (repeated) {
      for (int w = row / 32; w * 32 < n; ++w) {
        for (unsigned bits = matches[w]; bits; bits &= bits - 1) {
          const int pos = w * 32 + __ffs(bits) - 1;
          sum += grad[pos * width + col];
        }
      }
    }
    dx[id * width + col] = sum;
  }
}

}  // namespace

void indexed_read(const Tensor& x, const Tensor& ids, int dim, IndexMode mode, Tensor& out) {
  auto queue = stream(x.device());
  switch (element_size(x.type())) {
    case 2: read_values<uint16_t>(x, ids, dim, mode, out, queue); break;
    case 4: read_values<uint32_t>(x, ids, dim, mode, out, queue); break;
    case 8: read_values<uint64_t>(x, ids, dim, mode, out, queue); break;
    default: throw std::invalid_argument("Unsupported indexing dtype");
  }
  check_launch("CUDA indexed read");
}

void indexed_backward(const Tensor& grad, const Tensor& ids, int dim, IndexMode mode, Tensor& dx,
                      bool add_to_existing) {
  bool scalar = true;
  for (int d = 0; d < grad.dim(); ++d) {
    if (grad.size(d) > 1 && grad.get_stride()[d] != 0) scalar = false;
  }
  const Tensor values = scalar ? grad : grad.contiguous();
  auto queue = stream(dx.device());
  if (mode == IndexMode::Embedding && !scalar && grad.type() == DType::Float32 &&
      ids.numel() > 1 && ids.numel() <= 2048 && dx.size(1) >= 64) {
    ordered_rows<<<ids.numel(), 256, 0, queue>>>(ptr<float>(values), ptr<int>(ids), ptr<float>(dx),
                                                 ids.numel(), dx.size(1), dx.size(0));
    check_launch("ordered embedding gradient");
    return;
  }
  auto launch = [&](auto* data) {
    auto run = [&](auto map, bool unique) {
      accumulate<<<blocks_for(grad.numel()), kThreads, 0, queue>>>(
          data, ptr<int>(ids), ptr<float>(dx), grad.numel(), map, scalar, unique && !add_to_existing);
    };
    if (mode == IndexMode::Embedding) {
      run(EmbeddingMap{Divider::make(dx.size(1)), unsigned(dx.size(0))}, ids.numel() == 1);
    } else {
      run(gather_map(dx, ids, dim), ids.size(dim) == 1);
    }
  };
  if (grad.type() == DType::Float32) launch(ptr<float>(values));
  else if (grad.type() == DType::Float16) launch(ptr<__half>(values));
  else launch(ptr<__nv_bfloat16>(values));
  check_launch("CUDA indexed gradient");
}

}  // namespace at::cuda
