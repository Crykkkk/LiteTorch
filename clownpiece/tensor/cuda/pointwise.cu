#include "pointwise_layout.cuh"
#include "graph.h"

#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace at::cuda {
namespace {

using namespace pointwise;

template <class T>
struct TypeTag { using type = T; };

template <class F>
void dispatch_float(DType type, F fn) {
  switch (type) {
    case DType::Float32: return fn(TypeTag<float>{});
    case DType::Float16: return fn(TypeTag<__half>{});
    case DType::BFloat16: return fn(TypeTag<__nv_bfloat16>{});
    default: throw std::invalid_argument("CUDA arithmetic requires floating-point tensors");
  }
}

template <class F>
void dispatch_type(DType type, F fn) {
  switch (type) {
    case DType::Int32: return fn(TypeTag<int32_t>{});
    case DType::Int64: return fn(TypeTag<int64_t>{});
    default: return dispatch_float(type, fn);
  }
}

template <class T>
__device__ __forceinline__ float as_float(T value) {
  if constexpr (std::is_same_v<T, __half>) return __half2float(value);
  else if constexpr (std::is_same_v<T, __nv_bfloat16>) return __bfloat162float(value);
  else return static_cast<float>(value);
}

template <class T>
__host__ __device__ inline T from_float(float value) {
  if constexpr (std::is_same_v<T, __half>) return __float2half_rn(value);
  else if constexpr (std::is_same_v<T, __nv_bfloat16>) return __float2bfloat16_rn(value);
  else return static_cast<T>(value);
}

template <class T, unsigned Width>
struct alignas(sizeof(T) * Width) Pack {
  T lane[Width];
};

template <unsigned Width, class T>
__device__ __forceinline__ Pack<T, Width> load_pack(const T* p, bool broadcast) {
  if (!broadcast) return *reinterpret_cast<const Pack<T, Width>*>(p);

  T value = *p;
  Pack<T, Width> result;
  #pragma unroll
  for (unsigned lane = 0; lane < Width; ++lane) result.lane[lane] = value;
  return result;
}

template <unsigned Width, class T>
bool pack_aligned(const T* p) {
  return reinterpret_cast<uintptr_t>(p) % (sizeof(T) * Width) == 0;
}

template <unsigned Width, class T>
unsigned alignment_prefix(const T* p) {
  return (Width - reinterpret_cast<uintptr_t>(p) / sizeof(T) % Width) % Width;
}

template <class D, class S, class Op>
struct UnaryTransform {
  static constexpr size_t kOperands = 2;
  static constexpr unsigned kWidth = 16 / std::max(sizeof(D), sizeof(S));
  D* dst;
  const S* src;
  Op op;

  bool aligned(unsigned start, int broadcast) const {
    return pack_aligned<kWidth>(dst + start) &&
           ((broadcast & 2) || pack_aligned<kWidth>(src + start));
  }

  __device__ __forceinline__ void element(Offsets<2> offsets) const {
    dst[offsets.address[0]] = op(src[offsets.address[1]]);
  }

  __device__ __forceinline__ void pack(Offsets<2> offsets, int broadcast) const {
    const auto input = load_pack<kWidth>(src + offsets.address[1], broadcast & 2);
    Pack<D, kWidth> output;
    #pragma unroll
    for (unsigned lane = 0; lane < kWidth; ++lane) output.lane[lane] = op(input.lane[lane]);
    *reinterpret_cast<Pack<D, kWidth>*>(dst + offsets.address[0]) = output;
  }
};

template <class T, class Op>
struct BinaryTransform {
  static constexpr size_t kOperands = 3;
  static constexpr unsigned kWidth = 16 / sizeof(T);
  T* dst;
  const T* a;
  const T* b;
  Op op;

  bool aligned(unsigned start, int broadcast) const {
    return pack_aligned<kWidth>(dst + start) &&
           ((broadcast & 2) || pack_aligned<kWidth>(a + start)) &&
           ((broadcast & 4) || pack_aligned<kWidth>(b + start));
  }

  __device__ __forceinline__ void element(Offsets<3> offsets) const {
    dst[offsets.address[0]] = op(a[offsets.address[1]], b[offsets.address[2]]);
  }

  __device__ __forceinline__ void pack(Offsets<3> offsets, int broadcast) const {
    const auto left = load_pack<kWidth>(a + offsets.address[1], broadcast & 2);
    const auto right = load_pack<kWidth>(b + offsets.address[2], broadcast & 4);
    Pack<T, kWidth> output;
    #pragma unroll
    for (unsigned lane = 0; lane < kWidth; ++lane) {
      output.lane[lane] = op(left.lane[lane], right.lane[lane]);
    }
    *reinterpret_cast<Pack<T, kWidth>*>(dst + offsets.address[0]) = output;
  }
};

template <class T>
struct FillTransform {
  static constexpr size_t kOperands = 1;
  static constexpr unsigned kWidth = 16 / sizeof(T);
  T* dst;
  T value;

  bool aligned(unsigned start, int) const { return pack_aligned<kWidth>(dst + start); }

  __device__ __forceinline__ void element(Offsets<1> offsets) const {
    dst[offsets.address[0]] = value;
  }

  __device__ __forceinline__ void pack(Offsets<1> offsets, int) const {
    Pack<T, kWidth> output;
    #pragma unroll
    for (unsigned lane = 0; lane < kWidth; ++lane) output.lane[lane] = value;
    *reinterpret_cast<Pack<T, kWidth>*>(dst + offsets.address[0]) = output;
  }
};

template <class Transform, class Mapping>
__global__ void element_kernel(unsigned n, Transform transform, const __grid_constant__ Mapping map) {
  for (unsigned i = thread_index(); i < n; i += grid_stride()) transform.element(map(i));
}

template <class Transform, class Mapping>
__global__ void pack_kernel(unsigned n, Transform transform, const __grid_constant__ Mapping map, unsigned head, int broadcast) {
  constexpr unsigned width = Transform::kWidth;
  unsigned packs = (n - head) / width;
  unsigned tail = head + packs * width;
  unsigned i = thread_index();
  if (i < head) transform.element(map(i));
  if (i < n - tail) transform.element(map(tail + i));
  for (; i < packs; i += grid_stride()) transform.pack(map(head + i * width), broadcast);
}

template <class Transform>
void launch_strided(Transform transform, Layout<Transform::kOperands> layout, cudaStream_t exec) {
  constexpr unsigned width = Transform::kWidth;
  unsigned n = layout.count;
  if constexpr (Transform::kOperands == 3) {
    const auto& inner = layout.axes[0];
    const auto& outer = layout.axes[1];
    if (layout.rank == 2 && inner.stride[0] == 1 && inner.stride[1] == 1 && inner.stride[2] == 1 &&
        outer.stride[0] == inner.divider.extent &&
        ((outer.stride[1] == 0 && outer.stride[2] == outer.stride[0]) ||
         (outer.stride[2] == 0 && outer.stride[1] == outer.stride[0]))) {
      BroadcastRow map{inner.divider, outer.stride[1] == 0};
      if (n >= 128 * width && inner.divider.extent % width == 0 && transform.aligned(0, 0))
        pack_kernel<<<blocks_for(n / width), kThreads, 0, exec>>>(n, transform, map, 0, 0);
      else
        element_kernel<<<blocks_for(n), kThreads, 0, exec>>>(n, transform, map);
      return;
    }
  }
  int broadcast = layout.pack_broadcast_mask(width);
  unsigned head = layout.rank == 1 ? alignment_prefix<width>(transform.dst) : 0;
  if (n >= 128 * width && broadcast >= 0 && transform.aligned(head, broadcast)) {
    pack_kernel<<<blocks_for((n - head) / width), kThreads, 0, exec>>>(
        n, transform, layout, head, broadcast);
  } else {
    element_kernel<<<blocks_for(n), kThreads, 0, exec>>>(n, transform, layout);
  }
}

template <class Transform>
void launch_transform(Transform transform, const std::array<const Tensor*, Transform::kOperands>& tensors,
                      cudaStream_t exec, const char* label, bool skip_broadcast = false) {
  constexpr unsigned width = Transform::kWidth;
  constexpr size_t operands = Transform::kOperands;
  unsigned n = tensors[0]->numel();
  const bool flat = std::all_of(tensors.begin(), tensors.end(),
                                [](const Tensor* tensor) { return tensor->is_contiguous(); });

  if (flat) {
    unsigned head = alignment_prefix<width>(transform.dst);
    if (n >= 128 * width && transform.aligned(head, 0)) {
      pack_kernel<<<blocks_for((n - head) / width), kThreads, 0, exec>>>(
          n, transform, Flat<operands>{}, head, 0);
    } else {
      element_kernel<<<blocks_for(n), kThreads, 0, exec>>>(n, transform, Flat<operands>{});
    }
  } else {
    auto layout = make_layout(tensors, -1, !tensors[0]->is_contiguous(), skip_broadcast);
    launch_strided(transform, layout, exec);
  }
  check_launch(label);
}

template <Unary Op>
__device__ __forceinline__ float unary_value(float x, float p, float q) {
  if constexpr (Op == Unary::Neg) return -x;
  else if constexpr (Op == Unary::Sign) return x == 0 ? 0.f : (x > 0 ? 1.f : -1.f);
  else if constexpr (Op == Unary::Abs) return x < -x ? -x : x;
  else if constexpr (Op == Unary::Sin) return sinf(x);
  else if constexpr (Op == Unary::Cos) return cosf(x);
  else if constexpr (Op == Unary::Tanh) return tanhf(x);
  else if constexpr (Op == Unary::Clamp) {
    float low = p < x ? x : p;
    return low < q ? low : q;
  } else if constexpr (Op == Unary::Log) return logf(x);
  else if constexpr (Op == Unary::Exp) return expf(x);
  else if constexpr (Op == Unary::Pow) return powf(x, p);
  else return sqrtf(x);
}

template <class T, Unary Op>
struct UnaryArithmetic {
  float p, q;

  __device__ __forceinline__ T operator()(T x) const {
    return from_float<T>(unary_value<Op>(as_float(x), p, q));
  }
};

template <Binary Op>
__device__ __forceinline__ float binary_value(float a, float b) {
  if constexpr (Op == Binary::Add) return a + b;
  else if constexpr (Op == Binary::Sub) return a - b;
  else if constexpr (Op == Binary::Mul) return a * b;
  else if constexpr (Op == Binary::Div) return a / b;
  else if constexpr (Op == Binary::Eq) return a == b;
  else if constexpr (Op == Binary::Ne) return a != b;
  else if constexpr (Op == Binary::Lt) return a < b;
  else if constexpr (Op == Binary::Le) return a <= b;
  else if constexpr (Op == Binary::Gt) return a > b;
  else return a >= b;
}

template <class T, Binary Op>
struct BinaryArithmetic {
  __device__ __forceinline__ T operator()(T a, T b) const {
    return from_float<T>(binary_value<Op>(as_float(a), as_float(b)));
  }
};

template <class T, Binary Op>
struct ScalarArithmetic {
  float value;
  bool left;

  __device__ __forceinline__ T operator()(T x) const {
    float input = as_float(x);
    return from_float<T>(left ? binary_value<Op>(value, input) : binary_value<Op>(input, value));
  }
};

template <class T>
struct AddScaled {
  float alpha;

  __device__ __forceinline__ T operator()(T dst, T src) const {
    return from_float<T>(fmaf(alpha, as_float(src), as_float(dst)));
  }
};

template <class T>
struct Square {
  __device__ __forceinline__ T operator()(T value) const {
    float x = as_float(value);
    return from_float<T>(x * x);
  }
};

template <class F>
void dispatch_unary(Unary op, F fn) {
  switch (op) {
    case Unary::Neg: return fn(std::integral_constant<Unary, Unary::Neg>{});
    case Unary::Sign: return fn(std::integral_constant<Unary, Unary::Sign>{});
    case Unary::Abs: return fn(std::integral_constant<Unary, Unary::Abs>{});
    case Unary::Sin: return fn(std::integral_constant<Unary, Unary::Sin>{});
    case Unary::Cos: return fn(std::integral_constant<Unary, Unary::Cos>{});
    case Unary::Tanh: return fn(std::integral_constant<Unary, Unary::Tanh>{});
    case Unary::Clamp: return fn(std::integral_constant<Unary, Unary::Clamp>{});
    case Unary::Log: return fn(std::integral_constant<Unary, Unary::Log>{});
    case Unary::Exp: return fn(std::integral_constant<Unary, Unary::Exp>{});
    case Unary::Pow: return fn(std::integral_constant<Unary, Unary::Pow>{});
    case Unary::Sqrt: return fn(std::integral_constant<Unary, Unary::Sqrt>{});
  }
  throw std::invalid_argument("Unknown CUDA unary operation");
}

template <class F>
void dispatch_binary(Binary op, F fn) {
  switch (op) {
    case Binary::Add: return fn(std::integral_constant<Binary, Binary::Add>{});
    case Binary::Sub: return fn(std::integral_constant<Binary, Binary::Sub>{});
    case Binary::Mul: return fn(std::integral_constant<Binary, Binary::Mul>{});
    case Binary::Div: return fn(std::integral_constant<Binary, Binary::Div>{});
    case Binary::Eq: return fn(std::integral_constant<Binary, Binary::Eq>{});
    case Binary::Ne: return fn(std::integral_constant<Binary, Binary::Ne>{});
    case Binary::Lt: return fn(std::integral_constant<Binary, Binary::Lt>{});
    case Binary::Le: return fn(std::integral_constant<Binary, Binary::Le>{});
    case Binary::Gt: return fn(std::integral_constant<Binary, Binary::Gt>{});
    case Binary::Ge: return fn(std::integral_constant<Binary, Binary::Ge>{});
  }
  throw std::invalid_argument("Unknown CUDA binary operation");
}

}  // namespace

void unary(const Tensor& x, Tensor& out, Unary op, float p, float q) {
  if (!out.numel()) return;
  if (op == Unary::Pow && p == 1.f) return copy(out, x);
  auto exec = stream(out.device());
  dispatch_float(x.type(), [&](auto type) {
    using T = typename decltype(type)::type;
    if (op == Unary::Pow && p == 2.f) {
      launch_transform(UnaryTransform<T, T, Square<T>>{ptr<T>(out), ptr<T>(x), {}},
                       {&out, &x}, exec, "CUDA square");
      return;
    }
    dispatch_unary(op, [&](auto operation) {
      using Fn = UnaryArithmetic<T, decltype(operation)::value>;
      launch_transform(UnaryTransform<T, T, Fn>{ptr<T>(out), ptr<T>(x), {p, q}},
                       {&out, &x}, exec, "CUDA unary operation");
    });
  });
}

void binary(const Tensor& a, const Tensor& b, Tensor& out, Binary op) {
  if (!out.numel()) return;
  auto exec = stream(out.device());
  dispatch_float(out.type(), [&](auto type) {
    using T = typename decltype(type)::type;
    dispatch_binary(op, [&](auto operation) {
      using Fn = BinaryArithmetic<T, decltype(operation)::value>;
      launch_transform(BinaryTransform<T, Fn>{ptr<T>(out), ptr<T>(a), ptr<T>(b), {}},
                       {&out, &a, &b}, exec, "CUDA binary operation");
    });
  });
}

void scalar(const Tensor& x, Tensor& out, Binary op, float value, bool scalar_left) {
  if (!out.numel()) return;
  auto exec = stream(out.device());
  dispatch_float(out.type(), [&](auto type) {
    using T = typename decltype(type)::type;
    dispatch_binary(op, [&](auto operation) {
      using Fn = ScalarArithmetic<T, decltype(operation)::value>;
      launch_transform(UnaryTransform<T, T, Fn>{ptr<T>(out), ptr<T>(x), {value, scalar_left}},
                       {&out, &x}, exec, "CUDA scalar operation");
    });
  });
}

void add_scaled(const Tensor& dst, const Tensor& src, float alpha) {
  if (!dst.numel()) return;
  auto exec = stream(dst.device());
  dispatch_float(dst.type(), [&](auto type) {
    using T = typename decltype(type)::type;
    auto* data = ptr<T>(dst);
    launch_transform(BinaryTransform<T, AddScaled<T>>{data, data, ptr<T>(src), {alpha}},
                     {&dst, &dst, &src}, exec, "CUDA scaled add");
  });
}

namespace {

template <class D, class S>
struct Convert {
  __device__ __forceinline__ D operator()(S x) const {
    if constexpr (std::is_same_v<D, S>) return x;
    else if constexpr (std::is_integral_v<D> && std::is_integral_v<S>) return static_cast<D>(x);
    else return from_float<D>(as_float(x));
  }
};

template <class D>
__host__ __device__ inline bool fits_integer(float x) {
  constexpr float limit = std::is_same_v<D, int32_t> ? 0x1p31f : 0x1p63f;
  return x >= -limit && x < limit;
}

template <class D, class S>
struct FitsInteger {
  __device__ bool operator()(S x) const {
    if constexpr (std::is_integral_v<S>) return x >= INT32_MIN && x <= INT32_MAX;
    else return fits_integer<D>(as_float(x));
  }
};

template <class S, class Predicate, class Mapping>
__global__ void validate_kernel(unsigned n, const S* src, Predicate valid, Mapping map, int* failed) {
  for (unsigned i = thread_index(); i < n; i += grid_stride()) {
    if (!valid(src[map(i).address[0]])) {
      atomicExch(failed, 1);
      return;
    }
  }
}

template <class Launch>
bool validate_values(const Tensor& src, cudaStream_t exec, Launch launch) {
  Tensor status({1}, DType::Int32, src.device());
  int* failed = ptr<int>(status);
  check(cudaMemsetAsync(failed, 0, sizeof(int), exec), "initialize CUDA validation status");
  if (src.is_contiguous()) launch(Flat<1>{}, failed);
  else launch(make_layout<1>({&src}), failed);
  check_launch("validate CUDA tensor values");
  int result;
  check(cudaMemcpyAsync(&result, failed, sizeof(int), cudaMemcpyDeviceToHost, exec), "read CUDA validation status");
  check(cudaStreamSynchronize(exec), "wait for CUDA value validation");
  return result == 0;
}

template <class S, class Predicate>
bool all_valid(const Tensor& src, Predicate valid, cudaStream_t exec) {
  return validate_values(src, exec, [&](auto map, int* failed) {
    validate_kernel<<<blocks_for(src.numel()), kThreads, 0, exec>>>(
        src.numel(), ptr<S>(src), valid, map, failed);
  });
}

template <class D, class S>
__global__ void transpose_copy_kernel(D* dst, const S* src, unsigned width, unsigned height,
                                      unsigned dst_pitch, unsigned src_pitch, Divider tiles_x,
                                      unsigned tile_count) {
  constexpr unsigned side = 32;
  constexpr unsigned strip = 8;
  constexpr unsigned pitch = side + 1;
  __shared__ __align__(16) unsigned char tile_bytes[sizeof(S) * side * pitch];
  auto* tile = reinterpret_cast<S*>(tile_bytes);
  for (unsigned block = blockIdx.x; block < tile_count; block += gridDim.x) {
    unsigned tx;
    unsigned ty = tiles_x.divmod(block, tx);
    unsigned row_base = ty * side;
    unsigned col_base = tx * side;

    unsigned row = row_base + threadIdx.x;
    #pragma unroll
    for (unsigned j = 0; j < side; j += strip) {
      unsigned col = col_base + threadIdx.y + j;
      if (row < height && col < width) {
        tile[(threadIdx.y + j) * pitch + threadIdx.x] = src[static_cast<size_t>(col) * src_pitch + row];
      }
    }
    __syncthreads();

    unsigned col = col_base + threadIdx.x;
    #pragma unroll
    for (unsigned j = 0; j < side; j += strip) {
      row = row_base + threadIdx.y + j;
      if (row < height && col < width) {
        dst[static_cast<size_t>(row) * dst_pitch + col] = Convert<D, S>{}(tile[threadIdx.x * pitch + threadIdx.y + j]);
      }
    }
    __syncthreads();
  }
}

template <class D, class S>
void typed_copy(const Tensor& dst, const Tensor& src, cudaStream_t exec) {
  if constexpr (std::is_integral_v<D> && (!std::is_integral_v<S> || sizeof(D) < sizeof(S))) {
    if (!all_valid<S>(src, FitsInteger<D, S>{}, exec)) {
      throw std::overflow_error("Cannot represent value as destination integer dtype");
    }
  }

  auto transform = UnaryTransform<D, S, Convert<D, S>>{ptr<D>(dst), ptr<S>(src), {}};
  if (dst.is_contiguous() && src.is_contiguous()) {
    launch_transform(transform, {&dst, &src}, exec, "CUDA copy or cast");
  } else if (dst.get_shape() == src.get_shape()) {
    auto layout = make_layout<2>({&dst, &src}, -1, !dst.is_contiguous());
    const auto& inner = layout.axes[0];
    const auto& outer = layout.axes[1];
    unsigned width = inner.divider.extent;
    unsigned height = outer.divider.extent;
    if (layout.rank == 2 && width >= 16 && height >= 16 && inner.stride[0] == 1 && outer.stride[1] == 1 &&
        outer.stride[0] >= width && inner.stride[1] >= height) {
      unsigned tiles_x = (width + 31) / 32;
      unsigned tile_count = tiles_x * ((height + 31) / 32);
      transpose_copy_kernel<<<std::min(tile_count, 4096u), dim3(32, 8), 0, exec>>>(
          transform.dst, transform.src, width, height, outer.stride[0], inner.stride[1],
          Divider::make(tiles_x), tile_count);
    } else {
      launch_strided(transform, layout, exec);
    }
    check_launch("CUDA copy or cast");
  } else {
    unsigned n = dst.numel();
    Remapped layout{make_layout<1>({&dst}), make_layout<1>({&src})};
    element_kernel<<<blocks_for(n), kThreads, 0, exec>>>(n, transform, layout);
    check_launch("CUDA copy between shapes");
  }
}

template <class I>
__device__ __forceinline__ int scatter_target(I value, unsigned extent) {
  if constexpr (std::is_integral_v<I>) {
    return value >= 0 && static_cast<uint64_t>(value) < extent ? static_cast<int>(value) : -1;
  } else {
    float x = as_float(value);
    if (!(x >= 0.f && x < 0x1p31f)) return -1;
    unsigned target = static_cast<unsigned>(x);
    return target < extent && static_cast<float>(target) == x ? static_cast<int>(target) : -1;
  }
}

template <class I, class Mapping>
__global__ void compact_ids(const I* index, int* ids, unsigned n, unsigned extent,
                            const __grid_constant__ Mapping map, int* failed) {
  for (unsigned i = thread_index(); i < n; i += grid_stride()) {
    int id = scatter_target(index[map(i).address[0]], extent);
    if (id < 0) atomicExch(failed, 1);
    ids[i] = id;
  }
}

template <class I>
struct InBounds {
  unsigned extent;

  __device__ bool operator()(I value) const { return scatter_target(value, extent) >= 0; }
};

struct ScatterLayout {
  Layout<3> rows;
  Divider entries;
  unsigned extent, dst_dim_stride, index_dim_stride, src_dim_stride;
};

template <class T, class I, bool OneEntry>
__global__ void scatter_rows_kernel(T* dst, const I* index, const T* src, ScatterLayout layout) {
  for (unsigned row = thread_index(); row < layout.rows.count; row += grid_stride()) {
    auto offsets = layout.rows(row);
    if constexpr (OneEntry) {
      int target = scatter_target(index[offsets.address[1]], layout.extent);
      if (target >= 0) {
        dst[offsets.address[0] + static_cast<size_t>(target) * layout.dst_dim_stride] = src[offsets.address[2]];
      }
    } else {
      for (unsigned k = 0; k < layout.entries.extent; ++k) {
        auto i = offsets.address[1] + static_cast<size_t>(k) * layout.index_dim_stride;
        int target = scatter_target(index[i], layout.extent);
        if (target >= 0) {
          auto from = offsets.address[2] + static_cast<size_t>(k) * layout.src_dim_stride;
          dst[offsets.address[0] + static_cast<size_t>(target) * layout.dst_dim_stride] = src[from];
        }
      }
    }
  }
}

template <class I>
__global__ void find_scatter_winners(unsigned n, const I* index, ScatterLayout layout, int* winner) {
  for (unsigned i = thread_index(); i < n; i += grid_stride()) {
    unsigned entry;
    unsigned row = layout.entries.divmod(i, entry);
    auto offsets = layout.rows(row);
    int target = scatter_target(index[offsets.address[1] + static_cast<size_t>(entry) * layout.index_dim_stride],
                                layout.extent);
    if (target >= 0) atomicMax(winner + row * layout.extent + target, static_cast<int>(entry + 1));
  }
}

template <class T, class I>
__global__ void write_scatter_winners(unsigned n, T* dst, const I* index, const T* src,
                                      ScatterLayout layout, const int* winner) {
  for (unsigned i = thread_index(); i < n; i += grid_stride()) {
    unsigned entry;
    unsigned row = layout.entries.divmod(i, entry);
    auto offsets = layout.rows(row);
    int target = scatter_target(index[offsets.address[1] + static_cast<size_t>(entry) * layout.index_dim_stride],
                                layout.extent);
    if (target >= 0 && winner[row * layout.extent + target] == static_cast<int>(entry + 1)) {
      auto from = offsets.address[2] + static_cast<size_t>(entry) * layout.src_dim_stride;
      dst[offsets.address[0] + static_cast<size_t>(target) * layout.dst_dim_stride] = src[from];
    }
  }
}

template <class T, class I>
void launch_scatter(const Tensor& dst, const Tensor& index, const Tensor& src,
                    ScatterLayout layout, cudaStream_t exec) {
  auto* output = ptr<T>(dst);
  const auto* indices = ptr<I>(index);
  const auto* values = ptr<T>(src);
  if (layout.entries.extent == 1) {
    scatter_rows_kernel<T, I, true><<<blocks_for(layout.rows.count), kThreads, 0, exec>>>(
        output, indices, values, layout);
  } else if (layout.entries.extent >= 64 && layout.rows.count < 4096 &&
             dst.numel() <= (8 << 20) && static_cast<size_t>(dst.numel()) <= 4 * size_t(src.numel())) {
    // Parallelize long rows via an atomic last-writer selection when the
    // destination-sized table is modest. Each final write has one owner.
    Tensor winners({dst.numel()}, DType::Int32, dst.device());
    int* table = ptr<int>(winners);
    check(cudaMemsetAsync(table, 0, dst.numel() * sizeof(int), exec), "initialize CUDA scatter winners");
    unsigned n = src.numel();
    find_scatter_winners<<<blocks_for(n), kThreads, 0, exec>>>(n, indices, layout, table);
    check_launch("find CUDA scatter winners");
    write_scatter_winners<<<blocks_for(n), kThreads, 0, exec>>>(n, output, indices, values, layout, table);
    check_launch("write CUDA scatter winners");
    return;
  } else {
    // Assigning one thread to a row preserves source order for repeated indices.
    scatter_rows_kernel<T, I, false><<<blocks_for(layout.rows.count), kThreads, 0, exec>>>(
        output, indices, values, layout);
  }
  check_launch("CUDA scatter");
}

void scatter_impl(const Tensor& dst, int dim, const Tensor& index, const Tensor& src, bool trusted_max) {
  if (!src.numel()) return;
  const unsigned extent = dst.size(dim);
  if (!extent) throw std::runtime_error("index value out of bounds");
  const unsigned entries = src.size(dim);
  ScatterLayout layout{make_layout<3>({&dst, &index, &src}, dim, true), Divider::make(entries), extent,
                       static_cast<unsigned>(dst.get_stride()[dim]), static_cast<unsigned>(index.get_stride()[dim]),
                       static_cast<unsigned>(src.get_stride()[dim])};
  auto exec = stream(dst.device());
  dispatch_type(index.type(), [&](auto type) {
    using I = typename decltype(type)::type;
    if (!trusted_max && !all_valid<I>(index, InBounds<I>{extent}, exec)) {
      throw std::runtime_error("Invalid scatter index");
    }

    // Scatter is a bitwise move because Tensor checks the value dtype first.
    switch (element_size(dst.type())) {
      case 2: return launch_scatter<uint16_t, I>(dst, index, src, layout, exec);
      case 4: return launch_scatter<uint32_t, I>(dst, index, src, layout, exec);
      case 8: return launch_scatter<uint64_t, I>(dst, index, src, layout, exec);
      default: throw std::invalid_argument("Unsupported CUDA scatter dtype");
    }
  });
}

}  // namespace

void copy(const Tensor& dst, const Tensor& src) {
  if (!dst.numel()) return;
  auto exec = stream(dst.device());
  if (dst.type() == src.type() && dst.is_contiguous() && src.is_contiguous()) {
    size_t width = element_size(dst.type());
    auto* to = static_cast<char*>(dst.get_storage().raw()) + size_t(dst.get_offset()) * width;
    const auto* from = static_cast<const char*>(src.get_storage().raw()) + size_t(src.get_offset()) * width;
    if (to != from) {
      check(cudaMemcpyAsync(to, from, dst.numel() * width, cudaMemcpyDeviceToDevice, exec), "CUDA copy tensor");
    }
    return;
  }

  dispatch_type(dst.type(), [&](auto dst_type) {
    using D = typename decltype(dst_type)::type;
    dispatch_type(src.type(), [&](auto src_type) {
      using S = typename decltype(src_type)::type;
      typed_copy<D, S>(dst, src, exec);
    });
  });
}

void fill(const Tensor& dst, float value) {
  if (!dst.numel()) return;
  auto exec = stream(dst.device());
  dispatch_type(dst.type(), [&](auto type) {
    using T = typename decltype(type)::type;
    if constexpr (std::is_integral_v<T>) {
      if (!fits_integer<T>(value)) throw std::overflow_error("Cannot represent value as destination integer dtype");
    }
    auto* data = ptr<T>(dst);
    T converted = from_float<T>(value);
    bool zero_bytes = value == 0.f && !std::signbit(value);
    if constexpr (std::is_integral_v<T>) zero_bytes = converted == 0;
    if (zero_bytes && dst.is_contiguous()) {
      check(cudaMemsetAsync(data, 0, dst.numel() * sizeof(T), exec), "CUDA fill zero");
    } else {
      launch_transform(FillTransform<T>{data, converted}, {&dst}, exec, "CUDA fill", true);
    }
  });
}

void pack_inputs(const std::vector<GraphInput>& inputs, const Tensor& status) {
  const auto device = status.device();
  for (const auto& in : inputs) {
    if (in.source.device() != device || !is_integer(in.source.type()) ||
        in.source.get_shape() != in.packed.get_shape())
      throw std::invalid_argument("Expected matching integer graph inputs");
  }
  auto exec = stream(device);
  auto* failed = ptr<int>(status);
  check(cudaMemsetAsync(failed, 0, sizeof(int), exec), "reset batch status");
  for (const auto& in : inputs) {
    const auto& x = in.source;
    auto launch = [&](auto* data, auto map) {
      compact_ids<<<blocks_for(x.numel()), kThreads, 0, exec>>>(
          data, ptr<int>(in.packed), x.numel(), in.extent, map, failed);
    };
    auto pack = [&](auto* data) {
      if (x.is_contiguous()) launch(data, Flat<1>{});
      else launch(data, make_layout<1>({&x}));
    };
    if (x.type() == DType::Int32) pack(ptr<int32_t>(x));
    else pack(ptr<int64_t>(x));
  }
  check_launch("pack graph inputs");
  int result;
  check(cudaMemcpyAsync(&result, failed, sizeof(int), cudaMemcpyDeviceToHost, exec), "read batch status");
  check(cudaStreamSynchronize(exec), "validate graph inputs");
  if (result) throw std::out_of_range("Token, target or position outside embedding range");
}

void prepare_indices(const Tensor& index, int extent, Tensor& ids) {
  if (capture_indices(index, extent, ids)) return;
  auto exec = stream(index.device());
  dispatch_type(index.type(), [&](auto tag) {
    using I = typename decltype(tag)::type;
    const bool valid = validate_values(index, exec, [&](auto map, int* failed) {
      compact_ids<<<blocks_for(index.numel()), kThreads, 0, exec>>>(
          ptr<I>(index), ptr<int>(ids), index.numel(), extent, map, failed);
    });
    if (!valid) throw std::out_of_range("Expected an integral index in range");
  });
}

void scatter(const Tensor& dst, int dim, const Tensor& index, const Tensor& src) {
  scatter_impl(dst, dim, index, src, false);
}

void scatter_max_indices(const Tensor& dst, int dim, const Tensor& index, const Tensor& src) {
  if (src.size(dim) != 1) throw std::invalid_argument("Expected one max index per slice");
  scatter_impl(dst, dim, index, src, true);
}

}  // namespace at::cuda
