#include "common.cuh"

#include <climits>
#include <limits>
#include <math_constants.h>
#include <type_traits>

namespace at::cuda {
namespace {

constexpr unsigned warp_size = 32;
constexpr unsigned threads = 128;
constexpr unsigned warps = threads / warp_size;
constexpr unsigned full_warp = 0xffffffffu;

constexpr unsigned blocks_for(unsigned count, unsigned tile) {
  return count / tile + (count % tile != 0);
}

struct Offsets {
  size_t x;
  size_t dy;
};

struct Rows {
  struct Axis { unsigned size, x, dy; };

  unsigned rows, width, inner, x_step, dy_step;
  unsigned rank = 0;
  bool dense;
  // Tensor's signed 32-bit element limit permits at most 30 non-unit axes.
  Axis axes[30]{};

  __device__ __forceinline__ size_t output_offset(unsigned row) const {
    return inner == 1 ? size_t(row) * width
                       : size_t(row / inner) * width * inner + row % inner;
  }

  __device__ __forceinline__ Offsets offsets(unsigned row) const {
    if (dense) {
      const size_t pos = output_offset(row);
      return {pos, pos};
    }
    Offsets result{};
    for (unsigned d = rank; d > 1; --d) {
      const auto axis = axes[d - 1];
      const unsigned coordinate = row % axis.size;
      row /= axis.size;
      result.x += size_t(coordinate) * axis.x;
      result.dy += size_t(coordinate) * axis.dy;
    }
    return {result.x + size_t(row) * axes[0].x,
            result.dy + size_t(row) * axes[0].dy};
  }

  bool adjacent_rows() const {
    return x_step != 1 && rank && axes[rank - 1].size >= 16 &&
           axes[rank - 1].x <= 1 && axes[rank - 1].dy <= 1;
  }
};

Rows make_rows(const Tensor& x, int dim, const Tensor* dy = nullptr) {
  const auto& shape = x.get_shape();
  const auto& stride = x.get_stride();
  Rows layout{};
  layout.width = shape[dim];
  layout.rows = x.numel() / layout.width;
  layout.inner = 1;
  layout.x_step = stride[dim];
  layout.dy_step = dy ? dy->get_stride()[dim] : 0;
  layout.dense = x.is_contiguous() && (!dy || dy->is_contiguous());
  for (int d = 0; d < x.dim(); ++d) {
    if (d == dim || shape[d] == 1) continue;
    const unsigned size = shape[d];
    const unsigned xs = stride[d];
    const unsigned gs = dy ? dy->get_stride()[d] : 0;
    if (d > dim) layout.inner *= size;
    if (layout.rank) {
      auto& last = layout.axes[layout.rank - 1];
      if (last.x == size_t(size) * xs && last.dy == size_t(size) * gs) {
        last = {last.size * size, xs, gs};
        continue;
      }
    }
    layout.axes[layout.rank++] = {size, xs, gs};
  }
  return layout;
}

template <typename T>
__device__ __forceinline__ float load_float(T value) {
  if constexpr (std::is_same_v<T, __half>) return __half2float(value);
  else if constexpr (std::is_same_v<T, __nv_bfloat16>) return __bfloat162float(value);
  else return value;
}

template <typename T>
__device__ __forceinline__ T store_float(float value) {
  if constexpr (std::is_same_v<T, __half>) return __float2half_rn(value);
  else if constexpr (std::is_same_v<T, __nv_bfloat16>) return __float2bfloat16_rn(value);
  else return value;
}

template <typename F>
void dispatch_float(DType type, const F& f) {
  switch (type) {
    case DType::Float32: f(static_cast<float*>(nullptr)); break;
    case DType::Float16: f(static_cast<__half*>(nullptr)); break;
    case DType::BFloat16: f(static_cast<__nv_bfloat16*>(nullptr)); break;
    default: throw std::invalid_argument("CUDA reduction expects a floating-point tensor");
  }
}

struct Sum {
  using State = float;
  __device__ static State empty() { return 0.f; }
  __device__ static void add(State& s, float x, unsigned) { s += x; }
  __device__ static State merge(State a, State b) { return a + b; }
  __device__ static State shuffle(State x, unsigned mask, int shift, int group) {
    return __shfl_down_sync(mask, x, shift, group);
  }
};

struct Peak : Sum {
  __device__ static State empty() { return -CUDART_INF_F; }
  __device__ static void add(State& s, float x, unsigned) { s = fmaxf(s, x); }
  __device__ static State merge(State a, State b) { return fmaxf(a, b); }
};

struct Maximum {
  struct State { float value; unsigned index; };
  __device__ static State empty() { return {-CUDART_INF_F, 0xffffffffu}; }
  __device__ static State merge(State a, State b) {
    const bool a_nan = isnan(a.value), b_nan = isnan(b.value);
    if (a_nan != b_nan) return a_nan ? a : b;
    if (a.value != b.value && !a_nan) return a.value > b.value ? a : b;
    return a.index < b.index ? a : b;
  }
  __device__ static void add(State& s, float x, unsigned column) {
    s = merge(s, {x, column});
  }
  __device__ static State shuffle(State x, unsigned mask, int shift, int group) {
    return {__shfl_down_sync(mask, x.value, shift, group),
            __shfl_down_sync(mask, x.index, shift, group)};
  }
};

struct Moments {
  struct State { float mean, m2; unsigned count; };
  __device__ static State empty() { return {0.f, 0.f, 0}; }
  __device__ static void add(State& s, float x, unsigned) {
    if (s.count == 0) {
      s = {x, isfinite(x) ? 0.f : CUDART_NAN_F, 1};
      return;
    }
    const float delta = x - s.mean;
    const float weight = 1.f / float(++s.count);
    if (isfinite(delta)) {
      s.mean = fmaf(delta, weight, s.mean);
      s.m2 = fmaf(delta, delta * (1.f - weight), s.m2);
    } else if (isfinite(s.mean) && isfinite(x)) {
      s.mean = fmaf(s.mean, 1.f - weight, x * weight);
      s.m2 = CUDART_INF_F;
    } else {
      s.mean = CUDART_NAN_F;
      s.m2 = CUDART_NAN_F;
    }
  }
  __device__ static State merge(State a, State b) {
    if (a.count == 0) return b;
    if (b.count == 0) return a;
    const unsigned count = a.count + b.count;
    const float delta = b.mean - a.mean;
    const float weight = float(b.count) / float(count);
    if (isfinite(delta)) {
      return {fmaf(delta, weight, a.mean),
              fmaf(delta, delta * (float(a.count) * weight), a.m2 + b.m2), count};
    }
    if (isfinite(a.mean) && isfinite(b.mean)) {
      return {fmaf(a.mean, 1.f - weight, b.mean * weight), CUDART_INF_F, count};
    }
    return {CUDART_NAN_F, CUDART_NAN_F, count};
  }
  __device__ static State shuffle(State x, unsigned mask, int shift, int group) {
    return {__shfl_down_sync(mask, x.mean, shift, group),
            __shfl_down_sync(mask, x.m2, shift, group),
            __shfl_down_sync(mask, x.count, shift, group)};
  }
};

// Each partial stores a maximum and a sum of exponentials in that scale.
struct LogSumExp {
  struct State { float peak, norm; };
  __device__ static State empty() { return {-CUDART_INF_F, 0.f}; }
  __device__ static State merge(State a, State b) {
    if (a.norm == 0.f) return b;
    if (b.norm == 0.f) return a;
    if (a.peak < b.peak) {
      const State old = a;
      a = b;
      b = old;
    }
    const float weight = a.peak == b.peak ? 1.f : __expf(b.peak - a.peak);
    return {a.peak, fmaf(b.norm, weight, a.norm)};
  }
  __device__ static void add(State& s, float x, unsigned) {
    if (x != -CUDART_INF_F) s = merge(s, {x, 1.f});
  }
  __device__ static State shuffle(State x, unsigned mask, int shift, int group) {
    return {__shfl_down_sync(mask, x.peak, shift, group),
            __shfl_down_sync(mask, x.norm, shift, group)};
  }
};

template <typename R, int Group>
__device__ typename R::State warp_reduce(typename R::State value, unsigned mask = full_warp) {
  #pragma unroll
  for (int shift = Group / 2; shift > 0; shift /= 2) {
    value = R::merge(value, R::shuffle(value, mask, shift, Group));
  }
  return value;
}

template <typename R, bool Broadcast>
__device__ typename R::State block_reduce(typename R::State value, typename R::State* shared) {
  const unsigned lane = threadIdx.x % warp_size;
  const unsigned warp = threadIdx.x / warp_size;
  value = warp_reduce<R, warp_size>(value);
  if (lane == 0) shared[warp] = value;
  __syncthreads();
  if (threadIdx.x < warps) {
    value = warp_reduce<R, warps>(shared[lane], (1u << warps) - 1);
    if constexpr (Broadcast) {
      if (lane == 0) shared[0] = value;
    }
  }
  if constexpr (Broadcast) {
    __syncthreads();
    return shared[0];
  }
  return value;
}

template <typename R>
__device__ typename R::State column_reduce(typename R::State value, typename R::State* shared) {
  shared[threadIdx.x] = value;
  __syncthreads();
  const unsigned column_lane = threadIdx.x % warp_size;
  if (threadIdx.x < warp_size) {
    #pragma unroll
    for (unsigned i = 1; i < warps; ++i) {
      value = R::merge(value, shared[i * warp_size + column_lane]);
    }
  }
  return value;
}

template <typename T, bool Backward = false>
struct ReadValues {
  static constexpr bool vectorizable = !Backward;
  const T* x;
  const T* dy = nullptr;

  __device__ __forceinline__ float value(Offsets base, unsigned column, const Rows& layout) const {
    return load_float(x[base.x + size_t(column) * layout.x_step]);
  }
  __device__ __forceinline__ float grad(Offsets base, unsigned column, const Rows& layout) const {
    return load_float(dy[base.dy + size_t(column) * layout.dy_step]);
  }
  template <typename R>
  __device__ __forceinline__ void take(typename R::State& state, Offsets base, unsigned column,
                                      const Rows& layout) const {
    float v = value(base, column, layout);
    if constexpr (Backward) v *= grad(base, column, layout);
    R::add(state, v, column);
  }
};

template <typename T>
__device__ float unpack_value(unsigned word, unsigned i) {
  if constexpr (std::is_same_v<T, float>) return __uint_as_float(word);
  else if constexpr (std::is_same_v<T, __half>) return __half2float(__ushort_as_half(word >> (16 * i)));
  else return __uint_as_float((word >> (16 * i)) << 16);
}

template <typename R, typename T>
__device__ typename R::State scan_contiguous(const T* row, unsigned begin, unsigned end) {
  constexpr unsigned pack = 16 / sizeof(T);
  constexpr unsigned per_word = pack / 4;
  const unsigned head = ((-reinterpret_cast<uintptr_t>(row + begin)) & 15) / sizeof(T);
  const unsigned packs = (end - begin - head) / pack;
  const unsigned packed_start = begin + head;
  const auto* zipped = reinterpret_cast<const uint4*>(row + packed_start);
  typename R::State local[4] = {R::empty(), R::empty(), R::empty(), R::empty()};
  if (threadIdx.x < head) {
    const unsigned column = begin + threadIdx.x;
    R::add(local[0], load_float(row[column]), column);
  }
  for (unsigned p = threadIdx.x; p < packs; p += threads) {
    const uint4 data = zipped[p];
    const unsigned words[4] = {data.x, data.y, data.z, data.w};
    #pragma unroll
    for (unsigned word = 0; word < 4; ++word) {
      #pragma unroll
      for (unsigned i = 0; i < per_word; ++i) {
        const unsigned column = packed_start + p * pack + word * per_word + i;
        R::add(local[word], unpack_value<T>(words[word], i), column);
      }
    }
  }
  const unsigned tail = packed_start + packs * pack + threadIdx.x;
  if (tail < end) R::add(local[0], load_float(row[tail]), tail);
  return R::merge(R::merge(local[0], local[1]), R::merge(local[2], local[3]));
}

template <typename R, typename Read>
__device__ typename R::State scan_block(Read input, Offsets base, const Rows& layout,
                                       unsigned begin, unsigned end) {
  if constexpr (Read::vectorizable) {
    if (layout.x_step == 1 && end - begin >= threads * (16 / sizeof(*input.x))) {
      return scan_contiguous<R>(input.x + base.x, begin, end);
    }
  }
  auto result = R::empty();
  for (unsigned column = begin + threadIdx.x; column < end; column += threads) {
    input.template take<R>(result, base, column, layout);
  }
  return result;
}

template <typename R, typename Read>
__device__ __forceinline__ typename R::State block_row_state(
    Read input, Offsets base, const Rows& layout, unsigned begin, unsigned end,
    typename R::State* shared) {
  if constexpr (std::is_same_v<R, LogSumExp>) {
    __shared__ float peaks[warps];
    __shared__ float totals[warps];
    const float local_peak = scan_block<Peak>(input, base, layout, begin, end);
    const float peak = block_reduce<Peak, true>(local_peak, peaks);
    // An all-minus-infinity part contributes zero relative to a finite part.
    const float center = peak == -CUDART_INF_F ? 0.f : peak;
    float local = 0.f;
    for (unsigned column = begin + threadIdx.x; column < end; column += threads) {
      local += __expf(input.value(base, column, layout) - center);
    }
    return {peak, block_reduce<Sum, false>(local, totals)};
  } else {
    return block_reduce<R, false>(scan_block<R>(input, base, layout, begin, end), shared);
  }
}

template <typename T>
struct WriteSum {
  T* dest;
  float scale;
  __device__ void operator()(float state, unsigned row) const {
    dest[row] = store_float<T>(state * scale);
  }
};

template <typename T>
struct WriteMaximum {
  T* dest;
  int64_t* indices;
  __device__ void operator()(Maximum::State state, unsigned row) const {
    dest[row] = store_float<T>(state.value);
    indices[row] = state.index;
  }
};

template <typename T>
struct WriteVariance {
  T* dest;
  float scale;
  __device__ void operator()(Moments::State state, unsigned row) const {
    dest[row] = store_float<T>(state.m2 * scale);
  }
};

template <typename State>
struct WriteState {
  State* dest;
  __device__ void operator()(State state, unsigned row) const { dest[row] = state; }
};

template <typename R, int Group, typename Read, typename Write>
__global__ void warp_rows(const __grid_constant__ Rows layout, Read input, Write write) {
  const unsigned row = blockIdx.x * (threads / Group) + threadIdx.x / Group;
  const unsigned lane = threadIdx.x % Group;
  unsigned valid = full_warp;
  if constexpr (Group != 1) valid = __ballot_sync(full_warp, row < layout.rows);
  if (row >= layout.rows) return;
  const Offsets base = layout.offsets(row);
  auto state = R::empty();
  for (unsigned column = lane; column < layout.width; column += Group) {
    input.template take<R>(state, base, column, layout);
  }
  state = warp_reduce<R, Group>(state, valid);
  if (lane == 0) write(state, row);
}

template <typename R, bool Columns, typename Read, typename Write>
__global__ void block_rows(const __grid_constant__ Rows layout, Read input, Write write,
                           typename R::State* partial, unsigned tiles, unsigned parts,
                           unsigned chunk) {
  __shared__ typename R::State shared[Columns ? threads : warps];
  const unsigned tile = blockIdx.x % tiles;
  const unsigned part = blockIdx.x / tiles;
  const unsigned begin = part * chunk;
  const unsigned end = min(begin + chunk, layout.width);
  if constexpr (Columns) {
    const unsigned row = tile * warp_size + threadIdx.x % warp_size;
    auto state = R::empty();
    if (row < layout.rows) {
      const Offsets base = layout.offsets(row);
      for (unsigned column = begin + threadIdx.x / warp_size; column < end; column += warps) {
        input.template take<R>(state, base, column, layout);
      }
    }
    state = column_reduce<R>(state, shared);
    if (threadIdx.x < warp_size && row < layout.rows) {
      if (parts == 1) write(state, row);
      else partial[size_t(part) * layout.rows + row] = state;
    }
  } else {
    const Offsets base = layout.offsets(tile);
    const auto state = block_row_state<R>(input, base, layout, begin, end, shared);
    if (threadIdx.x == 0) {
      if (parts == 1) write(state, tile);
      else partial[size_t(tile) * parts + part] = state;
    }
  }
}

template <typename R, bool Columns, typename Write>
__global__ void finish_rows(const typename R::State* partial, unsigned rows, unsigned parts,
                            Write write) {
  auto state = R::empty();
  if constexpr (Columns) {
    const unsigned row = blockIdx.x * threads + threadIdx.x;
    if (row >= rows) return;
    for (unsigned part = 0; part < parts; ++part) {
      state = R::merge(state, partial[size_t(part) * rows + row]);
    }
    write(state, row);
  } else {
    const unsigned row = blockIdx.x * warps + threadIdx.x / warp_size;
    const unsigned lane = threadIdx.x % warp_size;
    if (row >= rows) return;
    for (unsigned part = lane; part < parts; part += warp_size) {
      state = R::merge(state, partial[size_t(row) * parts + part]);
    }
    state = warp_reduce<R, warp_size>(state);
    if (lane == 0) write(state, row);
  }
}

template <typename State>
Tensor scratch_tensor(size_t count, Device device) {
  const size_t words = (sizeof(State) * count + sizeof(int64_t) - 1) / sizeof(int64_t);
  if (words > size_t(INT_MAX)) throw std::overflow_error("CUDA reduction workspace too large");
  return Tensor({static_cast<int>(words)}, DType::Int64, device);
}

template <typename R, typename Read, typename Write>
void launch_rows(const Rows& layout, Read input, Write write, Device device,
                 cudaStream_t compute, const char* operation) {
  const bool columns = layout.adjacent_rows();
  if ((!columns && layout.width <= 128) || layout.width <= 4) {
    const auto launch = [&](auto group_size) {
      constexpr int group = decltype(group_size)::value;
      warp_rows<R, group><<<blocks_for(layout.rows, threads / group), threads, 0, compute>>>(
          layout, input, write);
    };
    if (layout.width == 1 || columns) launch(std::integral_constant<int, 1>{});
    else if (layout.width <= 4) launch(std::integral_constant<int, 4>{});
    else if (layout.width <= 8) launch(std::integral_constant<int, 8>{});
    else if (layout.width <= 16) launch(std::integral_constant<int, 16>{});
    else launch(std::integral_constant<int, 32>{});
    check_launch(operation);
    return;
  }

  const unsigned tiles = columns ? blocks_for(layout.rows, warp_size) : layout.rows;
  const unsigned min_chunk = columns ? 128 : 2048;
  const unsigned wanted = std::min(blocks_for(384, tiles), blocks_for(layout.width, min_chunk));
  const unsigned chunk = blocks_for(layout.width, wanted);
  const unsigned parts = blocks_for(layout.width, chunk);
  Tensor workspace;
  typename R::State* partial = nullptr;
  if (parts > 1) {
    workspace = scratch_tensor<typename R::State>(size_t(layout.rows) * parts, device);
    partial = ptr<typename R::State>(workspace);
  }
  if (columns) {
    block_rows<R, true><<<tiles * parts, threads, 0, compute>>>(
        layout, input, write, partial, tiles, parts, chunk);
  } else {
    block_rows<R, false><<<tiles * parts, threads, 0, compute>>>(
        layout, input, write, partial, tiles, parts, chunk);
  }
  check_launch(operation);
  if (parts > 1) {
    if (columns) {
      finish_rows<R, true><<<blocks_for(layout.rows, threads), threads, 0, compute>>>(
          partial, layout.rows, parts, write);
    } else {
      finish_rows<R, false><<<blocks_for(layout.rows, warps), threads, 0, compute>>>(
          partial, layout.rows, parts, write);
    }
    check_launch(operation);
  }
}

template <typename T>
__global__ void fill_reduction(T* output, unsigned size, float value) {
  const unsigned index = blockIdx.x * threads + threadIdx.x;
  if (index < size) output[index] = store_float<T>(value);
}

template <typename R, typename T, typename Write>
__global__ void repeated_rows(const __grid_constant__ Rows layout, ReadValues<T> input, Write write, bool average) {
  const unsigned row = blockIdx.x * threads + threadIdx.x;
  if (row >= layout.rows) return;
  const float x = input.value(layout.offsets(row), 0, layout);
  if constexpr (std::is_same_v<R, Sum>) {
    write(average ? x : x * float(layout.width), row);
  } else if constexpr (std::is_same_v<R, Maximum>) {
    write({x, 0}, row);
  } else {
    write({x, isfinite(x) ? 0.f : CUDART_NAN_F, layout.width}, row);
  }
}

void sum_or_mean(const Tensor& x, int dim, Tensor& out, bool average) {
  const char* operation = average ? "CUDA mean" : "CUDA sum";
  const unsigned width = x.size(dim);
  if (average && width == 0) throw std::runtime_error("mean expects non-empty reduction dim");
  if (out.numel() == 0) return;
  const auto compute = stream(x.device());
  dispatch_float(x.type(), [&](auto* type) {
    using T = std::remove_pointer_t<decltype(type)>;
    T* dest = ptr<T>(out);
    if (width == 0) {
      fill_reduction<<<blocks_for(out.numel(), threads), threads, 0, compute>>>(dest, out.numel(), 0.f);
      check_launch(operation);
      return;
    }
    const Rows layout = make_rows(x, dim);
    const ReadValues<T> input{ptr<T>(x)};
    if (layout.x_step == 0) {
      repeated_rows<Sum><<<blocks_for(layout.rows, threads), threads, 0, compute>>>(
          layout, input, WriteSum<T>{dest, 1.f}, average);
      check_launch(operation);
      return;
    }
    const float scale = average ? 1.f / float(width) : 1.f;
    launch_rows<Sum>(layout, input, WriteSum<T>{dest, scale}, x.device(), compute, operation);
  });
}

template <bool Backward, int Items>
struct CachedSoftmax {
  float x[Items];
  float dy[Backward ? Items : 1];

  template <typename T>
  __device__ float load(ReadValues<T, Backward> input, Offsets base, const Rows& layout,
                        unsigned lane, unsigned group) {
    float aggregate = Backward ? Sum::empty() : Peak::empty();
    #pragma unroll
    for (unsigned item = 0; item < Items; ++item) {
      const unsigned column = lane + item * group;
      if (column >= layout.width) break;
      x[item] = input.value(base, column, layout);
      if constexpr (Backward) {
        dy[item] = input.grad(base, column, layout);
        aggregate = fmaf(x[item], dy[item], aggregate);
      } else {
        Peak::add(aggregate, x[item], column);
      }
    }
    return aggregate;
  }

  __device__ float exponentials(float peak, unsigned width, unsigned lane, unsigned group) {
    float sum = 0.f;
    #pragma unroll
    for (unsigned item = 0; item < Items; ++item) {
      if (lane + item * group >= width) break;
      x[item] = __expf(x[item] - peak);
      sum += x[item];
    }
    return sum;
  }

  template <typename T>
  __device__ void store(T* dest, const Rows& layout, unsigned lane, unsigned group,
                        float aggregate) {
    if constexpr (!Backward) aggregate = 1.f / aggregate;
    #pragma unroll
    for (unsigned item = 0; item < Items; ++item) {
      const unsigned column = lane + item * group;
      if (column >= layout.width) break;
      if constexpr (Backward) dest[size_t(column) * layout.inner] = store_float<T>(x[item] * (dy[item] - aggregate));
      else dest[size_t(column) * layout.inner] = store_float<T>(x[item] * aggregate);
    }
  }
};

template <typename T, bool Backward, int Group, int Items>
__global__ void warp_softmax(const __grid_constant__ Rows layout, ReadValues<T, Backward> input, T* output) {
  const unsigned row = blockIdx.x * (threads / Group) + threadIdx.x / Group;
  const unsigned lane = threadIdx.x % Group;
  unsigned valid = full_warp;
  if constexpr (Group != 1) valid = __ballot_sync(full_warp, row < layout.rows);
  if (row >= layout.rows) return;
  const Offsets base = layout.offsets(row);
  CachedSoftmax<Backward, Items> cached;
  float state = cached.load(input, base, layout, lane, Group);
  if constexpr (Backward) {
    state = warp_reduce<Sum, Group>(state, valid);
  } else {
    state = warp_reduce<Peak, Group>(state, valid);
    if constexpr (Group != 1) state = __shfl_sync(valid, state, 0, Group);
    state = cached.exponentials(state, layout.width, lane, Group);
    state = warp_reduce<Sum, Group>(state, valid);
  }
  if constexpr (Group != 1) state = __shfl_sync(valid, state, 0, Group);
  cached.store(output + layout.output_offset(row), layout, lane, Group, state);
}

template <typename T, bool Backward, int Items>
__global__ void block_softmax(const __grid_constant__ Rows layout, ReadValues<T, Backward> input, T* output) {
  __shared__ float totals[warps];
  __shared__ float peaks[warps];
  const unsigned row = blockIdx.x;
  const unsigned lane = threadIdx.x;
  const Offsets base = layout.offsets(row);
  T* dest = output + layout.output_offset(row);
  float aggregate;
  if constexpr (Items != 0) {
    CachedSoftmax<Backward, Items> cached;
    aggregate = cached.load(input, base, layout, lane, threads);
    if constexpr (!Backward) {
      const float peak = block_reduce<Peak, true>(aggregate, peaks);
      aggregate = cached.exponentials(peak, layout.width, lane, threads);
    }
    aggregate = block_reduce<Sum, true>(aggregate, totals);
    cached.store(dest, layout, lane, threads, aggregate);
  } else if constexpr (Backward) {
    aggregate = scan_block<Sum>(input, base, layout, 0, layout.width);
    aggregate = block_reduce<Sum, true>(aggregate, totals);
    for (unsigned column = lane; column < layout.width; column += threads) {
      const float y = input.value(base, column, layout);
      const float dy = input.grad(base, column, layout);
      dest[size_t(column) * layout.inner] = store_float<T>(y * (dy - aggregate));
    }
  } else {
    const float local_peak = scan_block<Peak>(input, base, layout, 0, layout.width);
    const float peak = block_reduce<Peak, true>(local_peak, peaks);
    aggregate = 0.f;
    for (unsigned column = lane; column < layout.width; column += threads) {
      aggregate += __expf(input.value(base, column, layout) - peak);
    }
    const float inv = 1.f / block_reduce<Sum, true>(aggregate, totals);
    for (unsigned column = lane; column < layout.width; column += threads) {
      dest[size_t(column) * layout.inner] = store_float<T>(
          __expf(input.value(base, column, layout) - peak) * inv);
    }
  }
}

template <bool Backward>
using Normalizer = std::conditional_t<Backward, Sum, LogSumExp>;

template <typename T, bool Backward>
__global__ void apply_softmax(const __grid_constant__ Rows layout, ReadValues<T, Backward> input,
                              const typename Normalizer<Backward>::State* stats, T* output) {
  const unsigned element = blockIdx.x * threads + threadIdx.x;
  if (element >= layout.rows * layout.width) return;
  const unsigned column = (element / layout.inner) % layout.width;
  const unsigned row = (element / layout.inner / layout.width) * layout.inner + element % layout.inner;
  const Offsets base = layout.offsets(row);
  const float x = input.value(base, column, layout);
  float value;
  if constexpr (Backward) {
    value = x * (input.grad(base, column, layout) - stats[row]);
  } else {
    const auto stat = stats[row];
    value = isfinite(stat.peak) ? __expf(x - stat.peak) / stat.norm : CUDART_NAN_F;
  }
  output[element] = store_float<T>(value);
}

template <typename T, bool Backward>
void launch_softmax(const Rows& layout, ReadValues<T, Backward> input, T* output,
                    Device device, cudaStream_t compute) {
  const char* operation = Backward ? "CUDA softmax backward" : "CUDA softmax";
  const bool columns = layout.adjacent_rows() && layout.inner >= 16;
  const auto launch_warp = [&](auto g, auto n) {
    constexpr int group = decltype(g)::value;
    constexpr int items = decltype(n)::value;
    warp_softmax<T, Backward, group, items>
        <<<blocks_for(layout.rows, threads / group), threads, 0, compute>>>(layout, input, output);
  };
  const auto launch_block = [&](auto n) {
    constexpr int items = decltype(n)::value;
    block_softmax<T, Backward, items><<<layout.rows, threads, 0, compute>>>(layout, input, output);
  };

  using I0 = std::integral_constant<int, 0>;
  using I1 = std::integral_constant<int, 1>;
  using I2 = std::integral_constant<int, 2>;
  using I4 = std::integral_constant<int, 4>;
  using I8 = std::integral_constant<int, 8>;
  using I16 = std::integral_constant<int, 16>;
  using I32 = std::integral_constant<int, 32>;

  if (columns && layout.width <= 16) {
    if (layout.width <= 4) launch_warp(I1{}, I4{});
    else if (layout.width <= 8) launch_warp(I1{}, I8{});
    else launch_warp(I1{}, I16{});
  } else if (!columns && layout.width <= 128 && layout.rows >= 16) {
    if (layout.width <= 4) launch_warp(I4{}, I1{});
    else if (layout.width <= 8) launch_warp(I8{}, I1{});
    else if (layout.width <= 16) launch_warp(I16{}, I1{});
    else if (layout.width <= 32) launch_warp(I32{}, I1{});
    else if (layout.width <= 64) launch_warp(I32{}, I2{});
    else launch_warp(I32{}, I4{});
  } else if (columns || (layout.width > 4096 && layout.rows < 64)) {
    using R = Normalizer<Backward>;
    using State = typename R::State;
    const Tensor workspace = scratch_tensor<State>(layout.rows, device);
    State* stats = ptr<State>(workspace);
    launch_rows<R>(layout, input, WriteState<State>{stats}, device, compute, operation);
    apply_softmax<<<blocks_for(layout.rows * layout.width, threads), threads, 0, compute>>>(
        layout, input, stats, output);
    check_launch(operation);
    return;
  } else if (layout.width <= threads * 4) launch_block(I4{});
  else if (layout.width <= threads * 8) launch_block(I8{});
  else if (layout.width <= threads * 16) launch_block(I16{});
  else launch_block(I0{});
  check_launch(operation);
}

#include "reduce_layer_norm.cuh"

}  // namespace

void sum(const Tensor& x, int dim, Tensor& out) { sum_or_mean(x, dim, out, false); }

void mean(const Tensor& x, int dim, Tensor& out) { sum_or_mean(x, dim, out, true); }

void maximum(const Tensor& x, int dim, Tensor& values, Tensor& indices) {
  if (x.size(dim) == 0) throw std::runtime_error("max expects non-empty reduction dim");
  if (values.numel() == 0) return;
  const auto compute = stream(x.device());
  const Rows layout = make_rows(x, dim);
  dispatch_float(x.type(), [&](auto* type) {
    using T = std::remove_pointer_t<decltype(type)>;
    const ReadValues<T> input{ptr<T>(x)};
    const WriteMaximum<T> write{ptr<T>(values), ptr<int64_t>(indices)};
    if (layout.x_step == 0) {
      repeated_rows<Maximum><<<blocks_for(layout.rows, threads), threads, 0, compute>>>(
          layout, input, write, false);
      check_launch("CUDA max");
    } else {
      launch_rows<Maximum>(layout, input, write, x.device(), compute, "CUDA max");
    }
  });
}

void variance(const Tensor& x, int dim, bool unbiased, Tensor& out) {
  const unsigned width = x.size(dim);
  if (width == 0) throw std::runtime_error("var expects non-empty reduction dim");
  if (out.numel() == 0) return;
  const auto compute = stream(x.device());
  dispatch_float(x.type(), [&](auto* type) {
    using T = std::remove_pointer_t<decltype(type)>;
    T* dest = ptr<T>(out);
    if (unbiased && width == 1) {
      fill_reduction<<<blocks_for(out.numel(), threads), threads, 0, compute>>>(
          dest, out.numel(), std::numeric_limits<float>::quiet_NaN());
      check_launch("CUDA variance");
      return;
    }
    const Rows layout = make_rows(x, dim);
    const ReadValues<T> input{ptr<T>(x)};
    const WriteVariance<T> write{dest, 1.f / float(width - unsigned(unbiased))};
    if (layout.x_step == 0) {
      repeated_rows<Moments><<<blocks_for(layout.rows, threads), threads, 0, compute>>>(
          layout, input, write, false);
      check_launch("CUDA variance");
    } else {
      launch_rows<Moments>(layout, input, write, x.device(), compute, "CUDA variance");
    }
  });
}

void softmax(const Tensor& x, int dim, Tensor& out) {
  if (x.numel() == 0) return;
  const auto compute = stream(x.device());
  const Rows layout = make_rows(x, dim);
  dispatch_float(x.type(), [&](auto* type) {
    using T = std::remove_pointer_t<decltype(type)>;
    launch_softmax(layout, ReadValues<T>{ptr<T>(x)}, ptr<T>(out), x.device(), compute);
  });
}

void softmax_backward(const Tensor& y, const Tensor& dy, int dim, Tensor& dx) {
  if (y.numel() == 0) return;
  if (y.type() != dy.type()) throw std::invalid_argument("softmax backward dtype mismatch");
  const auto compute = stream(y.device());
  const Rows layout = make_rows(y, dim, &dy);
  dispatch_float(y.type(), [&](auto* type) {
    using T = std::remove_pointer_t<decltype(type)>;
    launch_softmax(layout, ReadValues<T, true>{ptr<T>(y), ptr<T>(dy)}, ptr<T>(dx), y.device(), compute);
  });
}

void layer_norm(const Tensor& x, const Tensor* weight, const Tensor* bias, float eps,
                Tensor& y, Tensor& mean, Tensor& rstd) {
  if (x.numel() == 0) return;
  const auto compute = stream(x.device());
  const Rows layout = make_rows(x, x.dim() - 1);
  dispatch_float(x.type(), [&](auto* type) {
    using T = std::remove_pointer_t<decltype(type)>;
    const LayerInput<T> input{ptr<T>(x), weight ? ptr<T>(*weight) : nullptr,
                             bias ? ptr<T>(*bias) : nullptr, eps};
    T* output = ptr<T>(y);
    float* means = ptr<float>(mean);
    float* rstds = ptr<float>(rstd);
    if (layout.width <= 128 && layout.rows >= 16) {
      layer_forward<T, warp_size, 4><<<blocks_for(layout.rows, warps), threads, 0, compute>>>(
          layout, input, output, means, rstds);
    } else if (layout.width <= threads * 4) {
      layer_forward<T, threads, 4><<<layout.rows, threads, 0, compute>>>(
          layout, input, output, means, rstds);
    } else if (layout.width <= threads * 8) {
      layer_forward<T, threads, 8><<<layout.rows, threads, 0, compute>>>(
          layout, input, output, means, rstds);
    } else {
      layer_forward<T, threads, 0><<<layout.rows, threads, 0, compute>>>(
          layout, input, output, means, rstds);
    }
    check_launch("CUDA LayerNorm");
  });
}

void layer_norm_backward(const Tensor& x, const Tensor& dy, const Tensor* weight,
                         const Tensor& mean, const Tensor& rstd, Tensor* dx, Tensor* dw, Tensor* db) {
  if ((!dx && !dw && !db) || x.size(-1) == 0) return;
  const unsigned width = x.size(-1);
  const unsigned rows = x.numel() / width;
  const auto compute = stream(x.device());
  dispatch_float(x.type(), [&](auto* type) {
    using T = std::remove_pointer_t<decltype(type)>;
    T* weight_grad = dw ? ptr<T>(*dw) : nullptr;
    T* bias_grad = db ? ptr<T>(*db) : nullptr;
    if (rows == 0) {
      if (weight_grad) {
        fill_reduction<<<blocks_for(width, threads), threads, 0, compute>>>(weight_grad, width, 0.f);
        check_launch("CUDA empty LayerNorm weight gradient");
      }
      if (bias_grad) {
        fill_reduction<<<blocks_for(width, threads), threads, 0, compute>>>(bias_grad, width, 0.f);
        check_launch("CUDA empty LayerNorm bias gradient");
      }
      return;
    }
    const LayerGradient<T> input{ptr<T>(x), ptr<T>(dy), weight ? ptr<T>(*weight) : nullptr,
                                ptr<float>(mean), ptr<float>(rstd)};
    if (dx) {
      T* input_grad = ptr<T>(*dx);
      if (width <= 128 && rows >= 16) {
        layer_backward_x<T, warp_size, 4><<<blocks_for(rows, warps), threads, 0, compute>>>(
            rows, width, input, input_grad);
      } else if (width <= threads * 4) {
        layer_backward_x<T, threads, 4><<<rows, threads, 0, compute>>>(rows, width, input, input_grad);
      } else if (width <= threads * 8) {
        layer_backward_x<T, threads, 8><<<rows, threads, 0, compute>>>(rows, width, input, input_grad);
      } else {
        layer_backward_x<T, threads, 0><<<rows, threads, 0, compute>>>(rows, width, input, input_grad);
      }
      check_launch("CUDA LayerNorm input gradient");
    }
    if (weight_grad || bias_grad) {
      // Each output feature reduces all samples. Consecutive lanes load
      // consecutive features from dy and, when computing dw, from x.
      Rows parameter_rows{};
      parameter_rows.rows = width;
      parameter_rows.width = rows;
      parameter_rows.inner = width;
      parameter_rows.x_step = width;
      parameter_rows.dy_step = width;
      parameter_rows.rank = 1;
      parameter_rows.axes[0] = {width, 1, 1};
      launch_rows<PairSum>(parameter_rows, ReadLayerGradients<T>{input, weight_grad != nullptr},
                           WriteLayerGradients<T>{weight_grad, bias_grad}, x.device(), compute,
                           "CUDA LayerNorm parameter gradients");
    }
  });
}

}  // namespace at::cuda
