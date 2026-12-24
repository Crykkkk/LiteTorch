// Included in reduce.cu within at::cuda's private namespace.

struct PairSum {
  struct State { float first, second; };
  __device__ static State empty() { return {0.f, 0.f}; }
  __device__ static State merge(State a, State b) {
    return {a.first + b.first, a.second + b.second};
  }
  __device__ static State shuffle(State x, unsigned mask, int shift, int group) {
    return {__shfl_down_sync(mask, x.first, shift, group),
            __shfl_down_sync(mask, x.second, shift, group)};
  }
};

template <typename T>
struct LayerInput {
  const T* x;
  const T* weight;
  const T* bias;
  float eps;
};

template <typename T>
__device__ T layer_value(float value, unsigned i, LayerInput<T> input, float mean, float rstd) {
  const float scale = input.weight ? load_float(input.weight[i]) : 1.f;
  const float shift = input.bias ? load_float(input.bias[i]) : 0.f;
  return store_float<T>(fmaf((value - mean) * rstd, scale, shift));
}

template <typename T, int Group, int Items>
__global__ void layer_forward(const __grid_constant__ Rows layout, LayerInput<T> input, T* y, float* mean, float* rstd) {
  __shared__ Moments::State shared[warps];
  const unsigned row = blockIdx.x * (threads / Group) + threadIdx.x / Group;
  if (row >= layout.rows) return;
  const unsigned lane = threadIdx.x % Group;
  const size_t base = size_t(row) * layout.width;
  const T* x = input.x + base;
  auto stats = Moments::empty();
  float cached[Items == 0 ? 1 : Items];
  if constexpr (Items == 0) {
    stats = scan_block<Moments>(ReadValues<T>{x}, Offsets{}, layout, 0, layout.width);
  } else {
    #pragma unroll
    for (unsigned item = 0; item < Items; ++item) {
      const unsigned i = lane + item * Group;
      if (i >= layout.width) break;
      cached[item] = load_float(x[i]);
      Moments::add(stats, cached[item], i);
    }
  }
  if constexpr (Group == threads) {
    stats = block_reduce<Moments, true>(stats, shared);
  } else {
    stats = warp_reduce<Moments, warp_size>(stats);
    stats.mean = __shfl_sync(full_warp, stats.mean, 0);
    stats.m2 = __shfl_sync(full_warp, stats.m2, 0);
  }
  const float inv = rsqrtf(stats.m2 / float(layout.width) + input.eps);
  if (lane == 0) {
    mean[row] = stats.mean;
    rstd[row] = inv;
  }
  if constexpr (Items == 0) {
    for (unsigned i = lane; i < layout.width; i += Group) {
      y[base + i] = layer_value(load_float(x[i]), i, input, stats.mean, inv);
    }
  } else {
    #pragma unroll
    for (unsigned item = 0; item < Items; ++item) {
      const unsigned i = lane + item * Group;
      if (i >= layout.width) break;
      y[base + i] = layer_value(cached[item], i, input, stats.mean, inv);
    }
  }
}

template <typename T>
struct LayerGradient {
  const T* x;
  const T* dy;
  const T* weight;
  const float* mean;
  const float* rstd;
};

template <typename T>
__device__ PairSum::State layer_terms(LayerGradient<T> input, size_t base, unsigned i,
                                      float mean, float rstd) {
  const float norm = (load_float(input.x[base + i]) - mean) * rstd;
  const float weight = input.weight ? load_float(input.weight[i]) : 1.f;
  return {load_float(input.dy[base + i]) * weight, norm};
}

template <typename T, int Group, int Items>
__global__ void layer_backward_x(unsigned rows, unsigned width, LayerGradient<T> input, T* dx) {
  __shared__ PairSum::State shared[warps];
  const unsigned row = blockIdx.x * (threads / Group) + threadIdx.x / Group;
  if (row >= rows) return;
  const unsigned lane = threadIdx.x % Group;
  const size_t base = size_t(row) * width;
  const float mean = input.mean[row];
  const float rstd = input.rstd[row];
  auto grad = PairSum::empty();
  PairSum::State cached[Items == 0 ? 1 : Items];
  if constexpr (Items == 0) {
    for (unsigned i = lane; i < width; i += Group) {
      const auto term = layer_terms(input, base, i, mean, rstd);
      grad.first += term.first;
      grad.second = fmaf(term.first, term.second, grad.second);
    }
  } else {
    #pragma unroll
    for (unsigned item = 0; item < Items; ++item) {
      const unsigned i = lane + item * Group;
      if (i >= width) break;
      const auto term = layer_terms(input, base, i, mean, rstd);
      cached[item] = term;
      grad.first += term.first;
      grad.second = fmaf(term.first, term.second, grad.second);
    }
  }
  if constexpr (Group == threads) {
    grad = block_reduce<PairSum, true>(grad, shared);
  } else {
    grad = warp_reduce<PairSum, warp_size>(grad);
    grad.first = __shfl_sync(full_warp, grad.first, 0);
    grad.second = __shfl_sync(full_warp, grad.second, 0);
  }
  grad.first /= float(width);
  grad.second /= float(width);
  if constexpr (Items == 0) {
    for (unsigned i = lane; i < width; i += Group) {
      const auto term = layer_terms(input, base, i, mean, rstd);
      dx[base + i] = store_float<T>(fmaf(-term.second, grad.second, term.first - grad.first) * rstd);
    }
  } else {
    #pragma unroll
    for (unsigned item = 0; item < Items; ++item) {
      const unsigned i = lane + item * Group;
      if (i >= width) break;
      const auto term = cached[item];
      dx[base + i] = store_float<T>(fmaf(-term.second, grad.second, term.first - grad.first) * rstd);
    }
  }
}

template <typename T>
struct ReadLayerGradients {
  static constexpr bool vectorizable = false;
  LayerGradient<T> input;
  bool weight_grad;

  template <typename R>
  __device__ void take(typename R::State& sum, Offsets base, unsigned row, const Rows& layout) const {
    const size_t offset = size_t(row) * layout.dy_step + base.dy;
    const float dy = load_float(input.dy[offset]);
    if (weight_grad) {
      const float norm = (load_float(input.x[offset]) - input.mean[row]) * input.rstd[row];
      sum.first = fmaf(dy, norm, sum.first);
    }
    sum.second += dy;
  }
};

template <typename T>
struct WriteLayerGradients {
  T* dw;
  T* db;
  __device__ void operator()(PairSum::State sum, unsigned column) const {
    if (dw) dw[column] = store_float<T>(sum.first);
    if (db) db[column] = store_float<T>(sum.second);
  }
};
