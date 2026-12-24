#pragma once

#include "common.cuh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace at::cuda::pointwise {

constexpr unsigned kThreads = 256;

inline unsigned blocks_for(unsigned work) {
  return std::min((work + kThreads - 1) / kThreads, 4096u);
}

__device__ inline unsigned thread_index() {
  return blockIdx.x * blockDim.x + threadIdx.x;
}

__device__ inline unsigned grid_stride() {
  return gridDim.x * blockDim.x;
}

struct Divider {
  unsigned extent;
  unsigned reciprocal;

  static Divider make(unsigned extent) {
    return {extent, static_cast<unsigned>((uint64_t{1} << 32) / extent)};
  }

  __device__ __forceinline__ unsigned divmod(unsigned value, unsigned& remainder) const {
    if (extent == 1) {
      remainder = 0;
      return value;
    }
    // A truncated reciprocal can underestimate the quotient by at most one.
    unsigned quotient = __umulhi(value, reciprocal);
    remainder = value - quotient * extent;
    if (remainder >= extent) {
      ++quotient;
      remainder -= extent;
    }
    return quotient;
  }
};

template <size_t N>
struct Offsets {
  size_t address[N]{};
};

template <size_t N>
struct Flat {
  __device__ __forceinline__ Offsets<N> operator()(unsigned i) const {
    Offsets<N> offsets;
    #pragma unroll
    for (unsigned j = 0; j < N; ++j) offsets.address[j] = i;
    return offsets;
  }
};

// Mapping for dense elementwise ops with a scalar or a trailing
// contiguous feature vector repeated across all leading dimensions.
struct BroadcastRow {
  Divider width;
  bool left;

  __device__ __forceinline__ Offsets<3> operator()(unsigned i) const {
    unsigned feature;
    width.divmod(i, feature);
    return {{i, left ? feature : i, left ? i : feature}};
  }
};

// Nonempty tensors have at most 30 non-singleton dimensions because numel is
// at most INT_MAX. Dimensions are stored innermost first.
constexpr unsigned kMaxDimensions = 30;

template <size_t N>
struct Layout {
  struct Axis {
    Divider divider;
    unsigned stride[N];
  } axes[kMaxDimensions]{};

  unsigned rank = 0;
  unsigned count = 1;

  __device__ __forceinline__ Offsets<N> operator()(unsigned i) const {
    Offsets<N> offsets;
    for (unsigned d = 0; d < rank; ++d) {
      const Axis& axis = axes[d];
      unsigned coord = i;
      if (d + 1 < rank) i = axis.divider.divmod(i, coord);
      #pragma unroll
      for (unsigned j = 0; j < N; ++j) {
        offsets.address[j] += static_cast<size_t>(coord) * axis.stride[j];
      }
    }
    return offsets;
  }

  int pack_broadcast_mask(unsigned width) const {
    if (rank == 0 || axes[0].stride[0] != 1 || (rank > 1 && axes[0].divider.extent % width)) return -1;

    int broadcast = 0;
    for (unsigned j = 1; j < N; ++j) {
      if (axes[0].stride[j] > 1) return -1;
      if (axes[0].stride[j] == 0) broadcast |= 1 << j;
    }
    for (unsigned d = 1; d < rank; ++d) {
      for (unsigned j = 0; j < N; ++j) {
        if (!(broadcast & (1 << j)) && axes[d].stride[j] % width) return -1;
      }
    }
    return broadcast;
  }
};

template <size_t N>
Layout<N> make_layout(const std::array<const Tensor*, N>& tensors, int excluded = -1,
                      bool write_order = false, bool skip_broadcast = false) {
  const auto& shape = tensors[0]->get_shape();
  const auto& stride = tensors[0]->get_stride();
  std::array<int, kMaxDimensions> axes;
  unsigned rank = 0;
  for (int d = tensors[0]->dim() - 1; d >= 0; --d) {
    if (d == excluded || shape[d] <= 1 || (skip_broadcast && stride[d] == 0)) continue;
    axes[rank++] = d;
  }
  if (write_order) {
    std::sort(axes.begin(), axes.begin() + rank,
              [&](int a, int b) { return stride[a] < stride[b]; });
  }

  Layout<N> result;
  for (unsigned a = 0; a < rank; ++a) {
    int d = axes[a];
    unsigned extent = shape[d];
    result.count *= extent;

    if (result.rank > 0) {
      auto& inner = result.axes[result.rank - 1];
      bool merge = true;
      for (unsigned j = 0; j < N; ++j) {
        if (static_cast<size_t>(inner.stride[j]) * inner.divider.extent !=
            static_cast<unsigned>(tensors[j]->get_stride()[d])) {
          merge = false;
          break;
        }
      }
      if (merge) {
        inner.divider = Divider::make(inner.divider.extent * extent);
        continue;
      }
    }

    auto& axis = result.axes[result.rank++];
    axis.divider = Divider::make(extent);
    for (unsigned j = 0; j < N; ++j) axis.stride[j] = tensors[j]->get_stride()[d];
  }
  return result;
}

struct Remapped {
  Layout<1> destination;
  Layout<1> source;

  __device__ __forceinline__ Offsets<2> operator()(unsigned i) const {
    return {{destination(i).address[0], source(i).address[0]}};
  }
};

}  // namespace at::cuda::pointwise
