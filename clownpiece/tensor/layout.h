#pragma once

#include "meta.h"
#include <climits>
#include <optional>

namespace at {

// Ignore unit axes and partition a layout into physically linear runs.
// A view can split any run, but cannot combine across a gap or permutation.
// Callers already checked equal element counts and handle empty tensors.
inline std::optional<stride_t> view_strides(const shape_t& shape, const stride_t& stride,
                                            const shape_t& target) {
  stride_t result(target.size(), 1);
  int dst = static_cast<int>(target.size()) - 1;
  for (int d = static_cast<int>(shape.size()) - 1; d >= 0;) {
    if (shape[d] == 1) { --d; continue; }
    const int base = stride[d];
    int64_t run = shape[d--];
    while (d >= 0 && (shape[d] == 1 || stride[d] == base * run)) {
      run *= shape[d--];
    }
    int64_t taken = 1;
    while (dst >= 0 && (taken < run || target[dst] == 1)) {
      if (base * taken > INT_MAX) return std::nullopt;
      result[dst] = static_cast<int>(base * taken);
      taken *= target[dst--];
    }
    if (taken != run) return std::nullopt;
  }
  return result;
}

// A permutation of contiguous axes can be traversed in storage order.
inline bool dense_permutation(const shape_t& shape, const stride_t& stride) {
  std::vector<size_t> axes;
  for (size_t i = 0; i < shape.size(); ++i)
    if (shape[i] > 1) axes.push_back(i);
  std::sort(axes.begin(), axes.end(), [&](size_t a, size_t b) { return stride[a] < stride[b]; });
  int expected = 1;
  for (size_t d : axes) {
    if (stride[d] != expected) return false;
    expected *= shape[d];
  }
  return true;
}

// Logical loop dimensions, in output order. Zero strides encode broadcasting.
// The plan owns only strides and extents, never storage or data pointers.
class IterationPlan {
 public:
  struct Axis {
    int extent;
    int left;
    int right;
  };

  IterationPlan(const shape_t& shape, const stride_t& lhs, const stride_t& rhs) {
    for (size_t d = 0; d < shape.size(); ++d) {
      if (shape[d] == 1) continue;
      if (!axes.empty()) {
        auto& last = axes.back();
        if (last.left == int64_t(lhs[d]) * shape[d] &&
            last.right == int64_t(rhs[d]) * shape[d]) {
          last.extent *= shape[d];
          last.left = lhs[d];
          last.right = rhs[d];
          continue;
        }
      }
      axes.push_back({shape[d], lhs[d], rhs[d]});
    }
    if (axes.empty()) axes.push_back({1, 1, 1});
  }

  const Axis& inner() const { return axes.back(); }

  std::pair<size_t, size_t> offsets(size_t row) const {
    size_t a = 0, b = 0;
    for (size_t d = axes.size() - 1; d > 0; --d) {
      const auto& axis = axes[d - 1];
      const size_t index = row % axis.extent;
      row /= axis.extent;
      a += index * axis.left;
      b += index * axis.right;
    }
    return {a, b};
  }

 private:
  std::vector<Axis> axes;
};

}  // namespace at
