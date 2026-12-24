#pragma once

#include "tensor.h"
#include "layout.h"

namespace at::cpu {

// Split long spans too, otherwise a single contiguous tensor would be serial.
template<class Fn>
void for_spans(size_t count, const IterationPlan& plan, Fn fn) {
  if (count == 0) return;
  const size_t width = plan.inner().extent;
  constexpr size_t grain = 16384;
  const size_t chunks = (count + grain - 1) / grain;
  parallel_detail::parallel_for(0, chunks, [&](size_t chunk) {
    const size_t end = std::min(count, (chunk + 1) * grain);
    for (size_t i = chunk * grain; i < end;) {
      const auto [a, b] = plan.offsets(i / width);
      const size_t col = i % width;
      const size_t n = std::min(width - col, end - i);
      fn(i, a + col * plan.inner().left, b + col * plan.inner().right, n);
      i += n;
    }
  }, 2);
}

template<class F>
void flat_binary(const Tensor& a, const Tensor& b, Tensor& out, F op) {
  const float* x = a.data();
  const float* y = b.data();
  float* z = out.data();
  const size_t size = out.numel();
  constexpr size_t grain = 16384;
  parallel_detail::parallel_for(0, (size + grain - 1) / grain, [&](size_t chunk) {
    const auto end = std::min(size, (chunk + 1) * grain);
    for (size_t i = chunk * grain; i < end; ++i) z[i] = op(x[i], y[i]);
  }, 2);
}

template<class F>
void binary(const Tensor& a, const Tensor& b, Tensor& out, F op) {
  if (!out.numel()) return;
  const float* x = a.data();
  const float* y = b.data();
  float* z = out.data();
  IterationPlan plan(out.get_shape(), a.get_stride(), b.get_stride());
  const auto inner = plan.inner();
  for_spans(out.numel(), plan, [&](size_t dst, size_t l, size_t r, size_t n) {
    if (inner.left == 1 && inner.right == 1) {
      for (size_t i = 0; i < n; ++i) z[dst+i] = op(x[l+i], y[r+i]);
    } else if (inner.left == 1 && inner.right == 0) {
      const float scalar = y[r];
      for (size_t i = 0; i < n; ++i) z[dst+i] = op(x[l+i], scalar);
    } else if (inner.left == 0 && inner.right == 1) {
      const float scalar = x[l];
      for (size_t i = 0; i < n; ++i) z[dst+i] = op(scalar, y[r+i]);
    } else {
      for (size_t i = 0; i < n; ++i) z[dst+i] = op(x[l+i*inner.left], y[r+i*inner.right]);
    }
  });
}

template<class F>
void unary(const Tensor& in, const Tensor& out, F op) {
  if (!out.numel()) return;
  const float* x = in.data();
  float* z = out.data();
  IterationPlan plan(in.get_shape(), in.get_stride(), in.get_stride());
  const int step = plan.inner().left;
  for_spans(out.numel(), plan, [&](size_t dst, size_t src, size_t, size_t n) {
    if (step == 1) {
      for (size_t i = 0; i < n; ++i) z[dst+i] = op(x[src+i]);
    } else {
      for (size_t i = 0; i < n; ++i) z[dst+i] = op(x[src+i*step]);
    }
  });
}

bool sme_enabled();
bool try_sme(const Tensor& a, const Tensor& b, Tensor& output);
void gemm(const Tensor& a, const Tensor& b, Tensor& output);
void sum(const Tensor& x, int dim, Tensor& output);
void maximum(const Tensor& x, int dim, Tensor& values, Tensor& indices);
void tanh_contiguous(const Tensor& x, Tensor& output);
void softmax(const Tensor& x, int dim, Tensor& output);

}  // namespace at::cpu
