#ifdef LT_WITH_CUDA
#include "cuda/ops.h"
#endif
#include "dispatch.h"
#include "cpu.h"
#include <cmath>
#include <limits>

#if defined(__ARM_NEON) && !defined(LT_PORTABLE)
#include <arm_neon.h>
#endif

namespace at::cpu {
namespace {

constexpr int tile = 64;

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(LT_PORTABLE)
// exp(x) for x <= 0, used only after subtracting a row maximum or -2*abs(x).
// Reduce to [-log(2)/2, log(2)/2] before evaluating the degree-7 series.
// Splitting the scale keeps subnormals and maps -infinity to zero.
inline float32x4_t exp_negative(float32x4_t x) {
  x = vmaxq_f32(x, vdupq_n_f32(-104.f));
  const auto q = vrndnq_f32(vmulq_n_f32(x, 1.44269504089f));
  const auto r = vfmsq_n_f32(vfmsq_n_f32(x, q, 0.693145751953125f), q, 1.42860677e-6f);
  auto v = vdupq_n_f32(1.f / 5040);
  for (float coefficient : {1.f/720, 1.f/120, 1.f/24, 1.f/6, 0.5f, 1.f, 1.f})
    v = vfmaq_f32(vdupq_n_f32(coefficient), v, r);
  const auto e = vaddq_s32(vcvtq_s32_f32(q), vdupq_n_s32(127));
  const auto high = vmaxq_s32(e, vdupq_n_s32(1));
  const auto low = vaddq_s32(vsubq_s32(e, high), vdupq_n_s32(127));
  return vmulq_f32(vmulq_f32(v, vreinterpretq_f32_s32(vshlq_n_s32(low, 23))),
                   vreinterpretq_f32_s32(vshlq_n_s32(high, 23)));
}
#endif

// A 4x8 register tile. The two panels have fixed leading dimension, even
// at the edges of a matrix. Transposed input weights are packed just once
// per panel, outside the multiply-accumulate loop.
inline void microkernel(const float* a, const float* b, float* c, int ldc, int depth) {
#if defined(__ARM_NEON) && !defined(LT_PORTABLE)
  float32x4_t lo[4], hi[4];
  for (int r = 0; r < 4; ++r) {
    lo[r] = vld1q_f32(c + r * ldc);
    hi[r] = vld1q_f32(c + r * ldc + 4);
  }
  for (int k = 0; k < depth; ++k) {
    const auto x = vld1q_f32(b + k * tile);
    const auto y = vld1q_f32(b + k * tile + 4);
    for (int r = 0; r < 4; ++r) {
      lo[r] = vfmaq_n_f32(lo[r], x, a[r * tile + k]);
      hi[r] = vfmaq_n_f32(hi[r], y, a[r * tile + k]);
    }
  }
  for (int r = 0; r < 4; ++r) {
    vst1q_f32(c + r * ldc, lo[r]);
    vst1q_f32(c + r * ldc + 4, hi[r]);
  }
#else
  float acc[4][8];
  for (int i = 0; i < 4; ++i) std::copy_n(c + i*ldc, 8, acc[i]);
  for (int k = 0; k < depth; ++k)
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 8; ++j) acc[i][j] += a[i*tile+k] * b[k*tile+j];
  for (int i = 0; i < 4; ++i) std::copy_n(acc[i], 8, c + i*ldc);
#endif
}

void pack(const float* src, float* dst, int rows, int cols, int sr, int sc) {
  for (int i = 0; i < rows; ++i) {
    if (sc == 1) std::copy_n(src + i*sr, cols, dst + i*tile);
    else for (int j = 0; j < cols; ++j) dst[i*tile+j] = src[i*sr+j*sc];
  }
}

size_t batch_offset(size_t batch, const Tensor& matrix) {
  size_t offset = 0;
  for (int d = matrix.dim() - 3; d >= 0; --d) {
    offset += (batch % matrix.get_shape()[d]) * matrix.get_stride()[d];
    batch /= matrix.get_shape()[d];
  }
  return offset;
}

// One independent reduction per output element. Input and output may
// have different strides; keepdim only adds a size-one axis.
template<class F>
void reduce_rows(const Tensor& x, int dim, F fn) {
  const auto& shape = x.get_shape();
  const auto& stride = x.get_stride();
  const int length = shape[dim];
  if (x.numel() == 0) return;
  const int count = x.numel() / length;
  int tail = 1;
  for (int d = dim + 1; d < x.dim(); ++d) tail *= shape[d];
  parallel_detail::parallel_for(0, count, [&](size_t row) {
    size_t offset = 0;
    if (x.is_contiguous()) {
      offset = (row / tail) * length * tail + row % tail;
    } else {
      size_t index = row;
      for (int d = x.dim() - 1; d >= 0; --d) {
        if (dim == d) continue;
        offset += (index % shape[d]) * stride[d];
        index /= shape[d];
      }
    }
    fn(row, x.data() + offset, stride[dim], length, tail);
  }, std::max(2, 32768 / length));
}

}  // namespace

void gemm(const Tensor& a, const Tensor& b, Tensor& output) {
  if (!output.numel()) return;
  const int rank = a.dim();
  const int m = a.size(-2), n = b.size(-1), k = a.size(-1);
  const auto& as = a.get_stride();
  const auto& bs = b.get_stride();
  const int ar = as[rank-2], ac = as[rank-1], br = bs[rank-2], bc = bs[rank-1];
  const int mt = 1 + (m - 1) / tile, nt = 1 + (n - 1) / tile;
  const int batches = output.numel() / m / n;
  float* dest = output.data();
  if (!k) {
    std::fill_n(dest, output.numel(), 0.0f);
    return;
  }
  if (try_sme(a, b, output)) return;
  const float* left = a.data();
  const float* right = b.data();
  const size_t jobs = size_t(batches) * mt * nt;
  const size_t work = size_t(std::min(m, tile)) * std::min(n, tile) * k;
  parallel_detail::parallel_for(0, jobs, [&](size_t job) {
    const size_t batch = job / nt / mt;
    const int row = (job / nt % mt) * tile, col = (job % nt) * tile;
    const int rows = std::min(tile, m-row), cols = std::min(tile, n-col);
    const float* x = left + batch_offset(batch, a) + row*ar;
    const float* y = right + batch_offset(batch, b) + col*bc;
    float* z = dest + (batch*m + row)*n + col;
    if (rows < 4 || cols < 8 || k < 8) {
      for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
          float acc = 0;
          for (int p = 0; p < k; ++p) acc += x[i*ar+p*ac] * y[p*br+j*bc];
          z[i*n+j] = acc;
        }
      }
      return;
    }

    alignas(64) float lhs[tile*tile], rhs[tile*tile];
    for (int i = 0; i < rows; ++i) std::fill_n(z + i*n, cols, 0.f);
    for (int start = 0; start < k; start += tile) {
      const int depth = std::min(tile, k-start);
      pack(x + start*ac, lhs, rows, depth, ar, ac);
      pack(y + start*br, rhs, depth, cols, br, bc);
      for (int i = 0; i < rows; i += 4) {
        for (int j = 0; j < cols; j += 8) {
          if (i + 4 <= rows && j + 8 <= cols) {
            microkernel(lhs + i*tile, rhs + j, z + i*n+j, n, depth);
          } else {
            for (int r = i; r < std::min(i+4, rows); ++r)
              for (int p = 0; p < depth; ++p)
                for (int c = j; c < std::min(j+8, cols); ++c)
                  z[r*n+c] += lhs[r*tile+p] * rhs[p*tile+c];
          }
        }
      }
    }
  }, std::max<size_t>(2, 131072 / work));
}

void sum(const Tensor& x, int dim, Tensor& output) {
  if (output.numel() == 0) return;
  float* dst = output.data();
  if (x.size(dim) == 0) {
    std::fill_n(dst, output.numel(), 0.f);
    return;
  }
  // Reduce groups of contiguous rows in input order. In particular,
  // summing a [tokens, hidden] bias gradient no longer walks columns.
  const int width = x.get_stride()[dim];
  if (x.is_contiguous() && width >= 16 && x.size(dim) > 1) {
    const int rows = x.size(dim);
    const float* src = x.data();
    const int groups = output.numel() / width;
    constexpr int block = 256;
    const int chunks = 1 + (width-1)/block;
    parallel_detail::parallel_for(0, size_t(groups) * chunks, [&](size_t task) {
      const int col = (task % chunks)*block;
      const int len = std::min(block, width-col);
      const int group = task / chunks;
      const float* in = src + group*rows*width + col;
      float* out = dst + group*width + col;
      std::copy_n(in, len, out);
      for (int i = 1; i < rows; ++i)
        for (int j = 0; j < len; ++j) out[j] += in[i*width+j];
    }, std::max(2, 128 / rows));
    return;
  }
  reduce_rows(x, dim, [&](size_t row, const float* src, int step, int n, int) {
    float total = 0.f;
    int i = 0;
    if (step == 1 && n >= 32) {
      float lanes[8] = {};
      for (; i <= n-8; i += 8)
        for (int j = 0; j < 8; ++j) lanes[j] += src[i+j];
      for (float v : lanes) total += v;
    }
    for (; i < n; ++i) total += src[i*step];
    dst[row] = total;
  });
}

void maximum(const Tensor& x, int dim, Tensor& values, Tensor& indices) {
  reduce_rows(x, dim, [&](size_t row, const float* src, int step, int n, int) {
    float best = src[0];
    int index = 0;
    for (int i = 1; i < n; ++i) {
      float v = src[i*step];
      if (v > best || (std::isnan(v) && !std::isnan(best))) {
        best = v;
        index = i;
      }
    }
    values.data()[row] = best;
    indices.data()[row] = static_cast<float>(index);
  });
}

void tanh_contiguous(const Tensor& x, Tensor& output) {
  const float* src = x.data();
  float* dst = output.data();
  const size_t size = x.numel();
  constexpr size_t grain = 16384;
  parallel_detail::parallel_for(0, (size+grain-1)/grain, [&](size_t task) {
    const auto end = std::min(size, (task+1)*grain);
    size_t i = task*grain;
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(LT_PORTABLE)
    const auto one = vdupq_n_f32(1.f);
    for (; i+4 <= end; i += 4) {
      const auto v = vld1q_f32(src+i);
      const auto magnitude = vabsq_f32(v);
      const auto t = exp_negative(vmulq_n_f32(magnitude, -2.f));
      auto y = vdivq_f32(vsubq_f32(one, t), vaddq_f32(one, t));
      const auto small = vminq_f32(magnitude, vdupq_n_f32(0.0625f));
      const auto square = vmulq_f32(small, small);
      const auto coeff = vfmaq_n_f32(vdupq_n_f32(-1.f/3), square, 2.f/15);
      y = vbslq_f32(vcltq_f32(magnitude, vdupq_n_f32(0.0625f)),
                    vfmaq_f32(small, vmulq_f32(small, square), coeff), y);
      vst1q_f32(dst+i, vbslq_f32(vdupq_n_u32(0x80000000u), v, y));
    }
#endif
    for (; i < end; ++i) dst[i] = std::tanh(src[i]);
  }, 2);
}

void softmax(const Tensor& x, int dim, Tensor& output) {
  reduce_rows(x, dim, [&](size_t row, const float* src, int step, int n, int tail) {
    float* dst = output.data() + (row / tail) * n * tail + row % tail;
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(LT_PORTABLE)
    if (step == 1 && tail == 1 && n >= 16) {
      int i = 0;
      auto max4 = vdupq_n_f32(src[0]);
      for (; i <= n-4; i += 4) max4 = vmaxq_f32(max4, vld1q_f32(src+i));
      float peak = vmaxvq_f32(max4);
      for (; i < n; ++i) peak = std::max(peak, src[i]);
      auto sum4 = vdupq_n_f32(0);
      for (i = 0; i <= n-4; i += 4) {
        const auto scaled = exp_negative(vsubq_f32(vld1q_f32(src+i), vdupq_n_f32(peak)));
        vst1q_f32(dst+i, scaled);
        sum4 = vaddq_f32(sum4, scaled);
      }
      float total = vaddvq_f32(sum4);
      for (; i < n; ++i) total += (dst[i] = std::exp(src[i] - peak));
      const float inv = 1.f / total;
      for (i = 0; i < n; ++i) dst[i] *= inv;
      return;
    }
#endif
    float peak = src[0];
    for (int i = 1; i < n; ++i) peak = std::max(peak, src[i*step]);
    float total = 0;
    for (int i = 0; i < n; ++i) {
      dst[i*tail] = std::exp(src[i*step] - peak);
      total += dst[i*tail];
    }
    float inv = 1.f / total;
    for (int i = 0; i < n; ++i) dst[i*tail] *= inv;
  });
}

}  // namespace at::cpu

namespace at {

const Kernels& kernels(Device device) {
  static const Kernels host{cpu::gemm, cpu::sum, cpu::maximum, cpu::softmax};
  if (device == Device::CPU) return host;
#ifdef LT_WITH_CUDA
  static const Kernels gpu{cuda::gemm, cuda::sum, cuda::maximum, cuda::softmax};
  return gpu;
#else
  throw std::runtime_error("No kernels registered for this device");
#endif
}

}  // namespace at
