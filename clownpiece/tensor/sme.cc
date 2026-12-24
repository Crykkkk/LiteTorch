#include "cpu.h"

// Compile only the streaming functions for SME. The rest of this translation
// unit, including runtime feature detection, runs on baseline Apple Silicon.
#if !defined(LT_PORTABLE) && defined(__APPLE__) && defined(__aarch64__) && defined(__clang__) && \
    __clang_major__ >= 20 && __has_include(<arm_sme.h>)
#define LT_APPLE_SME
#include <arm_sme.h>
#include <sys/sysctl.h>
#endif

namespace at::cpu {
#ifdef LT_APPLE_SME
namespace {

constexpr int panel = 32;

__arm_locally_streaming __attribute__((target("sme"), noinline))
int streaming_lanes() { return svcntw(); }

bool available() {
  int flag = 0;
  size_t length = sizeof(flag);
  return sysctlbyname("hw.optional.arm.FEAT_SME", &flag, &length, nullptr, 0) == 0 &&
         flag && streaming_lanes() * 2 == panel;
}

// Transpose 32 rows into a packed K-major panel. ZA allows writing
// vertical slices after horizontal loads without a scalar shuffle loop.
__arm_locally_streaming __arm_new("za") __attribute__((target("sme"), noinline))
void transpose_panel(float* dst, const float* src, int k, int stride) {
  const auto all = svptrue_b32();
  for (int p = 0; p < k; p += panel) {
    for (int i = 0; i < 16; ++i) {
      const float* row = src + i*stride + p;
      svld1_hor_za32(0, i, all, row);
      svld1_hor_za32(1, i, all, row + 16);
      svld1_hor_za32(2, i, all, row + 16*stride);
      svld1_hor_za32(3, i, all, row + 16*stride + 16);
    }
    for (int i = 0; i < 16; ++i) {
      float* col = dst + (p+i)*panel;
      svst1_ver_za32(0, i, all, col);
      svst1_ver_za32(2, i, all, col + 16);
      svst1_ver_za32(1, i, all, col + 16*panel);
      svst1_ver_za32(3, i, all, col + 16*panel + 16);
    }
  }
}

void pack_panel(float* dst, const float* src, int lanes, int k, int lane_step, int k_step) {
  if (lanes == panel && lane_step == 1) {
    for (int p = 0; p < k; ++p) std::copy_n(src + p*k_step, panel, dst + p*panel);
    return;
  }
  int prefix = 0;
  if (lanes == panel && k_step == 1) {
    prefix = k / panel * panel;
    if (prefix) transpose_panel(dst, src, prefix, lane_step);
  }
  for (int p = prefix; p < k; ++p) {
    for (int j = 0; j < lanes; ++j) dst[p*panel+j] = src[p*k_step+j*lane_step];
    std::fill(dst + p*panel+lanes, dst + (p+1)*panel, 0.f);
  }
}

// Four independent 16x16 outer products fill ZA. Inputs are padded, while
// predicated stores trim the right edge without touching the next row.
__arm_locally_streaming __arm_new("za") __attribute__((target("sme"), noinline))
void multiply_column(const float* left, const float* right, float* output,
                     int m, int cols, int k, int ldc, bool accumulate) {
  const svbool_t all = svptrue_b32();
  const svbool_t first = svwhilelt_b32_s32(0, cols);
  const svbool_t second = svwhilelt_b32_s32(16, cols);
  for (int row = 0; row < m; row += panel) {
    svzero_za();
    // Reload the previous depth panel before continuing the exact same
    // sequence of outer products. Predication also protects both tails.
    if (accumulate) {
      for (int i = 0; i < 16 && row+i < m; ++i) {
        const float* src = output + (row+i)*ldc;
        svld1_hor_za32(0, i, first, src);
        if (cols > 16) svld1_hor_za32(1, i, second, src + 16);
        if (row+i+16 < m) {
          src += 16*ldc;
          svld1_hor_za32(2, i, first, src);
          if (cols > 16) svld1_hor_za32(3, i, second, src + 16);
        }
      }
    }
    const float* a = left + size_t(row)*k;
    for (int p = 0; p < k; ++p) {
      const auto a0 = svld1_f32(all, a + p*panel);
      const auto a1 = svld1_f32(all, a + p*panel + 16);
      const auto b0 = svld1_f32(all, right + p*panel);
      const auto b1 = svld1_f32(all, right + p*panel + 16);
      svmopa_za32_f32_m(0, all, all, a0, b0);
      svmopa_za32_f32_m(1, all, all, a0, b1);
      svmopa_za32_f32_m(2, all, all, a1, b0);
      svmopa_za32_f32_m(3, all, all, a1, b1);
    }
    for (int i = 0; i < 16 && row+i < m; ++i) {
      float* dst = output + (row+i)*ldc;
      svst1_hor_za32(0, i, first, dst);
      if (cols > 16) svst1_hor_za32(1, i, second, dst + 16);
      if (row+i+16 < m) {
        dst += 16*ldc;
        svst1_hor_za32(2, i, first, dst);
        if (cols > 16) svst1_hor_za32(3, i, second, dst + 16);
      }
    }
  }
}

}  // namespace
#endif

bool sme_enabled() {
#ifdef LT_APPLE_SME
  static const bool enabled = !std::getenv("LT_DISABLE_SME") && available();
  return enabled;
#else
  return false;
#endif
}

bool try_sme(const Tensor& a, const Tensor& b, Tensor& output) {
#ifdef LT_APPLE_SME
  if (!sme_enabled()) return false;
  int m = a.size(-2);
  const int k = a.size(-1), n = b.size(-1);
  const auto& as = a.get_stride();
  const auto& bs = b.get_stride();
  const int d = a.dim() - 2;
  int row_stride = as[d];
  // Flatten contiguous batches only when every batch shares its weight.
  int batches = output.numel() / m / n;
  if (batches > 1 && a.is_contiguous()) {
    bool shared = true;
    for (int i = 0; i < d; ++i)
      if (a.size(i) > 1 && bs[i] != 0) shared = false;
    if (shared) {
      m = output.numel() / n;
      row_stride = k;
      batches = 1;
    }
  }
  if (m < 16 || n < 16 || k < 16) return false;
  // The tied vocabulary projection has a very deep dX and a very tall dW.
  // Bound both the packed working set and the distance between output stores.
  constexpr int depth_limit = 2048;
  const int pack_k = std::min(k, depth_limit);
  const int pack_m = std::min(2048, (1 << 20) / (pack_k * panel) * panel);
  const size_t col_blocks = (size_t(n) + panel - 1) / panel;
  Storage left(size_t((std::min(pack_m, m) + panel - 1) / panel) * panel * pack_k);
  float* packed = left.floats();
  // Attention heads have independent, often interleaved Q/K/V matrices.
  // Resolve the broadcast strides once per head and reuse the packed workspace.
  for (int batch = 0; batch < batches; ++batch) {
    const float* x = a.data();
    const float* y = b.data();
    float* z = output.data() + size_t(batch) * m * n;
    for (int axis = d-1, index = batch; index && axis >= 0; --axis) {
      const int coordinate = index % a.size(axis);
      index /= a.size(axis);
      x += coordinate * as[axis];
      y += coordinate * bs[axis];
    }
    for (int row0 = 0; row0 < m; row0 += pack_m) {
      const int rows = std::min(pack_m, m - row0);
      const size_t row_blocks = (rows + panel - 1) / panel;
      for (int p = 0; p < k; p += pack_k) {
        const int depth = std::min(pack_k, k - p);
        parallel_detail::parallel_for(0, row_blocks, [&](size_t i) {
          const int row = i * panel;
          pack_panel(packed + size_t(row)*depth, x + (row0+row)*row_stride + p*as[d+1],
                     std::min(panel, rows-row), depth, row_stride, as[d+1]);
        }, 8);
        parallel_detail::parallel_for(0, col_blocks, [&](size_t j) {
          const int col = j * panel;
          const int cols = std::min(panel, n-col);
          Storage right(size_t(panel)*depth);
          pack_panel(right.floats(), y + col*bs[d+1] + p*bs[d], cols, depth, bs[d+1], bs[d]);
          multiply_column(packed, right.floats(), z + row0*n + col, rows, cols, depth, n, p != 0);
        }, 2);
      }
    }
  }
  return true;
#else
  return false;
#endif
}

}  // namespace at::cpu
