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
  if (lanes == panel && k_step == 1 && k % panel == 0) {
    transpose_panel(dst, src, k, lane_step);
    return;
  }
  for (int p = 0; p < k; ++p) {
    for (int j = 0; j < lanes; ++j) dst[p*panel+j] = src[p*k_step+j*lane_step];
    std::fill(dst + p*panel+lanes, dst + (p+1)*panel, 0.f);
  }
}

// Four independent 16x16 outer products fill ZA. Inputs are padded, while
// predicated stores trim the right edge without touching the next row.
__arm_locally_streaming __arm_new("za") __attribute__((target("sme"), noinline))
void multiply_column(const float* left, const float* right, float* output,
                     int m, int cols, int k, int ldc) {
  const svbool_t all = svptrue_b32();
  const svbool_t first = svwhilelt_b32_s32(0, cols);
  const svbool_t second = svwhilelt_b32_s32(16, cols);
  for (int row = 0; row < m; row += panel) {
    svzero_za();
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
  if (output.numel() / m / n > 1) {
    if (!a.is_contiguous()) return false;
    for (int i = 0; i < d; ++i)
      if (a.size(i) > 1 && bs[i] != 0) return false;
    m = output.numel() / n;
    row_stride = k;
  }
  if (m < 16 || n < 16 || k < 16 || k > 16384 || size_t(m)*k > (1u << 24)) return false;
  const size_t row_blocks = (m + panel - 1) / panel;
  const size_t col_blocks = (n + panel - 1) / panel;
  Storage left(row_blocks * panel * k);
  const float* x = a.data();
  const float* y = b.data();
  float* z = output.data();
  float* packed = left.floats();
  parallel_detail::parallel_for(0, row_blocks, [&](size_t i) {
    const int row = i * panel;
    pack_panel(packed + size_t(row)*k, x + row*row_stride, std::min(panel, m-row), k, row_stride, as[d+1]);
  }, 8);
  parallel_detail::parallel_for(0, col_blocks, [&](size_t j) {
    const int col = j * panel;
    const int cols = std::min(panel, n-col);
    Storage right(size_t(panel)*k);
    pack_panel(right.floats(), y + col*bs[d+1], cols, k, bs[d+1], bs[d]);
    multiply_column(packed, right.floats(), z + col, m, cols, k, n);
  }, 2);
  return true;
#else
  return false;
#endif
}

}  // namespace at::cpu
