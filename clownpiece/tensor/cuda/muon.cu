#include "common.cuh"
#include "training.h"
#include <cmath>

namespace at::cuda {
namespace {
using bf16 = __nv_bfloat16;

template<class T>
__global__ void nesterov(const T* grad, float* velocity, bf16* direction, int n,
                         const float* control, float momentum) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (control[2] < 0) {
        direction[i] = bf16(0.f);
        return;
    }
    float g = float(grad[i]) * control[2];
    float v = fmaf(momentum, velocity[i], (1.f - momentum) * g);
    velocity[i] = v;
    direction[i] = bf16(fmaf(momentum, v, (1.f - momentum) * g));
}

__global__ void normalize(bf16* x, int n, const float* squared) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = bf16(float(x[i]) / (sqrtf(*squared) + 1.e-7f));
}

__global__ void combine(bf16* product, const bf16* other, int n, float alpha, float beta) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) product[i] = bf16(fmaf(alpha, float(product[i]), beta * float(other[i])));
}

__global__ void update(float* p, const bf16* direction, int n, float step, float decay,
                       const float* control) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && control[2] >= 0) p[i] = fmaf(-step, float(direction[i]), decay * p[i]);
}
}  // namespace

// Operate on the smaller Gram matrix. Right-multiply tall weights to keep
// both ping-pong buffers in the original contiguous weight layout.
void muon(const Tensor& p, const Tensor& g, const Tensor& velocity, const Tensor& control,
          float lr, float momentum, float decay) {
    const int rows = p.size(0), cols = p.size(1), n = p.numel();
    const int side = std::min(rows, cols);
    const auto blocks = [](int count) { return (count - 1) / 256 + 1; };
    auto queue = stream(p.device());
    Tensor x(p.get_shape(), DType::BFloat16, p.device());
    Tensor next = x.empty_like();
    Tensor gram({side, side}, x.type(), p.device()), poly = gram.empty_like();
    auto prepare = [&](auto* gradient) {
        nesterov<<<blocks(n), 256, 0, queue>>>(gradient, ptr<float>(velocity), ptr<bf16>(x),
                                               n, ptr<float>(control), momentum);
    };
    if (g.type() == DType::BFloat16) prepare(ptr<bf16>(g));
    else prepare(ptr<float>(g));
    auto squared = squared_norm({x}, 1.f);
    normalize<<<blocks(n), 256, 0, queue>>>(ptr<bf16>(x), n, ptr<float>(squared));
    for (int k = 0; k < 5; ++k) {
        const auto t = x.transpose(0, 1);
        if (rows <= cols) gemm(x, t, gram);
        else gemm(t, x, gram);
        gemm(gram, gram, poly);
        combine<<<blocks(side * side), 256, 0, queue>>>(ptr<bf16>(poly), ptr<bf16>(gram),
                                                        side * side, 2.0315f, -4.7750f);
        if (rows <= cols) gemm(poly, x, next);
        else gemm(x, poly, next);
        combine<<<blocks(n), 256, 0, queue>>>(ptr<bf16>(next), ptr<bf16>(x), n, 1.f, 3.4445f);
        std::swap(x, next);
    }
    float step = lr * std::sqrt(std::max(1.f, float(rows) / cols));
    update<<<blocks(n), 256, 0, queue>>>(ptr<float>(p), ptr<bf16>(x), n, step,
                                        1.f - lr * decay, ptr<float>(control));
    check_launch("Muon matrix update");
}
}  // namespace at::cuda
