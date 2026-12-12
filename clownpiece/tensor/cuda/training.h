#pragma once

#include "../tensor.h"

namespace at::cuda {

void gelu(const Tensor& x, const Tensor* dy, Tensor& out);
void attention_softmax(const Tensor& x, const Tensor& mask, float scale, const Tensor* dy,
                       const Tensor& stats, Tensor& out);
void cross_entropy(const Tensor& x, const Tensor& ids, Tensor& losses, Tensor& stats);
void cross_entropy_backward(const Tensor& x, const Tensor& ids, const Tensor& stats,
                            const Tensor& grad, Tensor& dx);
struct AdamVector {
    float *p, *m, *v;
    const void* g;
    unsigned index, count, offset;
    bool compact;
};
Tensor squared_norm(const std::vector<Tensor>& gradients, float scale,
                    std::vector<AdamVector>* vectors = nullptr);

void muon(const Tensor& p, const Tensor& g, const Tensor& velocity, const Tensor& control,
          float lr, float momentum, float decay);

struct AdamWOptions {
    float beta1, beta2, alpha1, alpha2, correction1, correction2, eps, lr, decay, grad_scale;
};
void adamw(const Tensor& p, const Tensor& g, const Tensor& m, const Tensor& v, AdamWOptions options,
           const Tensor* control = nullptr, bool recycle = false);
void adamw_vectors(const std::vector<AdamVector>& vectors, AdamWOptions options, const Tensor& control);

}  // namespace at::cuda
