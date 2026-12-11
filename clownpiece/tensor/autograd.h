#pragma once

#include "tensor.h"
#include <optional>

namespace at::autograd {

using Grad = std::optional<Tensor>;
using Grads = std::vector<Grad>;

struct Input {
    shape_t shape;
    DType dtype;
    Device device;
    bool needed;

    Input(const Tensor& x, bool needed)
        : shape(x.get_shape()), dtype(x.type()), device(x.device()), needed(needed) {}
    Tensor reduce(Tensor grad) const;
};

enum class Op {
    Add, Sub, Mul, Div, MatMul, Linear, Neg, Tanh, Log, Exp, Sqrt, Pow,
    Transpose, Reshape, View, Contiguous, Clone, BroadcastTo, Squeeze, Unsqueeze,
    Sum, Mean, Softmax, IndexedRead, Cast, LayerNorm, GELU
};

struct SavedTensor {
    Tensor tensor;
    uint64_t version;
    explicit SavedTensor(const Tensor& t) : tensor(t), version(t.get_storage().version()) {}
};

// Native derivative rules carry no Python references. Only values required by
// requested input gradients survive forward. Shape-only rules keep metadata.
struct Rule {
    Op op;
    std::vector<Input> inputs;
    std::vector<SavedTensor> saved;
    shape_t dims;
    float scalar = 0;
    bool keepdims = false;
    bool non_blocking = false;
    IndexMode mode = IndexMode::Gather;
    Device device;
    DType dtype = DType::Float32;

    explicit Rule(Op op) : op(op) {}
    bool needs(size_t i) const { return i < inputs.size() && inputs[i].needed; }
    void validate(const std::string& name) const;
    Tensor forward(const std::vector<Tensor>& args);
    Grads backward(const Tensor& grad) const;
    bool add_embedding_grad(const Tensor& grad, Tensor& destination) const;
};

Tensor layer_norm(const std::vector<Tensor>& args, int width, float eps, Rule* rule);
Grads layer_norm_backward(const Rule& rule, const Tensor& grad);
Tensor gelu(const Tensor& input, Rule* rule);
Tensor gelu_backward(const Tensor& x, const Tensor& t, const Tensor& grad);
Tensor linear(const Tensor& x, const Tensor& weight, const Tensor& bias);

}  // namespace at::autograd
