#pragma once

#include "../tensor.h"

namespace at::cuda {

enum class Unary { Neg, Sign, Abs, Sin, Cos, Tanh, Clamp, Log, Exp, Pow, Sqrt };
enum class Binary { Add, Sub, Mul, Div, Eq, Ne, Lt, Le, Gt, Ge };

void unary(const Tensor& x, Tensor& out, Unary op, float p, float q);
void binary(const Tensor& a, const Tensor& b, Tensor& out, Binary op);
void scalar(const Tensor& x, Tensor& out, Binary op, float value, bool scalar_left);
void add_scaled(const Tensor& dst, const Tensor& src, float alpha);
void copy(const Tensor& dst, const Tensor& src);
void fill(const Tensor& dst, float value);
void scatter(const Tensor& dst, int dim, const Tensor& index, const Tensor& src);
void scatter_max_indices(const Tensor& dst, int dim, const Tensor& index, const Tensor& src);

void prepare_indices(const Tensor& index, int extent, Tensor& ids);
void indexed_read(const Tensor& x, const Tensor& ids, int dim, IndexMode mode, Tensor& out);
void indexed_backward(const Tensor& grad, const Tensor& ids, int dim, IndexMode mode, Tensor& dx,
                      bool add_to_existing = false);

void gemm(const Tensor& a, const Tensor& b, Tensor& output);
void gemm_bias(const Tensor& a, const Tensor& b, const Tensor& bias, Tensor& output);
void cublas_gemm(const Tensor& a, const Tensor& b, Tensor& output);
void sum(const Tensor& x, int dim, Tensor& out);
void maximum(const Tensor& x, int dim, Tensor& values, Tensor& indices);
void softmax(const Tensor& x, int dim, Tensor& out);
void softmax_backward(const Tensor& y, const Tensor& dy, int dim, Tensor& dx);
void mean(const Tensor& x, int dim, Tensor& out);
void variance(const Tensor& x, int dim, bool unbiased, Tensor& out);

void layer_norm(const Tensor& x, const Tensor* weight, const Tensor* bias, float eps,
                Tensor& y, Tensor& mean, Tensor& rstd);
void layer_norm_backward(const Tensor& x, const Tensor& dy, const Tensor* weight,
                         const Tensor& mean, const Tensor& rstd, Tensor* dx, Tensor* dw, Tensor* db);
void mse(const Tensor& x, const Tensor& target, bool mean, Tensor& loss);
void mse_backward(const Tensor& x, const Tensor& target, const Tensor& grad, bool mean,
                  Tensor* dx, Tensor* dt);
void tanh_backward(const Tensor& y, const Tensor& dy, Tensor& dx);
void patches(const Tensor& input, Tensor& output, int kh, int kw, int top, int left,
             int oh, int ow, bool fold);

}  // namespace at::cuda
