"""Fused CUDA training functions. TensorBaseImpl owns the saved storage."""
import math

from clownpiece import tensor_impl as cp
from clownpiece.tensor import Tensor, is_grad_enabled_with_params
from .function import Function


def _wrap(impl):
    return None if impl is None else Tensor(impl, requires_grad=False)


class _CudaFunction(Function):
    @classmethod
    def dispatch(cls, *args):
        if is_grad_enabled_with_params(*args):
            return cls().apply(*args)
        return cls.forward(None, *args)


class Linear(_CudaFunction):
    @staticmethod
    def forward(ctx, x, weight, bias):
        rows = math.prod(x.shape[:-1])
        matrix = x._impl.reshape([rows, x.shape[-1]]) if x.dim() != 2 else x._impl
        out = cp.cuda_linear(matrix, weight._impl, bias._impl)
        if ctx is not None:
            ctx.input_shape = list(x.shape)
            ctx.rows = rows
            ctx.x = matrix if weight.requires_grad else None
            ctx.weight = weight._impl if x.requires_grad else None
            ctx.need_bias = bias.requires_grad
            ctx.watch(ctx.x, ctx.weight)
        if x.dim() != 2:
            out = out.view([*x.shape[:-1], weight.shape[0]])
        return _wrap(out)

    @staticmethod
    def backward(ctx, grad):
        dy = grad._impl.reshape([ctx.rows, grad.shape[-1]]) if grad.dim() != 2 else grad._impl
        dx = dw = db = None
        if ctx.weight is not None:
            dx = dy.matmul(ctx.weight)
            if len(ctx.input_shape) != 2:
                dx = dx.view(ctx.input_shape)
        if ctx.x is not None:
            dw = dy.transpose(0, 1).matmul(ctx.x)
        if ctx.need_bias:
            db = dy.sum(0)
        return _wrap(dx), _wrap(dw), _wrap(db)


class LayerNorm(_CudaFunction):
    @staticmethod
    def forward(ctx, x, weight, bias, features, eps):
        matrix = x._impl.reshape([len(x) // features, features]).contiguous()
        w = weight._impl.contiguous() if weight is not None else None
        b = bias._impl.contiguous() if bias is not None else None
        y, mean, rstd = cp.cuda_layer_norm(matrix, w, b, eps)
        if ctx is not None:
            ctx.input_shape = list(x.shape)
            ctx.matrix, ctx.w, ctx.mean, ctx.rstd = matrix, w, mean, rstd
            ctx.watch(matrix, w)
            ctx.needs = (x.requires_grad, weight is not None and weight.requires_grad,
                         bias is not None and bias.requires_grad)
        return _wrap(y.view(list(x.shape)))

    @staticmethod
    def backward(ctx, grad):
        dy = grad._impl.reshape(ctx.matrix.shape)
        dx, dw, db = cp.cuda_layer_norm_backward(
            ctx.matrix, dy, ctx.w, ctx.mean, ctx.rstd, *ctx.needs)
        if dx is not None:
            dx = dx.view(ctx.input_shape)
        if ctx.w is None:
            return _wrap(dx)
        return _wrap(dx), _wrap(dw), _wrap(db)


class MSELoss(_CudaFunction):
    @staticmethod
    def forward(ctx, x, target, mean):
        a, b = x._impl.contiguous(), target._impl.contiguous()
        if ctx is not None:
            ctx.x, ctx.target, ctx.mean = a, b, mean
            ctx.watch(a, b)
            ctx.needs = (x.requires_grad, target.requires_grad)
        return _wrap(cp.cuda_mse(a, b, mean))

    @staticmethod
    def backward(ctx, grad):
        dx, dt = cp.cuda_mse_backward(ctx.x, ctx.target, grad._impl, ctx.mean, *ctx.needs)
        return _wrap(dx), _wrap(dt)
