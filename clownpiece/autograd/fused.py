"""CUDA residual stream operations for pre-norm Transformer blocks."""

from clownpiece import tensor_impl as cp
from clownpiece.tensor import _graph_capture
from .cuda import _CudaFunction, _wrap


class ResidualLayerNorm(_CudaFunction):
    @staticmethod
    def forward(ctx, residual, branch, weight, bias, eps):
        total, y, stats = cp.cuda_residual_layer_norm(
            residual._impl, branch._impl, weight._impl, bias._impl, eps)
        if ctx is not None:
            ctx.total, ctx.weight, ctx.stats = total, weight._impl, stats
            ctx.watch(total, weight._impl)
        return _wrap(total), _wrap(y)

    @staticmethod
    def backward(ctx, dtotal, dy):
        grads = cp.cuda_residual_layer_norm_backward(
            ctx.total, ctx.weight, ctx.stats, dtotal._impl, dy._impl)
        return tuple(map(_wrap, grads))


def residual_layer_norm(residual, branch, weight, bias, eps=1e-5):
    """Return the FP32 residual sum and its affine LayerNorm in the branch dtype."""
    args = (residual, branch, weight, bias, eps)
    trace = _graph_capture.get()
    if trace is not None:
        return trace.call("residual_layer_norm", ResidualLayerNorm.dispatch, args, {})
    return ResidualLayerNorm.dispatch(*args)


class VocabLoss(_CudaFunction):
    @staticmethod
    def forward(ctx, x, weight, targets):
        try:
            losses, state = cp.cuda_vocab_loss(x._impl, weight._impl, targets)
        except IndexError as error:
            raise ValueError("target contains an invalid class index") from error
        if ctx is not None:
            ctx.state = state
            ctx.watch(x._impl, weight._impl)
        return _wrap(losses)

    @staticmethod
    def backward(ctx, grad):
        return tuple(map(_wrap, ctx.state.backward(grad._impl)))


def linear_cross_entropy(x, weight, targets):
    """Mean cross entropy for a low-precision input and a tied FP32 table."""
    trace = _graph_capture.get()
    if trace is not None:
        return trace.call("linear_cross_entropy", linear_cross_entropy, (x, weight, targets), {})
    losses = VocabLoss.dispatch(x.reshape([-1, x.shape[-1]]), weight, targets._impl)
    return losses.sum() / len(losses)
