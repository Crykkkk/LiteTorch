"""Causal self-attention on packed CUDA projection outputs."""
import os

from clownpiece import tensor_impl as cp
from clownpiece.tensor import _graph_capture
from .cuda import _CudaFunction, _wrap


def use_flash(dtype, head_dim, dropout):
    supported = ((dtype in ("float16", "bfloat16") and head_dim in (64, 128))
                 or (dtype == "float32" and head_dim == 64))
    return (supported and not dropout and os.getenv("LT_FLASH") != "0"
            and hasattr(cp, "cuda_flash_attention"))


class FlashAttention(_CudaFunction):
    @staticmethod
    def forward(ctx, qkv):
        x = qkv._impl.contiguous()
        out, lse = cp.cuda_flash_attention(x)
        if ctx is not None:
            ctx.x, ctx.out, ctx.lse = x, out, lse
            ctx.watch(x, out)
        return _wrap(out)

    @staticmethod
    def backward(ctx, grad):
        dy = grad.to(dtype=ctx.out.dtype)._impl.contiguous()
        return _wrap(cp.cuda_flash_attention_backward(ctx.x, ctx.out, ctx.lse, dy))


def flash_attention(qkv):
    """Map [batch, sequence, 3, heads, dim] to [batch, sequence, heads, dim]."""
    trace = _graph_capture.get()
    if trace is not None:
        return trace.call("flash_attention", FlashAttention.dispatch, (qkv,), {})
    return FlashAttention.dispatch(qkv)
