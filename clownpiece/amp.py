"""CUDA projection precision policy, scoped to the current Python context."""
from contextlib import contextmanager
from contextvars import ContextVar

_projection_type = ContextVar("projection_type", default=None)


@contextmanager
def autocast(dtype="bfloat16", *, enabled=True):
    """Cast CUDA Linear and matmul inputs while retaining FP32 model parameters."""
    if dtype not in ("float16", "bfloat16"):
        raise ValueError("autocast expects float16 or bfloat16")
    token = _projection_type.set(dtype if enabled else None)
    try:
        yield
    finally:
        _projection_type.reset(token)


def projection_dtype():
    return _projection_type.get()
