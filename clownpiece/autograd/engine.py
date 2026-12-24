"""Select the execution backend before building a graph."""
from contextlib import contextmanager
from contextvars import ContextVar
import os

from clownpiece import tensor_impl as cp

_backend = os.getenv("LT_AUTOGRAD_ENGINE", "native")
if _backend not in ("native", "python"):
    raise ValueError("LT_AUTOGRAD_ENGINE must be native or python")
native_enabled = _backend == "native" and os.getenv("CT_AUTOGRAD_PARALLEL") != "1"
_active_profile = ContextVar("backward_profile", default=None)


@contextmanager
def profile():
    """Record graph edges, host execution times and allocator deltas per backward."""
    if not native_enabled:
        raise RuntimeError("The backward profiler requires the native engine")
    traces = []
    token = _active_profile.set(traces)
    try:
        yield traces
    finally:
        _active_profile.reset(token)


def run(outputs, seeds, retain):
    from .function import AccumulateGrad
    from clownpiece.tensor import Tensor
    traces = _active_profile.get()
    if traces is None:
        cp.run_backward(outputs, seeds, Tensor, AccumulateGrad, retain, False)
        return
    devices = {"cpu", *(t.device for t in outputs)}
    before = {device: cp.memory_stats(device) for device in devices}
    trace = cp.run_backward(outputs, seeds, Tensor, AccumulateGrad, retain, True)
    trace["memory"] = {}
    for device, initial in before.items():
        final = cp.memory_stats(device)
        trace["memory"][device] = {key: final[key] - initial[key]
                                   for key in ("active_bytes", "allocations", "reuses")}
    traces.append(trace)


def apply(name, args):
    from clownpiece.tensor import Tensor
    impl, node = cp.autograd_apply(name, args)
    result = Tensor(impl, requires_grad=True)
    result.grad_fn = node
    return result
