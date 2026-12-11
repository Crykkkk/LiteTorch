"""Single ordered compute stream per CUDA device. Event times are milliseconds."""
from contextlib import contextmanager

from clownpiece import Tensor, tensor_impl as _C


def _device(device):
    name = f"cuda:{device}" if isinstance(device, int) else device
    if not isinstance(name, str) or not (name == "cuda" or name.startswith("cuda:")):
        raise ValueError("Expected a CUDA device index or name")
    if not _C.build_info()["cuda"]:
        raise RuntimeError("CUDA backend is unavailable in this build")
    return name


def device_count():
    return _C.cuda_device_count()


def is_available():
    return device_count() > 0


def get_device_name(device=0):
    name = _device(device)
    return _C.cuda_device_name(name)


def synchronize(device=0):
    name = _device(device)
    _C.cuda_synchronize(name)


def manual_seed(seed, device=0):
    name = _device(device)
    _C.cuda_manual_seed(name, seed)


def memory_stats(device=0):
    return _C.memory_stats(_device(device))


def reset_peak_memory_stats(device=0):
    _C.reset_peak_memory_stats(_device(device))


def empty_cache(device=0):
    _C.empty_cache(_device(device))


class Event:
    def __init__(self, device=0):
        name = _device(device)
        self._event = _C.CudaEvent(name)

    def record(self):
        self._event.record()
        return self

    def synchronize(self):
        self._event.synchronize()

    def elapsed_time(self, end):
        return self._event.elapsed_time(end._event)


def cublas_matmul(a, b):
    """Explicit forward-only reference for comparing the handwritten GEMM."""
    if not a.is_cuda or not b.is_cuda:
        raise ValueError("cuBLAS requires CUDA tensors")
    return Tensor(_C.cublas_matmul(a._impl, b._impl), requires_grad=False)


@contextmanager
def matmul_backend(name):
    """Select CUDA GEMMs on this host thread, including calls made during backward.

    The default 'native' fuses Linear bias. 'native-split' and 'cublas' share
    an unfused bias kernel. 'hybrid' uses cuBLAS except for mixed-precision
    GEMMs with M, N or K not divisible by eight. Keep backward in scope.
    """
    _device(0)
    previous = _C.cuda_set_matmul_backend(name)
    try:
        yield
    finally:
        _C.cuda_set_matmul_backend(previous)


@contextmanager
def gemm_trace():
    """Collect (M, N, K, batches, bias, cuBLAS, elapsed_ms) rows for one diagnostic pass."""
    _device(0)
    rows = []
    _C.cuda_start_gemm_trace()
    try:
        yield rows
    finally:
        rows.extend(_C.cuda_finish_gemm_trace())
