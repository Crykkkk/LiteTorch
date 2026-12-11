"""Single ordered compute stream per CUDA device. Event times are milliseconds."""
from contextlib import contextmanager

from clownpiece import Tensor, tensor_impl as _C
from .cuda_graph import GPTStep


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
    GEMMs with M, N or K not divisible by eight. 'tf32' permits rounding
    aligned FP32 inputs to TF32 for Tensor Cores. Keep backward in scope.
    """
    _device(0)
    previous = _C.cuda_set_matmul_backend(name)
    try:
        yield
    finally:
        _C.cuda_set_matmul_backend(previous)


def gemm_plans():
    """Return this thread's tuned contractions. Strides are in elements."""
    _device(0)
    return [dict(device=device, dtype=("float32", "float16", "bfloat16")[dtype],
                 shape=(m, n, k), strides=(ar, ac, br, bc), bias=bool(bias),
                 tile=(tm, tn), split_k=split)
            for device, dtype, m, n, k, ar, ac, br, bc, bias, tm, tn, split in _C.cuda_gemm_plans()]


def clear_gemm_cache():
    """Drop this thread's plans on all CUDA devices."""
    _device(0)
    _C.cuda_clear_gemm_cache()


def autotune_gemm(step, *, top_k=12, workspace_mib=32):
    """Run two real warmup steps, ranking uncached shapes then tuning the hottest.

    Optimizer updates in step happen twice. Only GEMMs replay during the search.
    The workspace limit is per split-K operation. Clear the cache to retune
    previously selected plans with a different budget.
    """
    _device(0)
    if not isinstance(top_k, int) or not 1 <= top_k <= 2**31 - 1:
        raise ValueError("top_k must be a positive int32")
    if not isinstance(workspace_mib, int) or not 0 <= workspace_mib <= 4096:
        raise ValueError("workspace_mib must be an integer in [0, 4096]")
    _C.cuda_begin_gemm_tuning()
    try:
        step()
        _C.cuda_rank_gemm_tuning(top_k, workspace_mib)
        step()
    except BaseException:
        _C.cuda_finish_gemm_tuning(False)
        raise
    _C.cuda_finish_gemm_tuning(True)
    return gemm_plans()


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
