from setuptools import setup, Extension
import pybind11
import os

backend = os.getenv("CT_PARALLEL_BACKEND", "seq").lower()
valid_backends = {"seq", "thread", "openmp", "pool"}
if backend not in valid_backends:
    raise RuntimeError(f"Unknown CT_PARALLEL_BACKEND={backend!r}; expected one of {sorted(valid_backends)}")

define_macros = []
extra_compile_args = ['-std=c++17', '-O3', '-Wall']
extra_link_args = []

if backend == "thread":
    define_macros.append(("CT_PARALLEL_THREAD_PER_OP", "1"))
    extra_compile_args.append("-pthread")
    extra_link_args.append("-pthread")
elif backend == "openmp":
    define_macros.append(("CT_PARALLEL_OPENMP", "1"))
    extra_compile_args.append("-fopenmp")
    extra_link_args.append("-fopenmp")
elif backend == "pool":
    define_macros.append(("CT_PARALLEL_THREAD_POOL", "1"))
    extra_compile_args.append("-pthread")
    extra_link_args.append("-pthread")

ext_modules = [
    Extension(
        'tensor_impl',
        sources=[
            "tensor/autograd.cc",
            "tensor/normalization.cc",
            "tensor/autograd_bindings.cc",
            "tensor/meta.cc",
            "tensor/runtime.cc",
            "tensor/cpu.cc",
            "tensor/sme.cc",
            "tensor/tensor.cc",
            "tensor/indexing.cc",
            "tensor/tensor_pybind.cc"
        ],
        include_dirs=[
            pybind11.get_include(),
            "tensor/",
        ],
        define_macros=define_macros,
        language='c++',
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
    ),
]

setup(
    name='tensor_impl',
    version='0.0.1',
    ext_modules=ext_modules,
)
