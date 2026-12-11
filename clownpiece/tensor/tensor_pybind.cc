#include "cpu.h"
#include <pybind11/pybind11.h>
#include <pybind11/operators.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <sstream>
#include <climits>
#include <cstring>
#include "tensor.h"
#include "meta.h"
#include <string>

// Macro to simplify GIL release for compute-heavy functions
#define RELEASE_GIL py::call_guard<py::gil_scoped_release>()

// "Idiot-proof" macros for automatic GIL release on compute functions
#define DEF_COMPUTE_METHOD(name, func, ...) \
    .def(name, func, ##__VA_ARGS__, RELEASE_GIL)

#define DEF_COMPUTE_LAMBDA(name, lambda_expr, ...) \
    .def(name, lambda_expr, ##__VA_ARGS__, RELEASE_GIL)

#define MODULE_DEF_COMPUTE(name, func, ...) \
    m.def(name, func, ##__VA_ARGS__, RELEASE_GIL)

// Macro for non-compute functions (keeps GIL)
#define DEF_SIMPLE(name, func, ...) \
    .def(name, func, ##__VA_ARGS__)

namespace py = pybind11;
#ifdef LT_WITH_CUDA
#include "cuda/runtime.h"
void bind_cuda(py::module_& m);
#endif
using shape_t = at::shape_t;
using Tensor = at::Tensor;
using stride_t = at::stride_t;
using dtype = at::dtype;
using Storage = at::Storage;
using slice_t = at::slice_t;

void parse_nested_list(const py::handle& obj, std::vector<at::dtype>& data, shape_t& shape, int depth);
Tensor indexed_view(const Tensor& self, py::object index);
Tensor tensor_reshape_wrapper(const Tensor &self, py::args args, bool copy);
Tensor tensor_view_wrapper(const Tensor &self, py::args args);
py::object tensor_to_list(const at::Tensor& tensor);

py::object scalar(const Tensor& t, size_t offset) {
    if (t.device().is_cuda()) {
        Tensor view({}, {}, static_cast<int>(offset), t.get_storage());
        return scalar(view.to(at::Device::CPU), 0);
    }
    const auto& storage = t.get_storage();
    if (at::is_integer(t.type())) return py::int_(storage.read_int(offset));
    return py::float_(storage.read_float(offset));
}

void read_indices(py::handle obj, size_t depth, shape_t& shape, std::vector<int64_t>& data) {
    if (!py::isinstance<py::list>(obj)) {
        if (depth != shape.size()) throw py::value_error("Ragged index tensor");
        data.push_back(py::cast<int64_t>(obj));
        return;
    }
    auto items = py::reinterpret_borrow<py::list>(obj);
    if (depth == shape.size()) shape.push_back(static_cast<int>(items.size()));
    if (shape.at(depth) != static_cast<int>(items.size())) throw py::value_error("Ragged index tensor");
    for (auto item : items) read_indices(item, depth + 1, shape, data);
}

void bind_autograd(py::module_& m);

PYBIND11_MODULE(tensor_impl, m) {
    bind_autograd(m);
    m.def("build_info", [] {
        const char* policy = "seq";
        size_t threads = 1;
#if defined(CT_PARALLEL_THREAD_POOL)
        policy = "pool";
#elif defined(CT_PARALLEL_THREAD_PER_OP)
        policy = "thread";
#elif defined(CT_PARALLEL_OPENMP)
        policy = "openmp";
#endif
        if (std::string(policy) != "seq") threads = at::parallel_detail::configured_num_threads();
        py::dict info;
        info["threads"] = threads;
        info["backend"] = policy;
        info["compiler"] = __VERSION__;
#ifdef LT_WITH_CUDA
        info["cuda"] = true;
#else
        info["cuda"] = false;
#endif
#ifdef NDEBUG
        info["assertions"] = false;
#else
        info["assertions"] = true;
#endif
        info["sme"] = at::cpu::sme_enabled();
#if defined(__ARM_NEON) && !defined(LT_PORTABLE)
        info["neon"] = true;
#else
        info["neon"] = false;
#endif
        return info;
    });
    m.def("memory_stats", [](const std::string& device) {
        const auto s = at::allocator(at::parse_device(device)).stats();
        py::dict result;
        result["active_bytes"] = s.active_bytes;
        result["peak_bytes"] = s.peak_bytes;
        result["cached_bytes"] = s.cached_bytes;
        result["allocations"] = s.allocations;
        result["reuses"] = s.reuses;
#ifdef LT_WITH_CUDA
        auto d = at::parse_device(device);
        if (d.is_cuda()) {
            auto [reserved, high] = at::cuda::pool_reservation(d);
            result["reserved_bytes"] = reserved;
            result["peak_reserved_bytes"] = high;
        }
#endif
        return result;
    }, py::arg("device") = "cpu");
    m.def("reset_peak_memory_stats", [](const std::string& device) {
        at::allocator(at::parse_device(device)).reset_peak();
    }, py::arg("device") = "cpu");
    m.def("empty_cache", [](const std::string& device) {
        at::allocator(at::parse_device(device)).clear();
    }, py::arg("device") = "cpu", RELEASE_GIL);
    m.def("check_device", [](const std::string& name) { at::allocator(at::parse_device(name)); });
    m.def("typed_full", [](const shape_t& dims, float value, const std::string& type, const std::string& device) {
        Tensor out(dims, at::parse_type(type), at::parse_device(device));
        out.fill_(value);
        return out;
    }, RELEASE_GIL);
    m.def("typed_randn", [](const shape_t& dims, const std::string& type, const std::string& device) {
        auto d = at::parse_device(device);
        auto dtype = at::parse_type(type);
        if (d == at::Device::CPU) return at::randn(dims).cast(dtype);
        Tensor out(dims, dtype, d);
#ifdef LT_WITH_CUDA
        at::cuda::randn(out);
#endif
        return out;
    });
    m.def("typed_empty", [](const shape_t& dims, const std::string& type, const std::string& device) {
        return Tensor(dims, at::parse_type(type), at::parse_device(device));
    });
    m.def("from_numpy", [](const py::array& array) {
        auto src = py::array::ensure(array, py::array::c_style);
        if (!src) throw py::value_error("Could not make array contiguous");
        shape_t shape;
        for (int i = 0; i < src.ndim(); ++i) {
            if (src.shape(i) > INT_MAX) throw py::value_error("Array dimension too large");
            shape.push_back(static_cast<int>(src.shape(i)));
        }
        at::DType type;
        if (!src.dtype().attr("isnative").cast<bool>()) throw py::type_error("Expected native byte order");
        const auto kind = src.dtype().kind();
        if (kind == 'f' && src.itemsize() == 4) type = at::DType::Float32;
        else if (kind == 'i' && src.itemsize() == 4) type = at::DType::Int32;
        else if (kind == 'i' && src.itemsize() == 8) type = at::DType::Int64;
        else if (kind == 'f' && src.itemsize() == 2) type = at::DType::Float16;
        else throw py::type_error("Expected float32, float16, int32 or int64 array");
        Tensor result(shape, type);
        if (src.nbytes()) std::memcpy(result.get_storage().host(), src.data(), src.nbytes());
        return result;
    }, py::arg("array").noconvert());
    m.def("index_tensor", [](py::object values, const std::string& type) {
        shape_t shape;
        std::vector<int64_t> data;
        read_indices(values, 0, shape, data);
        Tensor out(shape, at::parse_type(type));
        if (static_cast<size_t>(out.numel()) != data.size()) throw py::value_error("Ragged index tensor");
        for (size_t i = 0; i < data.size(); ++i) out.get_storage().write_int(i, data[i]);
        return out;
    });

    py::class_<at::Tensor, std::shared_ptr<at::Tensor>>(m, "TensorBaseImpl")
        .def(py::init<>())
        .def("__repr__",
            [](const at::Tensor &t) {
                std::ostringstream oss;
                // oss << "I AM CLOWNPIECE TENSOR!\n";
                oss << t;
                return oss.str();
            }
        )
        /*** Part Ø: Bindings for graderlib ***/
        .def_property_readonly("shape", &at::Tensor::get_shape)
        .def_property_readonly("device", [](const Tensor& t) {
            return t.device().name();
        })
        .def_property_readonly("dtype", [](const Tensor& t) { return at::type_name(t.type()); })
        .def_property_readonly("stride", &Tensor::get_stride)
        .def_property_readonly("storage_offset", py::overload_cast<>(&Tensor::get_offset, py::const_))
        .def_property_readonly("nbytes", [](const Tensor& t) { return t.numel()*at::element_size(t.type()); })
        .def("cast", [](const Tensor& t, const std::string& name) { return t.cast(at::parse_type(name)); }, RELEASE_GIL)
        .def("to", [](const Tensor& t, const std::string& device, bool non_blocking) {
            return t.to(at::parse_device(device), non_blocking);
        }, py::arg("device"), py::arg("non_blocking") = false, RELEASE_GIL)
        .def_property_readonly("version", [](const Tensor& t) { return t.get_storage().version(); })
        .def("numpy", [](const Tensor& t) {
            Tensor host = t.to(at::Device::CPU).contiguous();
            if (host.type() == at::DType::BFloat16) host = host.as_float();
            py::array result(py::dtype(at::type_name(host.type())), host.get_shape());
            if (host.numel()) {
                const auto* start = static_cast<const char*>(host.get_storage().host());
                std::memcpy(result.mutable_data(), start + host.get_offset()*at::element_size(host.type()),
                            result.nbytes());
            }
            return result;
        })
        .def("fill_", &Tensor::fill_, RELEASE_GIL)
        .def("data_at", [](const Tensor& t, int i) { return scalar(t, t.offset_at(i)); })
        .def("change_data_at", [](Tensor& t, int i, float value) {
            Tensor({}, {}, static_cast<int>(t.offset_at(i)), t.get_storage()).fill_(value);
        })
        .def("tolist", [](const Tensor& t) { return tensor_to_list(t.to(at::Device::CPU)); })
        .def(py::pickle(
            [](const Tensor& t) {
                auto flat = t.to(at::Device::CPU).contiguous();
                size_t width = at::element_size(t.type());
                const char* bytes = static_cast<const char*>(flat.get_storage().host());
                return py::make_tuple(t.get_shape(), at::type_name(t.type()),
                    py::bytes(t.numel() ? bytes + flat.get_offset()*width : "", t.numel()*width));
            },
            [](py::tuple state) {
                if (state.size() == 2) {
                    return Tensor(state[0].cast<shape_t>(), state[1].cast<std::vector<float>>());
                }
                if (state.size() != 3) throw py::value_error("Invalid tensor state");
                Tensor t(state[0].cast<shape_t>(), at::parse_type(state[1].cast<std::string>()));
                const auto bytes = state[2].cast<std::string>();
                if (bytes.size() != t.numel()*at::element_size(t.type()))
                    throw py::value_error("Incorrect serialized tensor size");
                if (!bytes.empty()) std::memcpy(t.get_storage().host(), bytes.data(), bytes.size());
                return t;
            }
        ))

        /*** Part I: constructors, assignments, destructors, and item() ***/
        /* constructors */
        .def(py::init<at::dtype>(), py::arg("value"))
        // .def(py::init<const shape_t &>(), py::arg("shape"))
        .def(py::init<const shape_t &, at::dtype>(), py::arg("shape"), py::arg("value"))
        .def(py::init<const shape_t &, std::function<at::dtype()>>(), py::arg("shape"), py::arg("generator"))
        .def(py::init<const shape_t &, at::vec<at::dtype>>(), py::arg("shape"), py::arg("data"))
        .def(py::init<const shape_t &, at::stride_t, int, at::Storage>(), py::arg("shape"), py::arg("stride"), py::arg("offset"), py::arg("storage"))
        .def(py::init<const at::Tensor&>(), py::arg("other"))

        // Initialize from a Python list given shape
        .def(py::init([](const py::list& list) {
            at::vec<at::dtype> data;
            shape_t shape;
            parse_nested_list(list, data, shape, 0);
            return new at::Tensor(shape, data);
        }), py::arg("data"))

        /* assignments */
        .def("__copy__", &at::Tensor::clone, RELEASE_GIL, "Create a copy of the tensor")
        .def("__deepcopy__", &at::Tensor::clone, RELEASE_GIL, "Create a deep copy of the tensor")

        /* item() */
        .def("item", [](const Tensor& t) {
            if (t.numel() != 1) throw py::value_error("item requires a single value");
            return scalar(t, t.get_offset());
        })



        /*** Part II: utils, clone, make contiguous and copy_ ***/
        .def("dim", &at::Tensor::dim)
        .def("size", [](const Tensor &self) {
            return self.size();
        }, "Get the size of the tensor")
        .def("size", [](const Tensor &self, int dim) {
            return self.size(dim);
        }, py::arg("dim"), "Get the size of a specific dimension")
        .def("is_contiguous", &at::Tensor::is_contiguous, "Check if the tensor is contiguous")

        .def("clone", &at::Tensor::clone, RELEASE_GIL)
        .def("contiguous", &at::Tensor::contiguous, RELEASE_GIL, "Make the tensor contiguous")
        .def("add_", &Tensor::add_, py::arg("other"), py::arg("alpha") = 1.f, RELEASE_GIL)
        .def("copy_", &at::Tensor::copy_, py::arg("other"), RELEASE_GIL, "Copy data from another tensor")
        .def("scatter_", &at::Tensor::scatter_,
             py::arg("dim"), py::arg("index"), py::arg("src"), RELEASE_GIL,
             "Scatter values from src tensor to this tensor along a specified dimension using index tensor")



        /*** Part III: subscriptor ***/
        .def("__getitem__", &indexed_view)
        .def("__setitem__", [](Tensor& self, py::object index, py::object value) {
            auto target = indexed_view(self, index);
            if (py::isinstance<Tensor>(value)) {
                target.copy_(value.cast<const Tensor&>());
            } else if (at::is_integer(target.type())) {
                if (target.numel() != 1) throw py::value_error("Expected a scalar destination");
                Tensor host(shape_t{}, target.type());
                host.get_storage().write_int(0, value.cast<int64_t>());
                target.copy_(host);
            } else {
                target = value.cast<float>();
            }
        })

        /*** Part IV: Element-wise Binary and Unary Operators ***/
        .def("__gt__", [](const at::Tensor &a, const at::Tensor &b) { return a > b; }, RELEASE_GIL)
        .def("__gt__", [](const at::Tensor &a, at::dtype b) { return a > at::Tensor(b); }, RELEASE_GIL)
        .def("__gt__", [](at::dtype a, const at::Tensor &b) { return at::Tensor(a) > b; }, RELEASE_GIL)
        .def("__ge__", [](const at::Tensor &a, const at::Tensor &b) { return a >= b; }, RELEASE_GIL)
        .def("__ge__", [](const at::Tensor &a, at::dtype b) { return a >= at::Tensor(b); }, RELEASE_GIL)
        .def("__ge__", [](at::dtype a, const at::Tensor &b) { return at::Tensor(a) >= b; }, RELEASE_GIL)
        .def("__lt__", [](const at::Tensor &a, const at::Tensor &b) { return a < b; }, RELEASE_GIL)
        .def("__lt__", [](const at::Tensor &a, at::dtype b) { return a < at::Tensor(b); }, RELEASE_GIL)
        .def("__lt__", [](at::dtype a, const at::Tensor &b) { return at::Tensor(a) < b; }, RELEASE_GIL)
        .def("__le__", [](const at::Tensor &a, const at::Tensor &b) { return a <= b; }, RELEASE_GIL)
        .def("__le__", [](const at::Tensor &a, at::dtype b) { return a <= at::Tensor(b); }, RELEASE_GIL)
        .def("__le__", [](at::dtype a, const at::Tensor &b) { return at::Tensor(a) <= b; }, RELEASE_GIL)
        .def("__eq__", [](const at::Tensor &a, const at::Tensor &b) { return a == b; }, RELEASE_GIL)
        .def("__eq__", [](const at::Tensor &a, at::dtype b) { return a == at::Tensor(b); }, RELEASE_GIL)
        .def("__eq__", [](at::dtype a, const at::Tensor &b) { return at::Tensor(a) == b; }, RELEASE_GIL)
        .def("__ne__", [](const at::Tensor &a, const at::Tensor &b) { return a != b; }, RELEASE_GIL)
        .def("__ne__", [](const at::Tensor &a, at::dtype b) { return a != at::Tensor(b); }, RELEASE_GIL)
        .def("__ne__", [](at::dtype a, const at::Tensor &b) { return at::Tensor(a) != b; }, RELEASE_GIL)

        .def("__neg__", [](const at::Tensor &a) {return -a;}, RELEASE_GIL)
        .def("__add__", [](const at::Tensor &a, const at::Tensor &b) {return a + b;}, RELEASE_GIL)
        .def("__add__", [](const at::Tensor &a, at::dtype &b) {return a + b;}, RELEASE_GIL)
        .def("__radd__", [](const at::Tensor &a, at::dtype &b) {return a + b;}, RELEASE_GIL)
        .def("__sub__", [](const at::Tensor &a, const at::Tensor &b) {return a - b;}, RELEASE_GIL)
        .def("__sub__", [](const at::Tensor &a, at::dtype &b) {return a - b;}, RELEASE_GIL)
        .def("__rsub__", [](const at::Tensor &a, at::dtype &b) {   return b - a;}, RELEASE_GIL)
        .def("__mul__", [](const at::Tensor &a, const at::Tensor &b) {return a * b;}, RELEASE_GIL)
        .def("__mul__", [](const at::Tensor &a, at::dtype &b) {return a * b;}, RELEASE_GIL)
        .def("__rmul__", [](const at::Tensor &a, at::dtype &b) {return a * b;}, RELEASE_GIL)
        .def("__truediv__", [](const at::Tensor &a, const at::Tensor &b) {return a / b;}, RELEASE_GIL)
        .def("__truediv__", [](const at::Tensor &a, at::dtype &b) {return a / b;}, RELEASE_GIL)
        .def("__rtruediv__", [](const at::Tensor &a, at::dtype &b) {return b / a;}, RELEASE_GIL)

        .def("sign", &at::Tensor::sign, RELEASE_GIL)
        .def("abs", &at::Tensor::abs, RELEASE_GIL)
        .def("__abs__", &at::Tensor::abs, RELEASE_GIL)
        .def("sin", &at::Tensor::sin, RELEASE_GIL)
        .def("cos", &at::Tensor::cos, RELEASE_GIL)
        .def("tanh", &at::Tensor::tanh, RELEASE_GIL)
        .def("clamp", &at::Tensor::clamp, py::arg("min"), py::arg("max"), RELEASE_GIL)
        .def("log", &at::Tensor::log, RELEASE_GIL)
        .def("exp", &at::Tensor::exp, RELEASE_GIL)
        .def("pow", &at::Tensor::pow, py::arg("exponent"), RELEASE_GIL)
        .def("sqrt", &at::Tensor::sqrt, RELEASE_GIL)



        /*** Part V: Matrix Multiplication ***/
        .def("matmul", &at::matmul, py::arg("other"), RELEASE_GIL, "Matrix multiplication of two tensors")
        .def("__matmul__", [](const at::Tensor &a, const at::Tensor &b) {
            return a ^ b;
        }, RELEASE_GIL)


        /*** Part VI: Reduction and Normalization Operations ***/
        .def("sum", &at::Tensor::sum, py::arg("dim"), py::arg("keepdims") = false, RELEASE_GIL, "Sum over a dimension")
        .def("max", &at::Tensor::max, py::arg("dim"), py::arg("keepdims") = false, RELEASE_GIL, "Get the maximum value and its index over a dimension")
        .def("softmax", &at::Tensor::softmax, py::arg("dim"), RELEASE_GIL, "Compute the softmax over a dimension")



        /*** Part VII: Shape Manipulation ***/
        .def("reshape", &tensor_reshape_wrapper, py::kw_only(), py::arg("copy") = false,
             "Reshape the tensor to a new shape, optionally copying data")
        .def("view", &tensor_view_wrapper,
             "Return a view of the tensor with a new shape")
        .def("transpose", &at::Tensor::transpose, py::arg("dim0"), py::arg("dim1"), RELEASE_GIL,
         "Transpose the tensor along two dimensions")
        .def("split", [](const at::Tensor &self, int dim, int split_size) {
            // 分割 tensor
            return self.split(dim, split_size);
        }, py::arg("dim"), py::arg("split_size"), RELEASE_GIL, "Split the tensor into chunks along a dimension")
        .def("split", [](const at::Tensor &self, int dim, const std::vector<int> &split_sections) {
            // 分割 tensor
            return self.split(dim, split_sections);
        }, py::arg("dim"), py::arg("split_sections"), RELEASE_GIL, "Split the tensor into sections along a dimension")
        .def_static("stack", [](const std::vector<at::Tensor> &tensors, int dim = 0) {
            // 堆叠 tensor
            return at::Tensor().stack(tensors, dim);
        }, py::arg("tensors"), py::arg("dim") = 0, RELEASE_GIL, "Stack a list of tensors along a new dimension")
        .def_static("cat", [](const std::vector<at::Tensor> &tensors, int dim = 0) {
            // 拼接 tensor
            return at::Tensor().cat(tensors, dim);
        }, py::arg("tensors"), py::arg("dim") = 0, RELEASE_GIL, "Concatenate a list of tensors along a dimension")
        .def_static("broadcast", [](const at::Tensor &lhs, const at::Tensor &rhs) {
            // 广播两个 tensor
            return at::Tensor().broadcast(lhs, rhs);
        }, py::arg("lhs"), py::arg("rhs"), RELEASE_GIL, "Broadcast two tensors to a common shape")
        .def_static("broadcast", [](const std::vector<at::Tensor> &tensors) {
            // 广播多个 tensor
            return at::Tensor().broadcast(tensors);
        }, py::arg("tensors"), RELEASE_GIL, "Broadcast a list of tensors to a common shape")
        // 增加.T属性
        .def_property_readonly("T", [](const at::Tensor &self) {
            // 通常 2D tensor 的 .T 是 swap 0,1 轴；更高维可按需扩展
            return self.transpose(0, 1);
        }, "Matrix transpose (swap axes 0 and 1)")
        .def_static("ones", [](std::vector<int> shape){
            return at::ones(shape);
        }, RELEASE_GIL)
        .def_static("ones_like", [](const at::Tensor &self) {
            return at::ones_like(self);
        }, RELEASE_GIL, "Create a tensor of ones with the same shape and type as another tensor")
        .def_static("zeros", [](std::vector<int> shape){
            return at::zeros(shape);
        }, RELEASE_GIL)
        .def_static("zeros_like", [](const at::Tensor &self) {
            return at::zeros_like(self);
        }, RELEASE_GIL, "Create a tensor of zeros with the same shape and type as another tensor")
        .def_static("empty", [](std::vector<int> shape){
            return at::empty(shape);
        }, RELEASE_GIL, "Create an empty tensor with the specified shape and uninitialized data")
        .def_static("empty_like", [](const at::Tensor &self) {
            return at::empty_like(self);
        }, RELEASE_GIL, "Create an empty tensor with the same shape and type as another tensor")
        .def_static("randn", [](std::vector<int> shape){
            return at::randn(shape);
        }, RELEASE_GIL, "Create a tensor with random values from a normal distribution")
        .def_static("randn_like", [](const at::Tensor &self) {
            return at::randn_like(self);
        }, RELEASE_GIL, "Create a tensor with random values from a normal distribution with the same shape and type as another tensor")

        /* week 3 adds on*/

        .def("mean", &at::Tensor::mean, py::arg("dim"), py::arg("keepdims") = false, RELEASE_GIL, "Calculate the mean along a dimension")
        .def("var", &at::Tensor::var, py::arg("dim"), py::arg("keepdims") = false, py::arg("unbiased") = true, RELEASE_GIL, "Calculate the variance along a dimension")
        .def(
            "unfold2d",
            &at::Tensor::unfold2d,
            py::arg("kernel_height"),
            py::arg("kernel_width"),
            py::arg("padding_top"),
            py::arg("padding_left"),
            py::arg("output_height"),
            py::arg("output_width"),
            RELEASE_GIL,
            "Extract NCHW image patches into a column tensor"
        )
        .def(
            "fold2d",
            &at::Tensor::fold2d,
            py::arg("output_height"),
            py::arg("output_width"),
            py::arg("kernel_height"),
            py::arg("kernel_width"),
            py::arg("padding_top"),
            py::arg("padding_left"),
            RELEASE_GIL,
            "Overlap-add a column tensor into an NCHW tensor"
        )
        ;

    /*** Part II: utils, clone, make contiguous and copy_ ***/
#ifdef LT_WITH_CUDA
    bind_cuda(m);
#else
    m.def("cuda_device_count", [] { return 0; });
#endif
    py::enum_<at::IndexMode>(m, "IndexMode")
        .value("Gather", at::IndexMode::Gather)
        .value("Embedding", at::IndexMode::Embedding);
    m.def("indexed_read", &at::indexed_read, RELEASE_GIL);
    m.def("indexed_backward", &at::indexed_backward, RELEASE_GIL);
    m.def("numel", [](at::Tensor& self) {
        return self.numel();
    }, py::arg("self"), "Calculate the number of elements in a tensor given its shape");

    /*** Part IV: Element-wise Binary and Unary Operators ***/
    // __eq__ & __ne__
    m.def("__eq__", [](const at::Tensor &a, const at::Tensor &b) {
        return a == b;
    }, py::arg("a"), py::arg("b"), RELEASE_GIL, "Element-wise equality comparison");
    m.def("__eq__", [](const at::Tensor &a, at::dtype b) {
        return a == at::Tensor(b);
    }, py::arg("a"), py::arg("b"), RELEASE_GIL, "Element-wise equality comparison with scalar");
    m.def("__eq__", [](at::dtype a, const at::Tensor &b) {
        return at::Tensor(a) == b;
    }, py::arg("a"), py::arg("b"), RELEASE_GIL, "Element-wise equality comparison with scalar");
    m.def("__ne__", [](const at::Tensor &a, const at::Tensor &b) {
        return a != b;
    }, py::arg("a"), py::arg("b"), RELEASE_GIL, "Element-wise inequality comparison");
    m.def("__ne__", [](const at::Tensor &a, at::dtype b) {
        return a != at::Tensor(b);
    }, py::arg("a"), py::arg("b"), RELEASE_GIL, "Element-wise inequality comparison with scalar");
    m.def("__ne__", [](at::dtype a, const at::Tensor &b) {
        return at::Tensor(a) != b;
    }, py::arg("a"), py::arg("b"), RELEASE_GIL, "Element-wise inequality comparison with scalar");

    // __lt__ & __le__
    m.def("__lt__", [](const at::Tensor &a, const at::Tensor &b) {
        return a < b;
    }, py::arg("a"), py::arg("b"), RELEASE_GIL, "Element-wise less than comparison");
    m.def("__lt__", [](const at::Tensor &a, at::dtype b) {
        return a < at::Tensor(b);
    }, py::arg("a"), py::arg("b"), RELEASE_GIL, "Element-wise less than comparison with scalar");
    m.def("__lt__", [](at::dtype a, const at::Tensor &b) {
        return at::Tensor(a) < b;
    }, py::arg("a"), py::arg("b"), RELEASE_GIL, "Element-wise less than comparison with scalar");
    m.def("__le__", [](const at::Tensor &a, const at::Tensor &b) {
        return a <= b;
    }, py::arg("a"), py::arg("b"), RELEASE_GIL, "Element-wise less than or equal to comparison");
    m.def("__le__", [](const at::Tensor &a, at::dtype b) {
        return a <= at::Tensor(b);
    }, py::arg("a"), py::arg("b"), RELEASE_GIL, "Element-wise less than or equal to comparison with scalar");
    m.def("__le__", [](at::dtype a, const at::Tensor &b) {
        return at::Tensor(a) <= b;
    }, py::arg("a"), py::arg("b"), RELEASE_GIL, "Element-wise less than or equal to comparison with scalar");

    // __gt__ & __ge__
    m.def("__gt__", [](const at::Tensor &a, const at::Tensor &b) { 
        return a > b;
    }, py::arg("a"), py::arg("b"), RELEASE_GIL, "Element-wise greater than comparison");
    m.def("__gt__", [](const at::Tensor &a, at::dtype b) {
        return a > at::Tensor(b);
    }, py::arg("a"), py::arg("b"), RELEASE_GIL, "Element-wise greater than comparison with scalar");
    m.def("__gt__", [](at::dtype a, const at::Tensor &b) {
        return at::Tensor(a) > b;
    }, py::arg("a"), py::arg("b"), RELEASE_GIL, "Element-wise greater than comparison with scalar");
    m.def("__ge__", [](const at::Tensor &a, const at::Tensor &b) {
        return a >= b;
    }, py::arg("a"), py::arg("b"), RELEASE_GIL, "Element-wise greater than or equal to comparison");
    m.def("__ge__", [](const at::Tensor &a, at::dtype b) {
        return a >= at::Tensor(b);
    }, py::arg("a"), py::arg("b"), RELEASE_GIL, "Element-wise greater than or equal to comparison with scalar");
    m.def("__ge__", [](at::dtype a, const at::Tensor &b) {
        return at::Tensor(a) >= b;
    }, py::arg("a"), py::arg("b"), RELEASE_GIL, "Element-wise greater than or equal to comparison with scalar");


    m.def("sign", [](const at::Tensor& t) {
        return t.sign();
    }, RELEASE_GIL);
    m.def("sin", [](const at::Tensor& t) {
        return t.sin();
    }, RELEASE_GIL);
    m.def("cos", [](const at::Tensor& t) {
        return t.cos();
    }, RELEASE_GIL);
    m.def("tanh", [](const at::Tensor& t) {
        return t.tanh();
    }, RELEASE_GIL);
    m.def("clamp", [](const at::Tensor& t, const at::dtype& min, const at::dtype& max) {
        return t.clamp(min, max);
    }, py::arg("t"), py::arg("min"), py::arg("max"), RELEASE_GIL);
    m.def("log", [](const at::Tensor& t) {
        return t.log();
    }, py::arg("t"), RELEASE_GIL);
    m.def("exp", [](const at::Tensor& t) {
        return t.exp();
    }, RELEASE_GIL);
    m.def("pow", [](const at::Tensor& t, at::dtype exponent) {
        return t.pow(exponent);
    }, py::arg("t"), py::arg("exponent"), RELEASE_GIL);
    m.def("sqrt", [](const at::Tensor& t) {
        return t.sqrt();
    }, RELEASE_GIL);

    /*** Part VI: Reduction and Normalization Operations ***/
    m.def("dot", [](const at::Tensor &a, const at::Tensor &b) {
        return a ^ b;
    }, py::arg("a"), py::arg("b"), RELEASE_GIL, "Dot product of two tensors");
    m.def("sum", &at::Tensor::sum, py::arg("t"), py::arg("dim"), py::arg("keepdims") = false, RELEASE_GIL, "Sum over a dimension");
    m.def("max", &at::Tensor::max, py::arg("t"), py::arg("dim"), py::arg("keepdims") = false, RELEASE_GIL, "Get the maximum value and its index over a dimension");
    m.def("softmax", &at::Tensor::softmax, py::arg("t"), py::arg("dim"), RELEASE_GIL, "Compute the softmax over a dimension");

    /*** Part VII: Shape Manipulation ***/
    m.def("permute", &at::Tensor::permute, py::arg("t"), py::arg("dims"), RELEASE_GIL, "Permute the dimensions of the tensor");
    m.def("transpose", &at::Tensor::transpose, py::arg("t"), py::arg("dim0"), py::arg("dim1"), RELEASE_GIL, "Transpose the tensor along two dimensions");
    m.def("narrow", &at::Tensor::narrow, py::arg("t"), py::arg("dim"), py::arg("start"), py::arg("length"), py::arg("copy") = false, RELEASE_GIL, "Narrow the tensor along a dimension");
    m.def("chunk", &at::Tensor::chunk, py::arg("t"), py::arg("chunks"), py::arg("dim"), RELEASE_GIL, "Split the tensor into chunks along a dimension");
    m.def("split", [](const at::Tensor &self, int split_size, int dim = 0) {
        return self.split(dim, split_size);
    }, py::arg("t"), py::arg("split_size"), py::arg("dim") = 0, RELEASE_GIL, "Split the tensor into chunks of a given size along a dimension");
    m.def("split", [](const at::Tensor &self, const shape_t &split_sizes, int dim = 0) {
        return self.split(dim, split_sizes);
    }, py::arg("t"), py::arg("split_sizes"), py::arg("dim") = 0, RELEASE_GIL, "Split the tensor into chunks of specified sizes along a dimension");
    m.def("stack", [](const std::vector<at::Tensor> &tensors, int dim = 0) {
        return at::Tensor().stack(tensors, dim);
    }, py::arg("tensors"), py::arg("dim") = 0, RELEASE_GIL, "Stack a list of tensors along a new dimension");
    m.def("cat", [](const std::vector<at::Tensor> &tensors, int dim = 0) {
        return at::Tensor().cat(tensors, dim);
    }, py::arg("tensors"), py::arg("dim") = 0, RELEASE_GIL, "Concatenate a list of tensors along a dimension");
    m.def("squeeze", [](const at::Tensor &self, int dim = -1) {
        return self.squeeze(dim);
    }, py::arg("t"), py::arg("dim"), RELEASE_GIL, "Remove a dimension of size 1 from the tensor");
    m.def("unsqueeze", [](const at::Tensor &self, int dim = 0) {
        return self.unsqueeze(dim);
    }, py::arg("t"), py::arg("dim"), RELEASE_GIL, "Add a dimension of size 1 to the tensor");
    m.def("broadcast_to", [](const at::Tensor &self, const shape_t &shape) {
        return self.broadcast_to(shape);
    }, py::arg("t"), py::arg("shape"), RELEASE_GIL, "Broadcast the tensor to a new shape");
    m.def("broadcast_tensors", [](const at::Tensor &lhs, const at::Tensor &rhs) {
        return at::Tensor().broadcast(lhs, rhs);
    }, py::arg("lhs"), py::arg("rhs"), RELEASE_GIL, "Broadcast two tensors to a common shape");
    m.def("broadcast_tensors", [](const std::vector<at::Tensor> &tensors) {
        return at::Tensor().broadcast(tensors);
    }, py::arg("tensors"), RELEASE_GIL, "Broadcast a list of tensors to a common shape");
    

    /*** Part VIII: Other Helper Constuctors: ***/
    m.def("to_singleton_tensor", [](const at::dtype &value, int dim) {
        return at::to_singleton_tensor(value, dim);
    }, py::arg("value"), py::arg("dim"), "Create a singleton tensor with a single value and specified dimension");
    m.def("ones", [](const shape_t &shape) {
        return at::ones(shape);
    }, py::arg("shape"), RELEASE_GIL);
    m.def("ones_like", [](const at::Tensor &self) {
        return at::ones_like(self);
    }, py::arg("self"), RELEASE_GIL, "Create a tensor of ones with the same shape and type as another tensor");
    m.def("zeros", [](const shape_t &shape) {
        return at::zeros(shape);
    }, py::arg("shape"), RELEASE_GIL);
    m.def("zeros_like", [](const at::Tensor &self) {
        return at::zeros_like(self);
    }, py::arg("self"), RELEASE_GIL, "Create a tensor of zeros with the same shape and type as another tensor");
    m.def("randn", [](const shape_t &shape) {
        return at::randn(shape);
    }, py::arg("shape"), RELEASE_GIL);
    m.def("randn_like", [](const at::Tensor &self) {
        return at::randn_like(self);
    }, py::arg("self"), RELEASE_GIL, "Create a tensor of random values with the same shape and type as another tensor");
    m.def("empty", [](const shape_t &shape) {
        return at::empty(shape);
    }, py::arg("shape"), RELEASE_GIL, "Create an empty tensor with the specified shape");
    m.def("empty_like", [](const at::Tensor &self) {
        return at::empty_like(self);
    }, py::arg("self"), RELEASE_GIL, "Create an empty tensor with the same shape and type as another tensor");
    m.def("arange", [](at::dtype start, at::dtype end, int step = 1) {
        return at::arange(start, end, step);
    }, py::arg("start"), py::arg("end"), py::arg("step") = 1, RELEASE_GIL, "Create a tensor with a range of values from start to end with a specified step");
    m.def("range", [](at::dtype start, at::dtype end, int step = 1) {
        return at::range(start, end, step);
    }, py::arg("start"), py::arg("end"), py::arg("step") = 1, RELEASE_GIL, "Create a tensor with a range of values from start to end with a specified step");
    m.def("linspace", [](at::dtype start, at::dtype end, int num_steps) {
        return at::linspace(start, end, num_steps);
    }, py::arg("start"), py::arg("end"), py::arg("num_steps"), RELEASE_GIL, "Create a tensor with linearly spaced values from start to end with a specified number of steps");
}

/* Utils */

// 递归解析嵌套列表的工具函数
void parse_nested_list(const py::handle& obj, std::vector<at::dtype>& data, shape_t& shape, int depth = 0) {
    if (py::isinstance<py::list>(obj)) {
        py::list list = py::cast<py::list>(obj);
        if (list.empty()) {
            throw std::runtime_error("Empty lists are not supported for tensor initialization.");
        }

        // Only add a new dimension if we're going deeper than before
        if (static_cast<size_t>(depth) >= shape.size()) {
            shape.push_back(list.size());
        } else if (list.size() != static_cast<size_t>(shape[depth])) {
            throw std::runtime_error("Inconsistent list lengths in nested lists.");
        }

        // Recursively process each item
        for (const auto& item : list) {
            parse_nested_list(item, data, shape, depth + 1);
        }
    } else {
        // Leaf node: add the scalar value
        data.push_back(py::cast<at::dtype>(obj));
    }
}

// Integer indices drop an axis. Positive-step slices change metadata only.
// Legacy lists of integers and (start, stop) slice pairs remain supported.
Tensor indexed_view(const Tensor& self, py::object index) {
    py::tuple items = py::isinstance<py::tuple>(index) || py::isinstance<py::list>(index)
                      ? py::tuple(index) : py::make_tuple(index);
    if (items.size() > size_t(self.dim())) throw std::runtime_error("Too many indices");
    if (items.empty()) return self;
    shape_t shape;
    stride_t stride;
    int64_t offset = self.get_offset();
    for (int d = 0; d < self.dim(); ++d) {
        const int size = self.size(d), step_in = self.get_stride()[d];
        if (size_t(d) >= items.size()) {
            shape.push_back(size);
            stride.push_back(step_in);
            continue;
        }
        auto key = items[d];
        if (py::isinstance<py::int_>(key)) {
            auto pos = key.cast<int64_t>();
            if (pos < 0) pos += size;
            if (pos < 0 || pos >= size) throw std::runtime_error("Index out of range");
            offset += pos * step_in;
            continue;
        }
        py::slice slice;
        if (py::isinstance<py::slice>(key)) {
            slice = key.cast<py::slice>();
        } else if (py::isinstance<py::tuple>(key) && py::len(key) == 2) {
            auto bounds = key.cast<py::tuple>();
            slice = py::slice(bounds[0], bounds[1], py::none());
        } else {
            throw py::type_error("Expected an integer or slice");
        }
        py::ssize_t start, stop, step, length;
        if (!slice.compute(size, &start, &stop, &step, &length)) throw py::error_already_set();
        if (step <= 0) throw py::value_error("Slice step must be positive");
        if (step_in && step > INT_MAX / step_in) throw std::overflow_error("Slice stride overflow");
        shape.push_back(static_cast<int>(length));
        stride.push_back(static_cast<int>(step * step_in));
        offset += start * step_in;
    }
    if (offset > INT_MAX) throw std::overflow_error("Slice offset overflow");
    return Tensor(shape, stride, static_cast<int>(offset), self.get_storage());
}

Tensor tensor_reshape_wrapper(const Tensor &self, py::args args, bool copy = false) {
    // std::cout<<"Reshaping tensor"<<std::endl;
    std::vector<int> shape;
    if (args.size() == 1 && py::isinstance<py::sequence>(args[0])) {
        shape = args[0].cast<std::vector<int>>();
    } else {
        for (auto item : args) {
            shape.push_back(item.cast<int>());
        }
    }
    return self.reshape(shape, copy);
}

Tensor tensor_view_wrapper(const Tensor &self, py::args args) {
    std::vector<int> shape;
    if (args.size() == 1 && py::isinstance<py::sequence>(args[0])) {
        shape = args[0].cast<std::vector<int>>();
    } else {
        for (auto item : args) {
            shape.push_back(item.cast<int>());
        }
    }
    return self.view(shape);
}

py::object to_list(const Tensor& t, int d, size_t offset) {
    if (d == t.dim()) return scalar(t, offset);
    py::list result(t.size(d));
    for (int i = 0; i < t.size(d); ++i)
        result[i] = to_list(t, d + 1, offset + i*t.get_stride()[d]);
    return result;
}

py::object tensor_to_list(const Tensor& t) {
    if (!t.dim() && !t.numel()) return py::list();
    return to_list(t, 0, t.get_offset());
}
