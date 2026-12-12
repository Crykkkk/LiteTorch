#include "autograd.h"
#ifdef LT_WITH_CUDA
#include "cuda/graph.h"
#endif
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <chrono>
#include <numeric>
#include <unordered_map>

namespace py = pybind11;
namespace {
using namespace at;
using namespace at::autograd;
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

struct Node;
struct Edge {
    py::object target;
    Node* native = nullptr;
    size_t slot = 0;
    bool leaf = false;
};

struct Node {
    Rule rule;
    std::string name;
    std::vector<Edge> edges;
    std::optional<Input> output;
    bool released = false;
    int readers = 0;
    bool consuming = false;

    Node(Op op, std::string label) : rule(op), name(std::move(label)) {}

    ~Node() {
        // A decref can synchronously destroy the upstream node. Move edges
        // into the outermost destructor's work list to bound C++ stack use
        // even when a very long retained graph loses its last Python root.
        if (edges.empty()) return;
        static thread_local std::vector<Edge>* pending = nullptr;
        if (pending) {
            for (auto& edge : edges)
                if (edge.target) pending->push_back(std::move(edge));
            return;
        }
        std::vector<Edge> work = std::move(edges);
        pending = &work;
        while (!work.empty()) {
            auto target = std::move(work.back().target);
            work.pop_back();
            // target is decref'd only after pop_back has finished.
        }
        pending = nullptr;
    }
};

Edge gradient_edge(py::handle tensor) {
    if (!tensor.attr("requires_grad").cast<bool>()) return {};
    py::object fn = tensor.attr("grad_fn");
    if (fn.is_none()) return {py::reinterpret_borrow<py::object>(tensor), nullptr, 0, true};
    Node* ptr = py::isinstance<Node>(fn) ? fn.cast<Node*>() : nullptr;
    return {fn, ptr, tensor.attr("output_nr").cast<size_t>(), false};
}

const Tensor& impl(py::handle obj) {
    return obj.attr("_impl").cast<const Tensor&>();
}

void set_dims(Rule& rule, py::handle value, int rank) {
    if (value.is_none()) {
        rule.dims.resize(rank);
        std::iota(rule.dims.begin(), rule.dims.end(), 0);
    } else if (py::isinstance<py::int_>(value)) {
        rule.dims = {value.cast<int>()};
    } else {
        rule.dims = value.cast<shape_t>();
    }
    for (auto& dim : rule.dims) {
        if (dim < 0) dim += rank;
        if (dim < 0 || dim >= rank) throw py::value_error("Reduction dimension out of range");
    }
    std::sort(rule.dims.begin(), rule.dims.end());
    if (std::adjacent_find(rule.dims.begin(), rule.dims.end()) != rule.dims.end())
        throw py::value_error("Duplicate reduction dimension");
}

py::tuple apply_native(const std::string& name, const py::tuple& args) {
    static const std::unordered_map<std::string, Op> ops = {
        {"Add",Op::Add}, {"Sub",Op::Sub}, {"Mul",Op::Mul}, {"Div",Op::Div},
        {"MatMul",Op::MatMul}, {"Linear",Op::Linear}, {"Neg",Op::Neg}, {"Tanh",Op::Tanh},
        {"Exp",Op::Exp}, {"Log",Op::Log}, {"Sqrt",Op::Sqrt}, {"Pow",Op::Pow},
        {"Transpose",Op::Transpose}, {"Reshape",Op::Reshape}, {"View",Op::View},
        {"Contiguous",Op::Contiguous}, {"Clone",Op::Clone}, {"BroadcastTo",Op::BroadcastTo},
        {"Squeeze",Op::Squeeze}, {"Unsqueeze",Op::Unsqueeze}, {"Sum",Op::Sum},
        {"Mean",Op::Mean}, {"Softmax",Op::Softmax}, {"IndexedRead",Op::IndexedRead},
        {"Cast",Op::Cast}, {"LayerNorm",Op::LayerNorm}, {"GELU",Op::GELU}
    };
    const auto op = ops.at(name);
    size_t arity = 1;
    switch (op) {
        case Op::Add: case Op::Sub: case Op::Mul: case Op::Div: case Op::MatMul:
        case Op::Pow: case Op::Squeeze: case Op::Unsqueeze: case Op::View:
        case Op::BroadcastTo: case Op::Reshape: case Op::Softmax: arity = 2; break;
        case Op::Linear: case Op::Transpose: case Op::Sum: case Op::Mean: arity = 3; break;
        case Op::IndexedRead: case Op::Cast: arity = 4; break;
        case Op::LayerNorm: arity = 5; break;
        default: break;
    }
    if (args.size() != arity) throw py::type_error("Invalid argument count for " + name);
    auto node = std::make_unique<Node>(op, name);
    auto& rule = node->rule;
    std::vector<Tensor> values;
    auto input = [&](size_t i) {
        py::object obj = args[i];
        values.push_back(impl(obj));
        node->edges.push_back(gradient_edge(obj));
        rule.inputs.emplace_back(values.back(), bool(node->edges.back().target));
    };
    input(0);
    switch (rule.op) {
        case Op::Linear: input(1); input(2); break;
        case Op::MatMul:
        case Op::Add:
        case Op::Sub:
        case Op::Mul:
        case Op::Div: input(1); break;
        case Op::IndexedRead:
            values.push_back(args[1].cast<Tensor>());
            rule.dims = {args[2].cast<int>()};
            rule.mode = args[3].cast<IndexMode>();
            break;
        case Op::Cast:
            rule.device = parse_device(args[1].cast<std::string>());
            rule.dtype = parse_type(args[2].cast<std::string>());
            rule.non_blocking = args[3].cast<bool>();
            break;
        case Op::Softmax:
        case Op::Sum:
        case Op::Mean:
            set_dims(rule, args[1], values[0].dim());
            if (rule.op != Op::Sum && rule.dims.size() != 1)
                throw py::type_error("Expected one reduction dimension");
            if (rule.op != Op::Softmax) rule.keepdims = args[2].cast<bool>();
            break;
        case Op::Pow: rule.scalar = args[1].cast<float>(); break;
        case Op::Transpose: rule.dims = {args[1].cast<int>(), args[2].cast<int>()}; break;
        case Op::Squeeze:
        case Op::Unsqueeze: rule.dims = {args[1].cast<int>()}; break;
        case Op::View:
        case Op::Reshape:
        case Op::BroadcastTo: rule.dims = args[1].cast<shape_t>(); break;
        case Op::LayerNorm:
            if (!args[1].is_none()) { input(1); input(2); }
            rule.dims = {args[3].cast<int>()};
            rule.scalar = args[4].cast<float>();
            break;
        default: break;
    }
    Tensor result;
    {
        py::gil_scoped_release release;
        result = rule.forward(values);
    }
    node->output.emplace(result, false);
    return py::make_tuple(result, std::move(node));
}

struct Link {
    size_t id;
    size_t slot;
};
constexpr size_t unused = size_t(-1);

struct Task {
    py::object owner;
    Node* native;
    bool leaf;
    size_t pending = 0;
    Grads inputs;
    std::vector<Link> links;

    explicit Task(const Edge& edge) : owner(edge.target), native(edge.native), leaf(edge.leaf) {}
};

// All mutable dependency counts and gradient buffers belong to this invocation.
// Retained graphs can be traversed concurrently. A consuming traversal needs
// exclusive ownership of the nodes whose saved activations it releases.
class GraphTask {
    std::unordered_map<PyObject*, size_t> ids;
    std::vector<Task> tasks;
    std::vector<size_t> ready;
    std::vector<Node*> leases;
    // Access is serialized by the GIL. The corresponding tasks keep these
    // Python objects alive until the last lease has been dropped.
    inline static std::unordered_map<PyObject*, int> callbacks;
    std::vector<PyObject*> python_leases;
    py::object tensor_type;
    py::object accumulator;
    bool retain;
    bool profiling;
    size_t additions = 0;
    size_t reused = 0;
    size_t indexed_accumulations = 0;

    Link intern(const Edge& e) {
        if (!e.target) return {unused, 0};
        auto [it, fresh] = ids.try_emplace(e.target.ptr(), tasks.size());
        if (fresh) {
            tasks.emplace_back(e);
            if (e.native) {
                auto& n = *e.native;
                if (n.released) throw std::runtime_error("Backward graph already released");
                if (n.consuming || (!retain && n.readers))
                    throw std::runtime_error("Cannot release a graph during another backward");
                n.rule.validate(n.name);
                leases.push_back(&n);
                ++n.readers;
                n.consuming = !retain;
            } else if (!e.leaf) {
                if (py::getattr(e.target, "_released", py::bool_(false)).cast<bool>())
                    throw std::runtime_error("Backward graph already released");
                auto* key = e.target.ptr();
                auto& readers = callbacks[key];
                if (readers < 0 || (!retain && readers))
                    throw std::runtime_error("Cannot release a graph during another backward");
                python_leases.push_back(key);
                readers = retain ? readers + 1 : -1;
            }
        }
        auto& t = tasks[it->second];
        if (t.inputs.size() <= e.slot) t.inputs.resize(e.slot + 1);
        ++t.pending;
        return {it->second, e.slot};
    }

    Edge python_edge(py::handle obj) {
        py::object fn = obj.attr("node");
        if (fn.is_none()) return {};
        if (py::isinstance(fn, accumulator)) return {fn.attr("input_tensor"), nullptr, 0, true};
        Node* n = py::isinstance<Node>(fn) ? fn.cast<Node*>() : nullptr;
        return {fn, n, obj.attr("input_nr").cast<size_t>(), false};
    }

    void expand() {
        // intern() can reallocate tasks. Keep only indices across calls.
        for (size_t i = 0; i < tasks.size(); ++i) {
            if (tasks[i].leaf) continue;
            std::vector<Link> links;
            if (Node* node = tasks[i].native) {
                links.reserve(node->edges.size());
                for (const auto& edge : node->edges) links.push_back(intern(edge));
            } else {
                py::object edges = tasks[i].owner.attr("next_edges");
                for (auto edge : edges) links.push_back(intern(python_edge(edge)));
            }
            tasks[i].links = std::move(links);
        }
    }

    void submit(Link link, const Grad& grad) {
        if (link.id == unused) return;
        auto& task = tasks[link.id];
        if (grad) {
            if (task.native) {
                const auto& expected = *task.native->output;
                if (grad->get_shape() != expected.shape || grad->device() != expected.device ||
                    grad->type() != expected.dtype)
                    throw py::value_error("Gradient mismatch for " + task.native->name + " output");
            }
            auto& dst = task.inputs[link.slot];
            if (!dst) dst = grad;
            else {
                if (dst->get_shape() != grad->get_shape() || dst->device() != grad->device())
                    throw py::value_error("Cannot accumulate gradients with different shapes or devices");
                ++additions;
                // Never mutate a root seed, aliased view or a gradient delivered
                // to two branches. Own the destination before accumulating.
                if (dst->get_storage().unique() && dst->is_contiguous() &&
                    dst->type() == grad->type()) {
                    dst->add_(*grad, 1.f);
                    ++reused;
                } else dst = *dst + *grad;
            }
        }
        if (--task.pending == 0) ready.push_back(link.id);
    }

    py::object wrap(const Tensor& tensor) {
        return tensor_type(py::cast(tensor, py::return_value_policy::copy), false);
    }

    Grads call_python(Task& task) {
        py::tuple args(task.inputs.size());
        for (size_t i = 0; i < task.inputs.size(); ++i)
            args[i] = task.inputs[i] ? wrap(*task.inputs[i]) : py::none();
        auto values = task.owner.attr("_run_backward")(args);
        Grads result;
        for (auto v : values)
            result.push_back(v.is_none() ? Grad{} : Grad(impl(v)));
        return result;
    }

    void commit_leaves() {
        // Computation and Python callbacks have all succeeded. Publish leaf
        // gradients under the GIL, so a failed callback cannot leak half a step.
        std::vector<std::pair<py::object, py::object>> updates;
        for (auto& t : tasks) {
            if (!t.leaf || !t.inputs[0] || !t.owner.attr("requires_grad").cast<bool>()) continue;
            const auto& g = *t.inputs[0];
            const auto& x = impl(t.owner);
            if (g.get_shape() != x.get_shape() || g.device() != x.device())
                throw py::value_error("Leaf gradient shape or device mismatch");
            bool deferred = false, recycled = false;
#ifdef LT_WITH_CUDA
            deferred = at::cuda::deferred_cast(x);
            recycled = deferred && at::cuda::recycled_buffer(g);
#endif
            Tensor value = deferred ? g : g.cast(x.type());
            auto old = t.owner.attr("grad");
            if (!old.is_none()) value = impl(old) + value;
            else if (!recycled && (!value.is_contiguous() || !value.get_storage().unique())) {
                // Drop the task's reference before testing exclusive ownership.
                t.inputs.clear();
                if (!value.is_contiguous() || !value.get_storage().unique()) value = value.clone();
            }
            updates.emplace_back(t.owner, wrap(value));
        }
        for (auto& [leaf, value] : updates) leaf.attr("grad") = value;
    }

 public:
    GraphTask(py::object tensor, py::object accumulate, bool retain, bool profile)
        : tensor_type(tensor), accumulator(accumulate), retain(retain), profiling(profile) {}

    ~GraphTask() {
        for (auto* key : python_leases) {
            auto it = callbacks.find(key);
            if (!retain || --it->second == 0) callbacks.erase(it);
        }
        for (auto* node : leases) {
            --node->readers;
            if (!retain) node->consuming = false;
        }
    }

    py::dict run(const py::tuple& tensors, const py::tuple& grads) {
        const auto start = Clock::now();
        std::vector<Link> roots;
        for (auto x : tensors) roots.push_back(intern(gradient_edge(x)));
        if (tasks.empty()) throw py::value_error("roots is empty");
        expand();
        for (size_t i = 0; i < roots.size(); ++i) submit(roots[i], impl(grads[i]));
        const double setup = elapsed(start);
        py::list events;
        for (size_t pos = 0; pos < ready.size(); ++pos) {
            const size_t id = ready[pos];
            Task& task = tasks[id];
            if (task.leaf) continue;
            auto* node = task.native;
            const auto begin = profiling ? Clock::now() : Clock::time_point{};
            const bool active = std::any_of(task.inputs.begin(), task.inputs.end(),
                                           [](const Grad& g) { return g.has_value(); });
            size_t saved_bytes = 0;
            if (profiling && node) {
                for (const auto& value : node->rule.saved)
                    saved_bytes += value.tensor.numel() * element_size(value.tensor.type());
            }
            Grads result;
            if (active && node) {
#ifdef LT_WITH_CUDA
                if (node->rule.op == Op::Cast && task.links[0].id != unused &&
                    at::cuda::recording_stream(task.inputs.front()->device())) {
                    auto& dst = tasks[task.links[0].id];
                    if (dst.leaf && dst.pending == 1 && !dst.inputs[0]) {
                        auto fused = at::cuda::capture_cast_update(impl(dst.owner), *task.inputs.front());
                        if (fused) result.emplace_back(std::move(fused));
                    }
                }
#endif
                py::gil_scoped_release release;
                node->rule.validate(node->name);
                bool accumulated = false;
                if (node->rule.op == Op::IndexedRead && task.links[0].id != unused) {
                    const auto link = task.links[0];
                    auto& slot = tasks[link.id].inputs[link.slot];
                    if (slot) accumulated = node->rule.add_embedding_grad(*task.inputs.front(), *slot);
                }
                if (accumulated) {
                    // The ordinary empty submission below still retires this dependency.
                    ++indexed_accumulations;
                    ++additions;
                    ++reused;
                } else if (result.empty()) result = node->rule.backward(*task.inputs.front());
            } else if (active) {
                result = call_python(task);
            }
            if (!retain) {
                if (node) {
                    node->rule.saved.clear();
                    node->edges.clear();
                    node->released = true;
                } else {
                    task.owner.attr("ctx") = py::none();
                    task.owner.attr("next_edges") = py::list();
                    task.owner.attr("_released") = true;
                }
            }
            task.inputs.clear();
            for (size_t i = 0; i < task.links.size(); ++i) {
                if (i < result.size()) submit(task.links[i], result[i]);
                else submit(task.links[i], {});
            }
            if (profiling) {
                py::dict event;
                event["us"] = elapsed(begin);
                event["id"] = id;
                event["op"] = node ? py::str(node->name) : py::type::of(task.owner).attr("__name__");
                event["native"] = bool(node);
                if (node) {
                    event["saved_bytes"] = saved_bytes;
                    event["shape"] = node->output->shape;
                    event["device"] = node->output->device.name();
                }
                py::list edges;
                for (auto link : task.links) if (link.id != unused) edges.append(link.id);
                event["next"] = edges;
                events.append(event);
            }
        }
        if (ready.size() != tasks.size()) throw std::runtime_error("Cycle in backward graph");
        commit_leaves();
        py::dict stats;
        if (profiling) {
            stats["total_us"] = elapsed(start);
            stats["setup_us"] = setup;
            stats["nodes"] = tasks.size();
            py::list leaves;
            for (size_t i = 0; i < tasks.size(); ++i)
                if (tasks[i].leaf) leaves.append(i);
            stats["leaves"] = leaves;
            stats["additions"] = additions;
            stats["in_place"] = reused;
            stats["indexed_accumulations"] = indexed_accumulations;
            stats["events"] = events;
        }
        return stats;
    }
};
}  // namespace

void bind_autograd(py::module_& m) {
    py::class_<Node>(m, "NativeNode")
        .def_readonly("name", &Node::name)
        .def_readonly("released", &Node::released);
    m.def("autograd_apply", &apply_native);
    m.def("gelu", [](const Tensor& x) { return gelu(x, nullptr); }, py::call_guard<py::gil_scoped_release>());
    m.def("layer_norm", [](const std::vector<Tensor>& args, int width, float eps) {
        if (args.size() != 1 && args.size() != 3) throw std::invalid_argument("Invalid LayerNorm operands");
        return layer_norm(args, width, eps, nullptr);
    }, py::call_guard<py::gil_scoped_release>());
    m.def("linear", &at::autograd::linear, py::call_guard<py::gil_scoped_release>());
    m.def("run_backward", [](py::tuple outputs, py::tuple seeds, py::object tensor, py::object accumulate,
                             bool retain, bool profiling) {
        if (outputs.size() != seeds.size()) throw py::value_error("Expected one gradient per output");
        return GraphTask(tensor, accumulate, retain, profiling).run(outputs, seeds);
    });
}
