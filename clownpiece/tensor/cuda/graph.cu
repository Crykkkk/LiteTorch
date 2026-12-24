#include "graph.h"
#include "common.cuh"
#include "runtime.h"
#include "training.h"
#include <cmath>
#include <map>
#include <unordered_set>

namespace at::cuda {
namespace {

// Pool requests go to the normal stream, where graph launches will run.
// A temporary's last view releases its lease for subsequent nodes on the
// same stream. The executable retains the underlying blocks across replays.
struct Arena final : Allocator {
    struct Slice { size_t size; std::weak_ptr<void> lease; };
    struct Slab {
        std::shared_ptr<void> data;
        size_t size;
        std::map<size_t, Slice> live;
    };
    Allocator& pool;
    std::vector<Slab> blocks;
    size_t bytes = 0, requests = 0;

    explicit Arena(Device d) : pool(allocator_for(d)) {}

    std::shared_ptr<void> allocate(size_t n) override {
        if (!n) return {};
        ++requests;
        n = (n + 255) & ~size_t(255);
        // Best fit over gaps between live views. Adjacent holes coalesce
        // implicitly, so one vocabulary buffer can become many layer gradients.
        Slab* best = nullptr;
        size_t offset = 0, room = SIZE_MAX;
        for (auto& slab : blocks) {
            size_t start = 0;
            auto consider = [&](size_t end) {
                if (end - start >= n && end - start < room) {
                    best = &slab;
                    offset = start;
                    room = end - start;
                }
            };
            for (auto it = slab.live.begin(); it != slab.live.end();) {
                if (it->second.lease.expired()) {
                    it = slab.live.erase(it);
                } else {
                    consider(it->first);
                    start = it->first + it->second.size;
                    ++it;
                }
            }
            consider(slab.size);
            if (room == n) break;
        }
        if (!best) {
            // Grow geometrically, bounded so small models stay small and
            // one-off large buffers cannot inflate all subsequent slabs.
            const size_t chunk = std::clamp(bytes, size_t{2} << 20, size_t{32} << 20);
            const size_t capacity = std::max(n, chunk);
            best = &blocks.emplace_back(Slab{pool.allocate(capacity), capacity, {}});
            bytes += capacity;
        }
        auto* address = static_cast<char*>(best->data.get()) + offset;
        std::shared_ptr<void> lease(address, [keep = best->data](void*) {});
        best->live.emplace(offset, Slice{n, lease});
        return lease;
    }
    MemoryStats stats() override { return pool.stats(); }
    void reset_peak() override { throw std::logic_error("Cannot reset pool during capture"); }
    void clear() override { throw std::logic_error("Cannot trim pool during capture"); }
};

// Live from graph entry to graph exit. The same buffer contains W at
// entry, dW after the last dX reader, and the next rounded W on success.
struct Projection {
    size_t index;
    Tensor buffer;
    std::optional<uint64_t> version;
};

struct Adam {
    std::vector<Tensor> first;
    std::vector<std::optional<Tensor>> second;  // absent for Muon projection weights
    double muon_lr, momentum;
    double lr, beta1, beta2, decay, clip;
    Tensor control;  // loss, global norm, clip factor, two bias corrections
    bool group;
    std::vector<Projection> projections;
    size_t grouped = 0;
};

__global__ void corrections(float* control, float first, float second) {
    control[3] = first;
    control[4] = second;
}

__global__ void clip_factor(const float* loss, const float* squared, double clip, float* control) {
    float norm = sqrtf(*squared);
    control[0] = *loss;
    control[1] = norm;
    control[2] = !isfinite(*loss) || !isfinite(norm) ? -1.f :
                 (clip > 0 && norm > clip ? float(clip / norm) : 1.f);
}

size_t record_update(const Adam& a, const std::vector<Tensor>& weights, const std::vector<Tensor>& outputs) {
    if (a.first.size() != weights.size() || a.second.size() != weights.size() ||
        outputs[0].numel() != 1 || outputs[0].type() != DType::Float32 ||
        outputs[0].device() != weights[0].device())
        throw std::invalid_argument("Invalid AdamW graph operands");
    std::unordered_set<void*> unique;
    std::vector<Tensor> grads;
    std::vector<AdamVector> vectors;
    std::vector<bool> recycle(weights.size());
    for (const auto& slot : a.projections) {
        if (!slot.buffer.get_storage().shares(outputs[slot.index + 1].get_storage()))
            throw std::logic_error("Projection buffer did not become its own gradient");
        recycle[slot.index] = true;
    }
    for (size_t i = 0; i < weights.size(); ++i) {
        const auto& w = weights[i];
        if (!a.second[i] && (w.dim() != 2 || !w.numel()))
            throw std::invalid_argument("Muon requires a nonempty matrix");
        for (const Tensor* t : {&w, &outputs[i + 1], &a.first[i], a.second[i] ? &*a.second[i] : nullptr}) {
            if (!t) continue;
            const bool compact = t == &outputs[i + 1] && t->type() == DType::BFloat16;
            if (t->device() != w.device() || (!compact && t->type() != DType::Float32) || !t->is_contiguous() ||
                t->get_shape() != w.get_shape() || !unique.insert(t->get_storage().raw()).second)
                throw std::invalid_argument("AdamW graph requires distinct dense FP32 tensors");
        }
        grads.push_back(outputs[i + 1]);
        if (a.group && w.dim() == 1 && w.numel() > 0 && w.numel() <= 4096) {
            const auto& g = grads.back();
            bool compact = g.type() == DType::BFloat16;
            const void* data = compact ? static_cast<void*>(ptr<__nv_bfloat16>(g)) : ptr<float>(g);
            vectors.push_back({ptr<float>(w), ptr<float>(a.first[i]), ptr<float>(*a.second[i]),
                               data, unsigned(i), unsigned(w.numel()), 0, compact});
        }
    }
    auto sum = squared_norm(grads, 1.f, &vectors);
    clip_factor<<<1, 1, 0, stream(sum.device())>>>(ptr<float>(outputs[0]), ptr<float>(sum),
                                                 a.clip, ptr<float>(a.control));
    check_launch("AdamW gradient clipping");
    AdamWOptions opt{float(a.beta1), float(a.beta2), float(1 - a.beta1), float(1 - a.beta2),
                     0, 0, 1.e-8f, float(a.lr), 1.f, 1.f};
    adamw_vectors(vectors, opt, a.control);
    size_t next = 0;
    for (size_t i = 0; i < weights.size(); ++i) {
        if (next < vectors.size() && vectors[next].index == i) { ++next; continue; }
        const auto& w = weights[i];
        if (!a.second[i]) {
            muon(w, grads[i], a.first[i], a.control, a.muon_lr, a.momentum, a.decay);
            continue;
        }
        opt.decay = w.dim() >= 2 ? float(1 - a.lr * a.decay) : 1.f;
        adamw(w, grads[i], a.first[i], *a.second[i], opt, &a.control, recycle[i]);
    }
    return vectors.size();
}

struct Recording {
    Device device;
    Arena& arena;
    std::vector<GraphInput>& inputs;
    std::optional<float> lr;
    std::optional<Adam>& adam;
    const Tensor& control;
    const std::vector<Tensor>& weights;
    std::unordered_set<void*> fused;
    cudaStream_t stream = nullptr;
};
thread_local Recording* current = nullptr;

void check_device(Device d) {
    if (current && current->device != d) throw std::logic_error("Capture must stay on one CUDA device");
}

}  // namespace

void capture_adamw(const std::vector<Tensor>& first, const std::vector<std::optional<Tensor>>& second,
                   double lr, double beta1, double beta2, double decay, double clip,
                   double muon_lr, double momentum, const std::vector<size_t>& projections, bool group) {
    if (!current || current->adam || current->lr) throw std::logic_error("Unexpected AdamW capture");
    auto& a = current->adam.emplace(Adam{first, second, muon_lr, momentum, lr, beta1, beta2, decay,
                                        clip, current->control, group, {}});
    // Reserve all live-ins before the first temporary can lease their space.
    for (auto i : projections) {
        const auto& w = current->weights.at(i);
        if (!second.at(i) || w.dim() != 2 || w.type() != DType::Float32 || w.get_offset() || !w.is_contiguous())
            throw std::invalid_argument("Expected an exclusive dense projection weight");
        a.projections.push_back({i, Tensor(w.get_shape(), DType::BFloat16, w.device()), {}});
    }
}

std::optional<Tensor> projection_buffer(const Tensor& w) {
    if (current && current->adam && w.type() == DType::Float32) {
        for (const auto& slot : current->adam->projections)
            if (current->weights[slot.index].get_storage().shares(w.get_storage())) return slot.buffer;
    }
    return {};
}

bool recycled_buffer(const Tensor& t) {
    if (current && current->adam && t.type() == DType::BFloat16)
        for (const auto& slot : current->adam->projections)
            if (t.get_storage().shares(slot.buffer.get_storage())) return true;
    return false;
}

Allocator* recording_allocator(Device d) {
    check_device(d);
    return current ? &current->arena : nullptr;
}

void* recording_stream(Device d) {
    check_device(d);
    return current ? current->stream : nullptr;
}

// Only an exclusive Cast -> FP32 leaf is eligible. Its low-precision
// consumer has finished, so the master copy can be updated in the same
// pass that materializes the public gradient. Tied weights use ordinary SGD.
template<class T>
__global__ void cast_update(float* weight, const T* grad, float* out, int n, float alpha) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= n) return;
    float4 w = *reinterpret_cast<const float4*>(weight + i);
    float4 g = make_float4(float(grad[i]), float(grad[i+1]), float(grad[i+2]), float(grad[i+3]));
    *reinterpret_cast<float4*>(out + i) = g;
    *reinterpret_cast<float4*>(weight + i) = make_float4(
        fmaf(alpha, g.x, w.x), fmaf(alpha, g.y, w.y), fmaf(alpha, g.z, w.z), fmaf(alpha, g.w, w.w));
}

bool deferred_cast(const Tensor& w) {
    return current && current->adam && current->fused.count(w.get_storage().raw());
}

std::optional<Tensor> capture_cast_update(const Tensor& w, const Tensor& g) {
    if (!current || (!current->lr && !current->adam) || w.type() != DType::Float32 || g.type() == DType::Float32 ||
        is_integer(g.type()) || w.device() != current->device || w.device() != g.device() ||
        w.get_shape() != g.get_shape() || !w.is_contiguous() || !g.is_contiguous() ||
        w.get_offset() || w.numel() % 4 || !w.numel()) return {};
    // No public .grad escapes Trainer. Keep the already-rounded BF16
    // gradient until the norm and moment kernels consume it in FP32.
    if (current->adam) {
        if (g.type() != DType::BFloat16) return {};
        current->fused.insert(w.get_storage().raw());
        return g;
    }
    Tensor out = w.empty_like();
    auto run = [&](auto* src) {
        cast_update<<<(unsigned(w.numel()) + 1023) / 1024, 256, 0, current->stream>>>(
            ptr<float>(w), src, ptr<float>(out), w.numel(), -*current->lr);
    };
    if (g.type() == DType::Float16) run(ptr<__half>(g));
    else run(ptr<__nv_bfloat16>(g));
    check_launch("cast and update SGD leaf");
    current->fused.insert(w.get_storage().raw());
    return out;
}

bool capture_indices(const Tensor& source, int extent, Tensor& ids) {
    if (!current) return false;
    for (auto& input : current->inputs) {
        const auto& x = input.source;
        if (x.get_storage().shares(source.get_storage()) && x.get_offset() == source.get_offset() &&
            x.get_shape() == source.get_shape() && x.get_stride() == source.get_stride() &&
            (!input.extent || input.extent == extent)) {
            input.extent = extent;
            ids = input.packed;
            return true;
        }
    }
    throw std::logic_error("Unregistered index tensor in CUDA graph");
}

struct StepGraph::State {
    Device device;
    Arena arena;
    std::vector<GraphInput> inputs;
    std::vector<Tensor> weights, outputs;
    Tensor status;
    cudaGraphExec_t exec = nullptr;
    size_t nodes = 0, fused = 0;
    bool update = false;
    std::optional<Adam> adam;

    explicit State(Device d) : device(d), arena(d), status({1}, DType::Int32, d) {}
    ~State() {
        if (exec && cudaSetDevice(device.index()) == cudaSuccess) cudaGraphExecDestroy(exec);
    }
};

StepGraph::StepGraph(const std::vector<Tensor>& inputs, const std::vector<Tensor>& weights,
                     std::optional<float> lr, bool fuse, const std::function<std::vector<Tensor>()>& backward) {
    if (current || inputs.size() != 3 || weights.empty()) throw std::invalid_argument("Invalid step capture");
    auto device = inputs.front().device();
    if (!device.is_cuda()) throw std::invalid_argument("Step capture requires CUDA");
    stream(device);
    state = std::make_shared<State>(device);
    auto& s = *state;
    for (const auto& x : inputs) {
        if (x.device() != device || !is_integer(x.type()) || !x.numel())
            throw std::invalid_argument("Invalid capture input");
        s.inputs.push_back({x, Tensor(x.get_shape(), DType::Int32, device)});
    }
    s.weights = weights;
    s.update = lr.has_value();
    // Corrections are written BEFORE replay, so this is a live-in buffer.
    // A late allocation in the capture arena may alias a forward temporary.
    Tensor control({5}, DType::Float32, device);
    Recording rec{device, s.arena, s.inputs, fuse ? lr : std::nullopt, s.adam, control, s.weights};
    cudaGraph_t graph = nullptr;
    check(cudaStreamCreateWithFlags(&rec.stream, cudaStreamNonBlocking), "create capture stream");
    bool recording = false;
    try {
        // Allocations remain ordered on the separate execution stream. Its
        // work precedes the first launch and never enters the captured DAG.
        check(cudaStreamBeginCapture(rec.stream, cudaStreamCaptureModeRelaxed), "begin step capture");
        recording = true;
        current = &rec;
        s.outputs = backward();  // Loss followed by one gradient per parameter.
        if (s.outputs.size() != weights.size() + 1) throw std::logic_error("Missing captured gradients");
        for (size_t i = 0; i < weights.size(); ++i) {
            const auto& w = weights[i];
            const auto& g = s.outputs[i + 1];
            if (w.device() != device || g.device() != device || w.type() != DType::Float32 ||
                (g.type() != w.type() && !deferred_cast(w)) || g.get_shape() != w.get_shape())
                throw std::invalid_argument("Invalid captured SGD operands");
            if (lr && !rec.fused.count(w.get_storage().raw())) add_scaled(w, g, -*lr);
        }
        if (s.adam) {
            if (lr) throw std::invalid_argument("Cannot capture two optimizers");
            s.adam->grouped = record_update(*s.adam, weights, s.outputs);
        }
        for (const auto& input : s.inputs)
            if (!input.extent) throw std::logic_error("Unused graph input");
        current = nullptr;
        recording = false;
        check(cudaStreamEndCapture(rec.stream, &graph), "end step capture");
        s.fused = rec.fused.size();
        check(cudaGraphGetNodes(graph, nullptr, &s.nodes), "count step nodes");
        check(cudaGraphInstantiateWithFlags(&s.exec, graph, 0), "instantiate step graph");
    } catch (...) {
        current = nullptr;
        if (recording) cudaStreamEndCapture(rec.stream, &graph);
        if (graph) cudaGraphDestroy(graph);
        cudaStreamDestroy(rec.stream);
        throw;
    }
    cudaGraphDestroy(graph);
    cudaStreamDestroy(rec.stream);
}

std::pair<float, float> StepGraph::replay(const Tensor& x, const Tensor& y, int64_t step) {
    auto& s = *state;
    auto inputs = s.inputs;
    inputs[0].source = x;
    inputs[1].source = y;
    pack_inputs(inputs, s.status);
    auto queue = stream(s.device);
    if (s.adam) {
        if (step <= 0) throw std::invalid_argument("Invalid AdamW step");
        auto& a = *s.adam;
        for (auto& slot : a.projections) {
            const auto& w = s.weights[slot.index];
            if (slot.version != w.get_storage().version()) copy(slot.buffer, w);
            slot.version.reset();  // dW may overwrite the buffer even on a failed update
        }
        corrections<<<1, 1, 0, queue>>>(ptr<float>(a.control), float(1 - std::pow(a.beta1, step)),
                                        float(1 - std::pow(a.beta2, step)));
        check_launch("AdamW bias correction");
    }
    check(cudaGraphLaunch(s.exec, queue), "replay training step");
    for (const auto& t : s.outputs) t.get_storage().mark_written();
    if (s.update) for (const auto& w : s.weights) w.get_storage().mark_written();
    if (!s.adam) return {};
    auto& a = *s.adam;
    float metrics[2];
    check(cudaMemcpyAsync(metrics, ptr<float>(a.control), sizeof(metrics), cudaMemcpyDeviceToHost, queue),
          "read AdamW metrics");
    check(cudaStreamSynchronize(queue), "finish AdamW step");
    if (std::isfinite(metrics[0]) && std::isfinite(metrics[1])) {
        for (const auto* tensors : {&s.weights, &a.first})
            for (const auto& t : *tensors) t.get_storage().mark_written();
        for (const auto& v : a.second) if (v) v->get_storage().mark_written();
        for (auto& slot : a.projections)
            slot.version = s.weights[slot.index].get_storage().version();
    }
    return {metrics[0], metrics[1]};
}

std::vector<size_t> StepGraph::stats() const {
    auto& a = state->arena;
    return {state->nodes, a.bytes, a.blocks.size(), a.requests, state->fused,
            state->adam ? state->adam->projections.size() : 0, state->adam ? state->adam->grouped : 0};
}

}  // namespace at::cuda
