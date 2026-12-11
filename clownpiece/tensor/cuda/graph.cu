#include "graph.h"
#include "common.cuh"
#include "runtime.h"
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

struct Recording {
    Device device;
    Arena& arena;
    std::vector<GraphInput>& inputs;
    std::optional<float> lr;
    std::unordered_set<void*> fused;
    cudaStream_t stream = nullptr;
};
thread_local Recording* current = nullptr;

void check_device(Device d) {
    if (current && current->device != d) throw std::logic_error("Capture must stay on one CUDA device");
}

}  // namespace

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

std::optional<Tensor> capture_cast_update(const Tensor& w, const Tensor& g) {
    if (!current || !current->lr || w.type() != DType::Float32 || g.type() == DType::Float32 ||
        is_integer(g.type()) || w.device() != current->device || w.device() != g.device() ||
        w.get_shape() != g.get_shape() || !w.is_contiguous() || !g.is_contiguous() ||
        w.get_offset() || w.numel() % 4 || !w.numel()) return {};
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
    Recording rec{device, s.arena, s.inputs, fuse ? lr : std::nullopt};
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
                g.type() != w.type() || g.get_shape() != w.get_shape())
                throw std::invalid_argument("Invalid captured SGD operands");
            if (lr && !rec.fused.count(w.get_storage().raw())) add_scaled(w, g, -*lr);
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

void StepGraph::replay(const Tensor& x, const Tensor& y) {
    auto& s = *state;
    auto inputs = s.inputs;
    inputs[0].source = x;
    inputs[1].source = y;
    pack_inputs(inputs, s.status);
    check(cudaGraphLaunch(s.exec, stream(s.device)), "replay training step");
    for (const auto& t : s.outputs) t.get_storage().mark_written();
    if (s.update) for (const auto& w : s.weights) w.get_storage().mark_written();
}

std::vector<size_t> StepGraph::stats() const {
    auto& a = state->arena;
    return {state->nodes, a.bytes, a.blocks.size(), a.requests, state->fused};
}

}  // namespace at::cuda
