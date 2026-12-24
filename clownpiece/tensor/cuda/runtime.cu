#include "common.cuh"
#include "runtime.h"
#include "graph.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <mutex>

namespace at::cuda {
namespace {

void activate(Device device) {
    if (!device.is_cuda()) throw std::invalid_argument("Expected a CUDA device");
    int current;
    check(cudaGetDevice(&current), "cudaGetDevice");
    if (current != device.index()) check(cudaSetDevice(device.index()), "cudaSetDevice");
}

constexpr size_t cache_limit = 256u << 20;
constexpr size_t staging_limit = 8u << 20;

// One producer slot stays pinned until the DMA completion event. Reuse is
// bounded even when the host queues a complete epoch ahead of the device.
struct StagingSlot {
    void* data = nullptr;
    size_t capacity = 0;
    cudaEvent_t ready = nullptr;

    void reserve(size_t bytes) {
        if (ready) check(cudaEventSynchronize(ready), "wait for staging slot");
        else check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming), "create staging event");
        if (bytes <= capacity) return;
        if (data) check(cudaFreeHost(data), "release staging buffer");
        data = nullptr;
        capacity = 0;
        check(cudaMallocHost(&data, bytes), "allocate staging buffer");
        capacity = bytes;
    }

    ~StagingSlot() {
        if (ready) cudaEventDestroy(ready);
        if (data) cudaFreeHost(data);
    }
};

struct Pool {
    Device device;
    cudaStream_t queue = nullptr;
    cudaMemPool_t native = nullptr;
    std::mutex lock;
    MemoryStats counters;
    std::multimap<size_t, void*> free_blocks;
    std::mutex upload_lock;
    std::array<StagingSlot, 3> staging;
    size_t next_slot = 0;
    std::mutex rng_lock;
    uint64_t seed = std::random_device{}();
    uint64_t counter = 0;

    explicit Pool(Device d) : device(d) {
        activate(d);
        cudaMemPoolProps props{};
        props.allocType = cudaMemAllocationTypePinned;
        props.location.type = cudaMemLocationTypeDevice;
        props.location.id = d.index();
        // The driver otherwise returns unused pages at every synchronization,
        // including loss reads and timed benchmark boundaries. Retain only the
        // working set actually requested, with an explicit trim in empty_cache().
        cudaDeviceProp properties{};
        check(cudaGetDeviceProperties(&properties, d.index()), "query CUDA pool budget");
        uint64_t threshold = std::min<uint64_t>(properties.totalGlobalMem / 4, 5ull << 30);
        check(cudaMemPoolCreate(&native, &props), "create LiteTorch CUDA memory pool");
        auto status = cudaMemPoolSetAttribute(native, cudaMemPoolAttrReleaseThreshold, &threshold);
        if (status != cudaSuccess) {
            cudaMemPoolDestroy(native);
            check(status, "configure CUDA pool retention");
        }
        status = cudaStreamCreateWithFlags(&queue, cudaStreamNonBlocking);
        if (status != cudaSuccess) {
            cudaMemPoolDestroy(native);
            check(status, "create LiteTorch stream");
        }
    }

    void trim() {
        while (!free_blocks.empty()) {
            auto it = free_blocks.begin();
            check(cudaFreeAsync(it->second, queue), "release cached CUDA block");
            counters.cached_bytes -= it->first;
            free_blocks.erase(it);
        }
        check(cudaStreamSynchronize(queue), "drain CUDA pool");
        check(cudaMemPoolTrimTo(native, 0), "trim CUDA pool");
    }

    void release(void* ptr, size_t capacity) noexcept {
        std::lock_guard guard(lock);
        counters.active_bytes -= capacity;
        // A new user always queues its first access after the old user's
        // last launch on the same stream, even from another Python thread.
        if (capacity <= cache_limit - counters.cached_bytes) {
            try {
                free_blocks.emplace(capacity, ptr);
                counters.cached_bytes += capacity;
                return;
            } catch (const std::bad_alloc&) {}
        }
        if (cudaSetDevice(device.index()) == cudaSuccess) cudaFreeAsync(ptr, queue);
    }

    ~Pool() {
        if (cudaSetDevice(device.index()) != cudaSuccess) return;
        for (auto& block : free_blocks) cudaFreeAsync(block.second, queue);
        cudaStreamSynchronize(queue);
        cudaMemPoolDestroy(native);
        cudaStreamDestroy(queue);
    }
};

class CudaAllocator final : public Allocator {
 public:
    std::shared_ptr<Pool> pool;

    explicit CudaAllocator(Device d) : pool(std::make_shared<Pool>(d)) {}

    std::shared_ptr<void> allocate(size_t bytes) override {
        if (!bytes) return {};
        size_t capacity = (bytes + 255) & ~size_t(255);
        if (capacity < bytes) throw std::overflow_error("CUDA allocation size overflow");
        void* ptr = nullptr;
        {
            std::lock_guard guard(pool->lock);
            auto& stats = pool->counters;
            auto it = pool->free_blocks.lower_bound(capacity);
            if (it != pool->free_blocks.end() && it->first - capacity <= capacity / 8) {
                capacity = it->first;
                ptr = it->second;
                pool->free_blocks.erase(it);
                stats.cached_bytes -= capacity;
                ++stats.reuses;
            } else {
                activate(pool->device);
                auto status = cudaMallocFromPoolAsync(&ptr, capacity, pool->native, pool->queue);
                if (status == cudaErrorMemoryAllocation) {
                    cudaGetLastError();
                    pool->trim();
                    status = cudaMallocFromPoolAsync(&ptr, capacity, pool->native, pool->queue);
                }
                check(status, "allocate CUDA tensor");
                ++stats.allocations;
            }
            stats.active_bytes += capacity;
            stats.peak_bytes = std::max(stats.peak_bytes, stats.active_bytes);
        }
        return {ptr, [state = pool, capacity](void* p) { state->release(p, capacity); }};
    }

    MemoryStats stats() override {
        std::lock_guard guard(pool->lock);
        return pool->counters;
    }

    void reset_peak() override {
        std::lock_guard guard(pool->lock);
        activate(pool->device);
        uint64_t zero = 0;
        check(cudaMemPoolSetAttribute(pool->native, cudaMemPoolAttrReservedMemHigh, &zero),
              "reset CUDA pool high water mark");
        pool->counters.peak_bytes = pool->counters.active_bytes;
    }

    void clear() override {
        activate(pool->device);
        std::lock_guard guard(pool->lock);
        pool->trim();
    }
};

CudaAllocator& context(Device device) {
    static std::mutex mutex;
    static std::map<int, std::unique_ptr<CudaAllocator>> states;
    thread_local CudaAllocator* last = nullptr;
    if (last && last->pool->device == device) return *last;
    activate(device);
    std::lock_guard guard(mutex);
    auto& state = states[device.index()];
    if (!state) state = std::make_unique<CudaAllocator>(device);
    last = state.get();
    return *last;
}

void upload(Pool& pool, char* dst, const char* src, size_t bytes) {
    std::lock_guard guard(pool.upload_lock);
    while (bytes) {
        size_t n = std::min(staging_limit, bytes);
        auto& slot = pool.staging[pool.next_slot++ % pool.staging.size()];
        slot.reserve(n);
        std::memcpy(slot.data, src, n);
        check(cudaMemcpyAsync(dst, slot.data, n, cudaMemcpyHostToDevice, pool.queue), "upload tensor");
        auto status = cudaEventRecord(slot.ready, pool.queue);
        if (status != cudaSuccess) {
            cudaStreamSynchronize(pool.queue);
            check(status, "record staging completion");
        }
        bytes -= n;
        dst += n;
        src += n;
    }
}

cudaEvent_t event_handle(const std::shared_ptr<void>& handle) {
    return static_cast<cudaEvent_t>(handle.get());
}

// Counter-based Philox4x32-10. Each thread owns four normals and each call
// reserves a disjoint interval, independent of grid shape and vector tails.
__device__ uint4 philox(uint64_t counter, uint64_t seed) {
    uint4 v = make_uint4(uint32_t(counter), uint32_t(counter >> 32), 0, 0);
    uint32_t a = uint32_t(seed), b = uint32_t(seed >> 32);
    #pragma unroll
    for (int round = 0; round < 10; ++round) {
        constexpr unsigned m0 = 0xD2511F53u, m1 = 0xCD9E8D57u;
        v = make_uint4(__umulhi(m1, v.z) ^ v.y ^ a, m1 * v.z,
                       __umulhi(m0, v.x) ^ v.w ^ b, m0 * v.x);
        a += 0x9E3779B9u;
        b += 0xBB67AE85u;
    }
    return v;
}

__device__ float2 normal_pair(unsigned x, unsigned y) {
    float radius = sqrtf(-2.f * logf((float(x) + 1.f) * 0x1p-32f));
    float s, c;
    sincosf(float(y) * (6.283185307179586f * 0x1p-32f), &s, &c);
    return make_float2(radius * c, radius * s);
}

template<class T>
__global__ void normals(T* dst, int n, uint64_t seed, uint64_t first) {
    unsigned group = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned i = 4 * group;
    if (i >= unsigned(n)) return;
    auto v = philox(first + group, seed);
    auto a = normal_pair(v.x, v.y);
    auto b = normal_pair(v.z, v.w);
    dst[i] = T(a.x);
    if (i + 1 < n) dst[i + 1] = T(a.y);
    if (i + 2 < n) dst[i + 2] = T(b.x);
    if (i + 3 < n) dst[i + 3] = T(b.y);
}

}  // namespace

Allocator& allocator_for(Device device) {
    if (auto* arena = recording_allocator(device)) return *arena;
    return context(device);
}

std::pair<uint64_t, uint64_t> pool_reservation(Device device) {
    activate(device);
    auto& pool = *context(device).pool;
    std::lock_guard guard(pool.lock);
    uint64_t reserved, high;
    check(cudaMemPoolGetAttribute(pool.native, cudaMemPoolAttrReservedMemCurrent, &reserved),
          "query reserved CUDA pool bytes");
    check(cudaMemPoolGetAttribute(pool.native, cudaMemPoolAttrReservedMemHigh, &high),
          "query peak reserved CUDA pool bytes");
    return {reserved, high};
}

cudaStream_t stream(Device device) {
    activate(device);
    if (auto s = recording_stream(device)) return static_cast<cudaStream_t>(s);
    return context(device).pool->queue;
}

int device_count() {
    int count = 0;
    auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) {
        cudaGetLastError();
        return 0;
    }
    check(status, "query CUDA devices");
    return count;
}

std::string device_name(Device device) {
    activate(device);
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, device.index()), "query CUDA device properties");
    return props.name;
}

void synchronize(Device device) {
    check(cudaStreamSynchronize(stream(device)), "synchronize LiteTorch stream");
}

void transfer(const Tensor& dst, const Tensor& src, bool non_blocking) {
    size_t width = element_size(src.type());
    size_t bytes = size_t(src.numel()) * width;
    if (!bytes) return;
    auto* to = static_cast<char*>(dst.get_storage().raw()) + size_t(dst.get_offset()) * width;
    auto* from = static_cast<char*>(src.get_storage().raw()) + size_t(src.get_offset()) * width;
    auto device = dst.device().is_cuda() ? dst.device() : src.device();
    if (recording_stream(device)) throw std::logic_error("Host transfers cannot be captured");
    auto queue = stream(device);
    if (src.device().is_cuda() && dst.device().is_cuda()) {
        // Portable across PCIe topologies and private pools without peer access.
        std::vector<char> staging(std::min(staging_limit, bytes));
        while (bytes) {
            auto n = std::min(staging.size(), bytes);
            auto source = stream(src.device());
            check(cudaMemcpyAsync(staging.data(), from, n, cudaMemcpyDeviceToHost, source), "stage peer read");
            check(cudaStreamSynchronize(source), "wait for peer read");
            activate(dst.device());
            check(cudaMemcpyAsync(to, staging.data(), n, cudaMemcpyHostToDevice, queue), "stage peer write");
            check(cudaStreamSynchronize(queue), "wait for peer write");
            to += n;
            from += n;
            bytes -= n;
        }
        return;
    }
    if (non_blocking && dst.device().is_cuda()) {
        upload(*context(device).pool, to, from, bytes);
        return;
    }
    auto kind = dst.device().is_cuda() ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
    check(cudaMemcpyAsync(to, from, bytes, kind, queue), "transfer tensor");
    check(cudaStreamSynchronize(queue), "wait for host transfer");
}

Event::Event(Device device) : device_(device) {
    activate(device);
    cudaEvent_t event;
    check(cudaEventCreate(&event), "create timing event");
    handle_ = {event, [device](void* p) {
        if (cudaSetDevice(device.index()) == cudaSuccess) cudaEventDestroy(static_cast<cudaEvent_t>(p));
    }};
}

void Event::record() {
    check(cudaEventRecord(event_handle(handle_), stream(device_)), "record timing event");
    recorded_ = true;
}

void Event::synchronize() const {
    if (!recorded_) throw std::logic_error("Event has not been recorded");
    activate(device_);
    check(cudaEventSynchronize(event_handle(handle_)), "wait for timing event");
}

float Event::elapsed_time(const Event& end) const {
    if (device_ != end.device_ || !recorded_ || !end.recorded_)
        throw std::invalid_argument("Expected two recorded events on the same device");
    end.synchronize();
    float ms;
    check(cudaEventElapsedTime(&ms, event_handle(handle_), event_handle(end.handle_)), "time CUDA events");
    return ms;
}

void manual_seed(Device device, uint64_t seed) {
    auto& pool = *context(device).pool;
    std::lock_guard guard(pool.rng_lock);
    pool.seed = seed;
    pool.counter = 0;
}

void randn(const Tensor& dst) {
    if (is_integer(dst.type())) throw std::invalid_argument("randn requires a floating dtype");
    if (!dst.numel()) return;
    auto queue = stream(dst.device());
    auto& pool = *context(dst.device()).pool;
    unsigned groups = (unsigned(dst.numel()) + 3) / 4;
    std::lock_guard guard(pool.rng_lock);
    auto generate = [&](auto* data) {
        normals<<<(groups + 255) / 256, 256, 0, queue>>>(data, dst.numel(), pool.seed, pool.counter);
    };
    if (dst.type() == DType::Float32) generate(ptr<float>(dst));
    else if (dst.type() == DType::Float16) generate(ptr<__half>(dst));
    else generate(ptr<__nv_bfloat16>(dst));
    check_launch("generate normal samples");
    pool.counter += groups;
}

}  // namespace at::cuda
