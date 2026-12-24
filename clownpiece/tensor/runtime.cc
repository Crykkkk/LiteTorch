#include "runtime.h"
#ifdef LT_WITH_CUDA
#include "cuda/runtime.h"
#endif
#include <charconv>

#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>

namespace at {
namespace {

// Size classes up to 16 MiB. Freed tensors can outlive the module's last
// Python reference, so block deleters retain the pool, not the allocator.
constexpr size_t alignment = 64;
constexpr size_t cache_limit = 64 << 20;
constexpr size_t bucket_count = 19;

struct Pool {
  std::mutex lock;
  MemoryStats stats;
  std::array<std::vector<void*>, bucket_count> free;

  void clear() {
    for (auto& bucket : free) {
      for (void* block : bucket) {
        ::operator delete(block, std::align_val_t(alignment));
      }
      bucket.clear();
    }
    stats.cached_bytes = 0;
  }

  ~Pool() { clear(); }
};

class CpuAllocator final : public Allocator {
  std::shared_ptr<Pool> pool_ = std::make_shared<Pool>();

 public:
  std::shared_ptr<void> allocate(size_t bytes) override {
    if (!bytes) return {};
    size_t bin = 0, capacity = alignment;
    while (capacity < bytes && bin < bucket_count) {
      ++bin;
      capacity *= 2;
    }
    if (bin == bucket_count) capacity = bytes;
    void* block;
    {
      std::lock_guard guard(pool_->lock);
      auto& s = pool_->stats;
      if (bin < bucket_count && !pool_->free[bin].empty()) {
        auto& bucket = pool_->free[bin];
        block = bucket.back();
        bucket.pop_back();
        s.cached_bytes -= capacity;
        ++s.reuses;
      } else {
        block = ::operator new(capacity, std::align_val_t(alignment));
        ++s.allocations;
      }
      s.active_bytes += capacity;
      s.peak_bytes = std::max(s.peak_bytes, s.active_bytes);
    }
    return {block, [pool = pool_, capacity, bin](void* ptr) noexcept {
      std::lock_guard guard(pool->lock);
      pool->stats.active_bytes -= capacity;
      if (bin < bucket_count && capacity + pool->stats.cached_bytes <= cache_limit) {
        try {
          pool->free[bin].push_back(ptr);
          pool->stats.cached_bytes += capacity;
          return;
        } catch (const std::bad_alloc&) {
          // Free the block directly if growing the free list failed.
        }
      }
      ::operator delete(ptr, std::align_val_t(alignment));
    }};
  }

  MemoryStats stats() override {
    std::lock_guard guard(pool_->lock);
    return pool_->stats;
  }

  void reset_peak() override {
    std::lock_guard guard(pool_->lock);
    pool_->stats.peak_bytes = pool_->stats.active_bytes;
  }

  void clear() override {
    std::lock_guard guard(pool_->lock);
    pool_->clear();
  }
};

constexpr const char* names[] = {"float32", "float16", "bfloat16", "int32", "int64"};

}  // namespace

Allocator& allocator(Device device) {
  if (device.is_cuda()) {
#ifdef LT_WITH_CUDA
    return cuda::allocator_for(device);
#else
    throw std::runtime_error("CUDA backend is unavailable in this build");
#endif
  }
  static CpuAllocator cpu;
  return cpu;
}

const char* type_name(DType type) { return names[static_cast<size_t>(type)]; }

DType parse_type(const std::string& name) {
  for (size_t i = 0; i < std::size(names); ++i) {
    if (name == names[i]) return static_cast<DType>(i);
  }
  throw std::invalid_argument("Unsupported dtype: " + name);
}

Device parse_device(const std::string& name) {
  if (name == "cpu") return Device::CPU;
  if (name == "cuda") return Device::CUDA;
  if (name.compare(0, 5, "cuda:") == 0 && name.size() > 5 && name[5] != '-') {
    int index;
    const char* end = name.data() + name.size();
    auto result = std::from_chars(name.data() + 5, end, index);
    if (result.ec == std::errc() && result.ptr == end) return Device::cuda(index);
  }
  throw std::invalid_argument("Unsupported device: " + name);
}

size_t element_size(DType type) {
  constexpr size_t sizes[] = {4, 2, 2, 4, 8};
  return sizes[static_cast<size_t>(type)];
}

bool is_integer(DType type) { return type == DType::Int32 || type == DType::Int64; }

Storage::Storage(size_t count, DType type, Device device)
    : count_(count), type_(type), device_(device) {
  if (count > std::numeric_limits<size_t>::max() / element_size(type)) {
    throw std::overflow_error("Storage size overflow");
  }
  memory_ = allocator(device).allocate(count * element_size(type));
  version_ = std::make_shared<std::atomic<uint64_t>>(0);
}

void* Storage::host() const {
  if (device_ != Device::CPU) throw std::runtime_error("CPU access requires host storage");
  return memory_.get();
}

float* Storage::floats() const {
  if (type_ != DType::Float32) throw std::runtime_error("This kernel requires float32");
  return static_cast<float*>(host());
}

int64_t Storage::read_int(size_t i) const {
  if (type_ == DType::Int64) return static_cast<int64_t*>(host())[i];
  if (type_ == DType::Int32) return static_cast<int32_t*>(host())[i];
  throw std::runtime_error("Integer storage required");
}

void Storage::write_int(size_t i, int64_t value) const {
  if (type_ == DType::Int64) {
    static_cast<int64_t*>(host())[i] = value;
  } else if (type_ == DType::Int32) {
    if (value < INT32_MIN || value > INT32_MAX) throw std::overflow_error("int32 overflow");
    static_cast<int32_t*>(host())[i] = static_cast<int32_t>(value);
  } else {
    throw std::runtime_error("Integer storage required");
  }
}

float Storage::read_float(size_t i) const {
  if (type_ == DType::Float32) return floats()[i];
  if (type_ == DType::Float16) return static_cast<_Float16*>(host())[i];
  if (type_ == DType::BFloat16) {
    uint32_t bits = uint32_t(static_cast<uint16_t*>(host())[i]) << 16;
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  }
  return static_cast<float>(read_int(i));
}

void Storage::write_float(size_t i, float value) const {
  if (type_ == DType::Float32) {
    floats()[i] = value;
  } else if (type_ == DType::Float16) {
    static_cast<_Float16*>(host())[i] = static_cast<_Float16>(value);
  } else if (type_ == DType::BFloat16) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    // Round to nearest, ties to even. Keep NaNs distinct from infinities.
    if (std::isnan(value)) bits |= 0x00400000u;
    else bits += 0x7fffu + ((bits >> 16) & 1u);
    static_cast<uint16_t*>(host())[i] = static_cast<uint16_t>(bits >> 16);
  } else {
    if (!std::isfinite(value) || value < -0x1p63f || value >= 0x1p63f) {
      throw std::overflow_error("Cannot represent value as an integer");
    }
    write_int(i, static_cast<int64_t>(value));
  }
}

}  // namespace at
