#pragma once

#include "meta.h"
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace at {

class Device {
 public:
  enum Kind { CPU, CUDA };
  constexpr Device(Kind kind = CPU) : index_(kind == CPU ? -1 : 0) {}
  static Device cuda(int index) {
    if (index < 0) throw std::invalid_argument("Invalid CUDA device index");
    Device result;
    result.index_ = index;
    return result;
  }
  int index() const { return index_; }
  bool is_cuda() const { return index_ >= 0; }
  std::string name() const { return is_cuda() ? "cuda:" + std::to_string(index_) : "cpu"; }
  friend bool operator==(Device a, Device b) { return a.index_ == b.index_; }
  friend bool operator!=(Device a, Device b) { return !(a == b); }

 private:
  int index_;
};

enum class DType { Float32, Float16, BFloat16, Int32, Int64 };
const char* type_name(DType type);
DType parse_type(const std::string& name);
Device parse_device(const std::string& name);
size_t element_size(DType type);
bool is_integer(DType type);

struct MemoryStats {
  size_t active_bytes = 0;
  size_t peak_bytes = 0;
  size_t cached_bytes = 0;
  size_t allocations = 0;
  size_t reuses = 0;
};

class Allocator {
 public:
  virtual ~Allocator() = default;
  virtual std::shared_ptr<void> allocate(size_t bytes) = 0;
  virtual MemoryStats stats() = 0;
  virtual void reset_peak() = 0;
  virtual void clear() = 0;
};

Allocator& allocator(Device device);

class Storage {
 public:
  Storage() = default;
  explicit Storage(size_t count, DType type = DType::Float32, Device device = Device::CPU);

  size_t size() const { return count_; }
  DType type() const { return type_; }
  Device device() const { return device_; }
  bool shares(const Storage& other) const { return memory_ == other.memory_; }
  uint64_t version() const { return version_ ? version_->load(std::memory_order_relaxed) : 0; }
  void mark_written() const {
    if (version_) version_->fetch_add(1, std::memory_order_relaxed);
  }
  bool unique() const { return memory_.use_count() == 1; }
  void* raw() const { return memory_.get(); }
  void* host() const;
  float* floats() const;
  float& operator[](size_t i) const { return floats()[i]; }
  float read_float(size_t i) const;
  int64_t read_int(size_t i) const;
  void write_float(size_t i, float value) const;
  void write_int(size_t i, int64_t value) const;

 private:
  size_t count_ = 0;
  DType type_ = DType::Float32;
  Device device_ = Device::CPU;
  std::shared_ptr<void> memory_;
  // Tensor views share this counter, including views made before an activation is saved.
  std::shared_ptr<std::atomic<uint64_t>> version_;
};

}  // namespace at
