#pragma once

#include "meta.h"
#include <cstdint>
#include <stdexcept>
#include <string>

namespace at {

enum class Device { CPU, CUDA };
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
};

}  // namespace at
