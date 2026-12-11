#pragma once

#include "../runtime.h"
#include <utility>

namespace at {
class Tensor;

namespace cuda {

Allocator& allocator_for(Device device);
std::pair<uint64_t, uint64_t> pool_reservation(Device device);
int device_count();
std::string device_name(Device device);
void synchronize(Device device);
void transfer(const Tensor& dst, const Tensor& src, bool non_blocking);
void manual_seed(Device device, uint64_t seed);
void randn(const Tensor& dst);

class Event {
 public:
  explicit Event(Device device);
  void record();
  void synchronize() const;
  float elapsed_time(const Event& end) const;

 private:
  Device device_;
  std::shared_ptr<void> handle_;
  bool recorded_ = false;
};

}  // namespace cuda
}  // namespace at
