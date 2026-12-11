#pragma once
#include "../tensor.h"
#include <optional>

namespace at::cuda {

// Only fixed-address GPU work is recorded. The three ID tensors are validated
// and packed together on the normal stream before every launch.
struct GraphInput {
    Tensor source, packed;
    int extent = 0;
};
void pack_inputs(const std::vector<GraphInput>& inputs, const Tensor& status);
std::optional<Tensor> capture_cast_update(const Tensor& weight, const Tensor& grad);
bool capture_indices(const Tensor& source, int extent, Tensor& ids);
Allocator* recording_allocator(Device device);
void* recording_stream(Device device);

class StepGraph {
    struct State;
    std::shared_ptr<State> state;
 public:
    StepGraph(const std::vector<Tensor>& inputs, const std::vector<Tensor>& weights,
              std::optional<float> lr, bool fuse, const std::function<std::vector<Tensor>()>& backward);
    void replay(const Tensor& x, const Tensor& y);
    std::vector<size_t> stats() const;
};

}  // namespace at::cuda
