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
bool deferred_cast(const Tensor& weight);
std::optional<Tensor> projection_buffer(const Tensor& weight);
bool recycled_buffer(const Tensor& tensor);
bool capture_indices(const Tensor& source, int extent, Tensor& ids);
Allocator* recording_allocator(Device device);
void* recording_stream(Device device);

// The trainer binds persistent FP32 moments once. The bias corrections are
// refreshed at launch, including after an eager fallback or checkpoint load.
void capture_adamw(const std::vector<Tensor>& first, const std::vector<std::optional<Tensor>>& second,
                   double lr, double beta1, double beta2, double decay, double clip,
                   double muon_lr, double momentum, const std::vector<size_t>& projections, bool group);

class StepGraph {
    struct State;
    std::shared_ptr<State> state;
 public:
    StepGraph(const std::vector<Tensor>& inputs, const std::vector<Tensor>& weights,
              std::optional<float> lr, bool fuse, const std::function<std::vector<Tensor>()>& backward);
    std::pair<float, float> replay(const Tensor& x, const Tensor& y, int64_t step);
    std::vector<size_t> stats() const;
};

}  // namespace at::cuda
