#include "tensor.h"
#ifdef LT_WITH_CUDA
#include "cuda/ops.h"
#endif
#include <cmath>
#include <cstring>

namespace at {
namespace {

shape_t indexed_shape(const shape_t& shape, const Tensor& index, int& dim, IndexMode mode) {
  if (mode == IndexMode::Embedding) {
    if (shape.size() != 2 || shape[1] <= 0) throw std::invalid_argument("Expected a 2D embedding table");
    dim = 0;
    auto result = index.get_shape();
    result.push_back(shape[1]);
    return result;
  }
  const int rank = int(shape.size());
  if (dim < 0) dim += rank;
  if (dim < 0 || dim >= rank || index.dim() != rank)
    throw std::invalid_argument("Gather requires a valid axis and an index of the same rank");
  for (int d = 0; d < rank; ++d) {
    if (d != dim && index.size(d) > shape[d])
      throw std::invalid_argument("Gather index exceeds a non-gather dimension");
  }
  return index.get_shape();
}

// Preserve legacy floating IDs only if the stored values are exact integers.
// Save a compact copy for backward, independent of later writes to the index.
void prepare_indices_cpu(const Tensor& index, int extent, Tensor& ids) {
  const Storage& data = index.get_storage();
  auto* dst = static_cast<int32_t*>(ids.get_storage().host());
  for (int i = 0; i < index.numel(); ++i) {
    size_t pos = index.offset_at(i);
    if (is_integer(index.type())) {
      int64_t id = data.read_int(pos);
      if (id < 0 || id >= extent) throw std::out_of_range("Index out of range");
      dst[i] = static_cast<int32_t>(id);
    } else {
      double id = data.read_float(pos);
      if (!(id >= 0 && id < extent && std::trunc(id) == id))
        throw std::out_of_range("Expected an integral index in range");
      dst[i] = static_cast<int32_t>(id);
    }
  }
}

template<class Visit>
void indexed_cpu(const Tensor& table, const Tensor& ids, int dim, IndexMode mode, Visit visit) {
  for (int i = 0; i < ids.numel(); ++i) {
    int id = static_cast<int>(ids.get_storage().read_int(ids.offset_at(i)));
    if (id < 0 || id >= table.size(dim)) throw std::out_of_range("Index out of range");
    size_t offset = table.get_offset() + size_t(id) * table.get_stride()[dim];
    if (mode == IndexMode::Embedding) {
      int width = table.size(1);
      for (int j = 0; j < width; ++j)
        visit(i * width + j, offset + size_t(j) * table.get_stride()[1]);
    } else {
      int pos = i;
      for (int d = ids.dim() - 1; d >= 0; --d) {
        if (d != dim) offset += size_t(pos % ids.size(d)) * table.get_stride()[d];
        pos /= ids.size(d);
      }
      visit(i, offset);
    }
  }
}

}  // namespace

std::pair<Tensor, Tensor> indexed_read(const Tensor& x, const Tensor& index, int dim, IndexMode mode) {
  if (index.device().is_cuda() && index.device() != x.device())
    throw std::invalid_argument("CUDA index and input must share a device");
  Tensor out(indexed_shape(x.get_shape(), index, dim, mode), x.type(), x.device());
  Tensor ids(index.get_shape(), DType::Int32, index.device());
  if (!ids.numel()) return {out, ids.to(x.device())};
  if (x.size(dim) == 0) throw std::out_of_range("Cannot index an empty dimension");
#ifdef LT_WITH_CUDA
  if (x.device().is_cuda()) {
    if (index.device().is_cuda()) {
      cuda::prepare_indices(index, x.size(dim), ids);
    } else {
      // Validate data-loader IDs before enqueueing the staged upload. This
      // avoids synchronizing the GPU just to return an index error flag.
      prepare_indices_cpu(index, x.size(dim), ids);
      ids = ids.to(x.device(), true);
    }
    cuda::indexed_read(x, ids, dim, mode, out);
    return {out, ids};
  }
#endif
  prepare_indices_cpu(index, x.size(dim), ids);
  const size_t bytes = element_size(x.type());
  auto* dst = static_cast<char*>(out.get_storage().host());
  const auto* src = static_cast<const char*>(x.get_storage().host());
  if (mode == IndexMode::Embedding && x.get_stride()[1] == 1) {
    const size_t row = bytes * x.size(1);
    for (int i = 0; i < ids.numel(); ++i) {
      size_t offset = x.get_offset() + size_t(ids.get_storage().read_int(i)) * x.get_stride()[0];
      std::memcpy(dst + i * row, src + offset * bytes, row);
    }
  } else {
    indexed_cpu(x, ids, dim, mode, [&](size_t i, size_t pos) {
      std::memcpy(dst + i * bytes, src + pos * bytes, bytes);
    });
  }
  return {out, ids};
}

Tensor indexed_backward(const Tensor& grad, const Tensor& ids, const shape_t& shape, int dim, IndexMode mode) {
  if (ids.device() != grad.device() || ids.type() != DType::Int32 || !ids.is_contiguous() ||
      is_integer(grad.type()) || indexed_shape(shape, ids, dim, mode) != grad.get_shape())
    throw std::invalid_argument("Incompatible indexed gradient");
  Tensor dx(shape, DType::Float32, grad.device());
  dx.fill_(0.f);
  if (ids.numel()) {
    if (dx.size(dim) == 0) throw std::out_of_range("Cannot index an empty dimension");
#ifdef LT_WITH_CUDA
    if (grad.device().is_cuda()) {
      cuda::indexed_backward(grad, ids, dim, mode, dx);
      return dx.cast(grad.type());
    }
#endif
    float* dst = dx.data();
    indexed_cpu(dx, ids, dim, mode, [&](int i, size_t pos) {
      dst[pos] += grad.get_storage().read_float(grad.offset_at(i));
    });
  }
  return dx.cast(grad.type());
}

}  // namespace at
