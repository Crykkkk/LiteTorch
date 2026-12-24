#include "tensor.h"
#include "cpu.h"
#include "dispatch.h"
#include "cuda/ops.h"
#ifdef LT_WITH_CUDA
#include "cuda/runtime.h"
#endif
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace at {

  /*
    utils for printing
  */
  // print vector int
  std::ostream& operator<<(std::ostream& os, const shape_t& shape) {
    os << "(";
    for (size_t i = 0; i < shape.size(); ++i) {
      os << shape[i];
      if (i < shape.size() - 1)
        os << ", ";
    }
    os << ")";
    return os;
  }

  static void print_value(std::ostream& os, const Tensor& tensor, int index) {
    const size_t pos = tensor.offset_at(index);
    if (is_integer(tensor.type())) os << tensor.get_storage().read_int(pos);
    else os << tensor.get_storage().read_float(pos);
  }

  int print_tensor_data_recursive(std::ostream& os, const Tensor& tensor, int dim_index, int data_index, std::string prefix) {
    if (tensor.dim() == 0) {
      if (tensor.numel() == 0)
        os << "[]";
      else
        print_value(os, tensor, 0);
      return 0;
    }
    os << "[";
    if (dim_index == tensor.dim() - 1 || tensor.dim() == 0) {
      for (int i = 0; i < tensor.size(dim_index); ++i) {
        print_value(os, tensor, data_index++);
        if (i < tensor.size(dim_index) - 1)
            os << ", ";
      }
    } else {

      for (int i = 0; i < tensor.size(dim_index); ++i) {
        if (i > 0)
          os << "\n" << prefix;
        data_index = print_tensor_data_recursive(os, tensor, dim_index + 1, data_index, prefix + " ");
        if (i < tensor.size(dim_index) - 1)
          os << ",";
      }
    }
    os << "]";
    return data_index;
  }

  std::ostream& operator<<(std::ostream& os, const Tensor& tensor) {
    os << "Tensor(\n  shape=" << tensor.shape_ << ", strides=" << tensor.stride_ << "\n  data={\n";
    std::string prefix = "    ";
    os << prefix;
    print_tensor_data_recursive(os, tensor.to(Device::CPU), 0, 0, prefix + " ");
    os << "\n  }\n)\n";
    return os;
  }

  size_t compute_numel(const shape_t& shape) {
    size_t numel = 1;
    for (int dim : shape) {
      if (dim < 0) {
        throw std::runtime_error("shape dimensions must be non-negative");
      }
      if (dim && numel > INT_MAX / static_cast<size_t>(dim))
        throw std::overflow_error("Tensor exceeds the supported index range");
      numel *= static_cast<size_t>(dim);
    }
    return numel;
  }

  stride_t compute_contiguous_stride(const shape_t& shape) {
    stride_t stride(shape.size(), 1);
    int running_stride = 1;
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
      stride[i] = running_stride;
      if (shape[i] < 0) throw std::invalid_argument("Negative tensor extent");
      if (shape[i] && running_stride > INT_MAX / shape[i])
        throw std::overflow_error("Tensor stride overflow");
      running_stride *= shape[i];
    }
    return stride;
  }

  int wrap_dim(int dim, int ndim, bool allow_end=false) {
    int upper = ndim + (allow_end ? 1 : 0);
    if (dim < 0) {
      dim += upper;
    }
    if (dim < 0 || dim >= upper) {
      throw std::runtime_error("dim out of range");
    }
    return dim;
  }

  shape_t infer_shape(const shape_t& purposed_shape, size_t numel) {
    shape_t shape = purposed_shape;
    int infer_dim = -1;
    long long known = 1;

    for (int i = 0; i < static_cast<int>(shape.size()); ++i) {
      int dim_size = shape[i];
      if (dim_size == -1) {
        if (infer_dim != -1) {
          throw std::runtime_error("invalid shape");
        }
        infer_dim = i;
      } else if (dim_size < 0) {
        throw std::runtime_error("invalid shape");
      } else {
        if (dim_size && known > INT_MAX / dim_size)
          throw std::overflow_error("Reshape size overflow");
        known *= dim_size;
      }
    }

    if (infer_dim != -1) {
      if (known == 0) {
        throw std::runtime_error("invalid shape");
      }
      if (numel % known != 0) {
        throw std::runtime_error("invalid shape");
      }
      shape[infer_dim] = static_cast<int>(numel / known);
    } else if (static_cast<long long>(numel) != known) {
      throw std::runtime_error("invalid shape");
    }

    return shape;
  }

  shape_t infer_broadcast_shape(const shape_t& lhs, const shape_t& rhs) {
    int out_rank = std::max(static_cast<int>(lhs.size()), static_cast<int>(rhs.size()));
    shape_t out_shape(out_rank, 1);

    for (int i = 0; i < out_rank; ++i) {
      int lhs_dim = static_cast<int>(lhs.size()) - out_rank + i;
      int rhs_dim = static_cast<int>(rhs.size()) - out_rank + i;
      int lhs_size = lhs_dim < 0 ? 1 : lhs[lhs_dim];
      int rhs_size = rhs_dim < 0 ? 1 : rhs[rhs_dim];

      if (lhs_size == rhs_size) {
        out_shape[i] = lhs_size;
      } else if (lhs_size == 1) {
        out_shape[i] = rhs_size;
      } else if (rhs_size == 1) {
        out_shape[i] = lhs_size;
      } else {
        throw std::runtime_error("shapes are not broadcastable");
      }
    }

    return out_shape;
  }

  shape_t reduction_shape(const shape_t& shape, int dim, bool keepdims) {
    shape_t out_shape = shape;
    if (keepdims) {
      out_shape[dim] = 1;
    } else {
      out_shape.erase(out_shape.begin() + dim);
    }
    return out_shape;
  }

  shape_t get_index(size_t index, const shape_t& shape) {
    shape_t coord(shape.size(), 0);

    for (size_t d = shape.size(); d-- > 0;) {
        coord[d] = index % shape[d];
        index /= shape[d];
    }

    return coord;
}

size_t Tensor::get_offset(const shape_t& coord) const {
    if (coord.size() != shape_.size()) {
        throw std::runtime_error("size mismatch");
    }

    size_t off = offset_;
    for (size_t d = 0; d < shape_.size(); ++d) {
        if (coord[d] < 0 || coord[d] >= shape_[d]) {
            throw std::out_of_range("");
        }
        off += coord[d] * stride_[d];
    }
    return off;
}

  size_t Tensor::offset_at(size_t index) const {
    if (index >= num_) {
      throw std::out_of_range("offset_at: index out of range");
    }

    if (is_con) return offset_ + index;
    int storage_index = offset_;

    if (shape_.size() == 0) return storage_index;

    for (int i = shape_.size() - 1; i >= 0; i--) {
      int coord = index % shape_[i];
      index /= shape_[i];
      storage_index += coord * stride_[i];
    }

    return storage_index;
  }

  // 返回的是引用，所以后面可以直接用这个来 copy

  dtype& Tensor::data_at(int index) const {
    if (storage_.size() == 0) {
      throw std::runtime_error("access to empty tensor");
    }
    return storage_[offset_at(index)];
  }

  /*
    constructors and assignments
  */
  Tensor::Tensor(): shape_{}, stride_{}, offset_(0), storage_(), is_con(true), num_(0) {}
  Tensor::Tensor(dtype value) : Tensor(shape_t{}, value) {}

  Tensor::Tensor(const shape_t& shape, DType type, Device device)
      : shape_(shape), stride_(compute_contiguous_stride(shape)), offset_(0),
        storage_(compute_numel(shape), type, device), num_(storage_.size()) {}

  Tensor::Tensor(const shape_t& shape, dtype value) : Tensor(shape) {
    std::fill_n(data(), num_, value);
  }

  Tensor::Tensor(const shape_t& shape, std::function<dtype()> generator) : Tensor(shape) {
    std::generate_n(data(), num_, generator);
  }

  Tensor::Tensor(const shape_t& shape, const vec<dtype>& values) : Tensor(shape) {
    if (values.size() != num_) throw std::runtime_error("wrong data dim");
    std::copy(values.begin(), values.end(), data());
  }

  Tensor Tensor::to(Device target, bool non_blocking) const {
    if (target == device()) return *this;
    Tensor out(shape_, type(), target);
#ifdef LT_WITH_CUDA
    cuda::transfer(out, contiguous(), non_blocking);
#endif
    return out;
  }

  void Tensor::fill_(float value) const {
    storage_.mark_written();
#ifdef LT_WITH_CUDA
    if (device().is_cuda()) return cuda::fill(*this, value);
#endif
    if (type() == DType::Float32 && is_contiguous()) {
      std::fill_n(data(), num_, value);
    } else {
      for (size_t i = 0; i < num_; ++i) storage_.write_float(offset_at(i), value);
    }
  }

  Tensor Tensor::cast(DType target) const {
    if (target == type()) return *this;
    Tensor result(shape_, target, device());
#ifdef LT_WITH_CUDA
    if (device().is_cuda()) {
      cuda::copy(result, *this);
      return result;
    }
#endif
    for (size_t i = 0; i < num_; ++i) {
      auto pos = offset_at(i);
      if (is_integer(type()) && is_integer(target))
        result.storage_.write_int(i, storage_.read_int(pos));
      else
        result.storage_.write_float(i, storage_.read_float(pos));
    }
    return result;
  }

  Tensor Tensor::as_float() const {
    if (is_integer(type())) throw std::invalid_argument("Index tensors require an explicit floating-point cast for arithmetic");
    return cast(DType::Float32);
  }

  Tensor::Tensor(const shape_t& shape, const stride_t& stride, int offset, Storage storage): 
   shape_(shape), stride_(stride), offset_(offset), storage_(storage), is_con(true), num_(0) {
      if (stride.size() != shape.size()) {
        throw std::runtime_error("shape and stride rank mismatch");
      }
      num_ = compute_numel(shape);
      if (offset_ < 0) throw std::invalid_argument("Negative storage offset");
      if (num_) {
        size_t last = offset_;
        for (size_t d = 0; d < shape_.size(); ++d) {
          if (stride_[d] < 0) throw std::invalid_argument("Negative stride");
          last += size_t(shape_[d] - 1) * stride_[d];
        }
        if (last >= storage_.size()) throw std::out_of_range("View exceeds storage");
      }
      is_con = is_contiguous_real();
   }

  Tensor::Tensor(const Tensor& other) = default;

  Tensor& Tensor::operator=(const Tensor& other) {
    if (this == &other) {
      return *this;
    }
    shape_ = other.shape_;
    stride_ = other.stride_;
    offset_ = other.offset_;
    storage_ = other.storage_;
    num_ = other.num_;
    is_con = other.is_con;
    return *this;
  }

  Tensor& Tensor::operator=(dtype value) {
    if (num_ != 1) {
      throw std::runtime_error("Invalid for non-singleton tensor");
    }
    fill_(value);
    return *this;
  }

  /* 
    destructor
  */
  Tensor::~Tensor() = default;


  /*
    convert to dtype value
    only valid for singleton tensor
  */
  dtype Tensor::item() const {
    if (num_ != 1) {
      throw std::runtime_error("Invalid for non-singleton tensor");
    }

    if (device().is_cuda()) return to(Device::CPU).item();
    return storage_.read_float(offset_);
  }

  /*
    utils
  */

  int Tensor::numel() const {
    return num_;
  }

  int Tensor::dim() const {
    return shape_.size();
  }

  veci Tensor::size() const {
    return shape_;
  }

  int Tensor::size(int dim) const {
    if (dim < 0) {
      dim += shape_.size();
    }
    if (dim < 0 || dim >= this->dim()) {
      throw std::out_of_range("dim out of range");
    }
    return shape_[dim];
  }

  bool Tensor::is_contiguous_real() const {
    if (num_ == 0) return true;
    int expected_stride = 1;
    for (int i = shape_.size() - 1; i >= 0; i--) {
      if (shape_[i] > 1 && stride_[i] != expected_stride) {
        return false;
      }
      expected_stride *= shape_[i];
    }
    return true;
  }
  
  void Tensor::check_contiguous() {
    if (is_contiguous_real()) is_con = true;
    else is_con = false;
  }

  bool Tensor::is_contiguous() const {
    return is_con;
  }


  /*
    clone, make contiguous, copy_ and scatter
  */
  Tensor Tensor::clone() const {
    Tensor out(shape_, type(), device());
    return out.copy_(*this);
  }

  Tensor Tensor::contiguous() const {
    return is_contiguous() ? *this : clone();
  }

  static void require_writable(const Tensor& tensor) {
    for (int i = 0; i < tensor.dim(); ++i)
      if (tensor.size(i) > 1 && tensor.get_stride()[i] == 0)
        throw std::invalid_argument("Cannot write to a broadcasted tensor");
  }

  Tensor Tensor::copy_(const Tensor& other) const {
    if (num_ != other.num_) throw std::runtime_error("mismatch numel");
    if (!num_ || this == &other) return *this;
    storage_.mark_written();
#ifdef LT_WITH_CUDA
    if (device().is_cuda()) require_writable(*this);
    if (device() != other.device()) {
      if (type() == other.type() && is_contiguous() && other.is_contiguous()) {
        cuda::transfer(*this, other, false);
        return *this;
      }
      return copy_(other.to(device()));
    }
    if (device().is_cuda()) {
      if (storage_.shares(other.storage_)) {
        if (offset_ == other.offset_ && shape_ == other.shape_ && stride_ == other.stride_) return *this;
        return copy_(other.clone());
      }
      cuda::copy(*this, other);
      return *this;
    }
#endif
    if (type() != other.type()) return copy_(other.cast(type()));
    const auto bytes = element_size(type());
    auto* dst = static_cast<unsigned char*>(storage_.host());
    auto* src = static_cast<const unsigned char*>(other.storage_.host());
    if (is_contiguous() && other.is_contiguous()) {
      std::memmove(dst + offset_*bytes, src + other.offset_*bytes, num_*bytes);
    } else if (storage_.shares(other.storage_)) {
      return copy_(other.clone());
    } else if (is_contiguous() && type() == DType::Float32) {
      cpu::unary(other, *this, [](float x) { return x; });
    } else if (shape_ == other.shape_) {
      // Concatenating gradients from attention heads interleaves short dense
      // spans. Decode coordinates once per span, including in strided views.
      IterationPlan plan(shape_, stride_, other.stride_);
      const auto& inner = plan.inner();
      const size_t width = inner.extent;
      dst += offset_ * bytes;
      src += other.offset_ * bytes;
      for (size_t row = 0; row < num_ / width; ++row) {
        auto [to, from] = plan.offsets(row);
        if (inner.left == 1 && inner.right == 1) {
          std::memcpy(dst + to*bytes, src + from*bytes, width*bytes);
        } else {
          for (size_t i = 0; i < width; ++i)
            std::memcpy(dst + (to + i*inner.left)*bytes, src + (from + i*inner.right)*bytes, bytes);
        }
      }
    } else {
      for (size_t i = 0; i < num_; ++i)
        std::memcpy(dst + offset_at(i)*bytes, src + other.offset_at(i)*bytes, bytes);
    }
    return *this;
  }

  void Tensor::add_(const Tensor& other, float alpha) const {
    if (device() != other.device() || type() != other.type() || shape_ != other.shape_)
      throw std::invalid_argument("add_ expects identical shape, device and dtype");
    require_writable(*this);
    storage_.mark_written();
#ifdef LT_WITH_CUDA
    if (device().is_cuda()) {
      if (is_integer(type())) throw std::invalid_argument("add_ requires floating-point inputs");
      if (storage_.shares(other.storage_) && (offset_ != other.offset_ || stride_ != other.stride_))
        return cuda::add_scaled(*this, other.clone(), alpha);
      return cuda::add_scaled(*this, other, alpha);
    }
#endif
    if (type() != DType::Float32 || !is_contiguous() || !other.is_contiguous() ||
        (storage_.shares(other.storage_) && offset_ != other.offset_)) {
      copy_(*this + other * Tensor(alpha));
      return;
    }
    float* dst = data();
    const float* src = other.data();
    constexpr size_t grain = 16384;
    parallel_detail::parallel_for(0, (num_ + grain - 1) / grain, [&](size_t block) {
      const auto end = std::min(num_, (block + 1) * grain);
      for (size_t i = block * grain; i < end; ++i) dst[i] += alpha * src[i];
    }, 2);
  }

  Tensor Tensor::scatter_(int dim, const Tensor& index, const Tensor& src) const {
    // 先检查一下尺寸
    if (dim < 0 || static_cast<size_t>(dim) >= shape_.size()) {
      throw std::runtime_error("dim out of range");
    }

    if (index.shape_ != src.shape_) {
      throw std::runtime_error("index and src must have same shape");
    }

    if (index.shape_.size() != shape_.size()) {
      throw std::runtime_error("rank mismatch");
    }

    for (size_t d = 0; d < shape_.size(); ++d) {
        if (d != static_cast<size_t>(dim) && index.shape_[d] != shape_[d]) {
            throw std::runtime_error("shape mismatch with *this");
        }
    }


    if (device() != index.device() || device() != src.device())
      throw std::invalid_argument("Scatter requires all tensors on one device");
    storage_.mark_written();
#ifdef LT_WITH_CUDA
    if (device().is_cuda()) {
      require_writable(*this);
      auto indices = storage_.shares(index.storage_) ? index.clone() : index;
      auto values = storage_.shares(src.storage_) ? src.clone() : src;
      cuda::scatter(*this, dim, indices, values.cast(type()));
      return *this;
    }
#endif
    for (size_t i = 0; i < src.num_; ++i) {
      shape_t coord = get_index(i, src.shape_);

      const size_t pos = index.offset_at(i);
      int64_t target;
      if (is_integer(index.type())) {
        target = index.storage_.read_int(pos);
      } else {
        const float value = index.storage_.read_float(pos);
        if (!(value >= 0 && value < shape_[dim]) || std::trunc(value) != value)
          throw std::runtime_error("Invalid scatter index");
        target = static_cast<int64_t>(value);
      }
      if (target < 0 || target >= shape_[dim]) {
          throw std::runtime_error("index value out of bounds");
      }

      coord[dim] = static_cast<size_t>(target);

      if (is_integer(type()) && is_integer(src.type()))
        storage_.write_int(get_offset(coord), src.storage_.read_int(src.offset_at(i)));
      else
        storage_.write_float(get_offset(coord), src.storage_.read_float(src.offset_at(i)));
    }

    return *this;
  }


  /*
    subscriptor
  */

  // Helper

  int slice_idx(int x, int n) {
      if (x < 0) {
          x += n;
      }

      if (x < 0) {
          return 0;
      }

      if (x > n) {
          return n;
      }

      return x;
  }

  Tensor Tensor::slice_h(const vec<slice_t>& slices) const {
    if (slices.size() > shape_.size() || slices.empty()) {
      throw std::runtime_error("Invalid slice dim");
    }
    shape_t new_shape = shape_;
    size_t new_offset = offset_;
    for (size_t i = 0; i < slices.size(); i++) {
      int beg = slice_idx(slices[i].first, shape_[i]);
      int end = slice_idx(slices[i].second, shape_[i]);
      if (beg >= end) {
        new_shape[i] = 0;
      } 
      else new_shape[i] = end - beg;
      new_offset += beg * stride_[i];
    }
    return Tensor(new_shape, stride_, new_offset, storage_);
  };

  Tensor Tensor::index_h(const veci& indices) const {
    if (indices.size() > shape_.size() || indices.empty()) {
      throw std::runtime_error("Invalid index dim");
    }
    shape_t new_shape = shape_t(shape_.begin() + indices.size(), shape_.end());
    stride_t new_stride = stride_t(stride_.begin() + indices.size(), stride_.end());
    size_t new_offset = offset_;
    for (size_t i = 0; i < indices.size(); i++) {
      int idx = indices[i];
      if (idx < 0) idx += shape_[i];
      if (idx < 0) {
        throw std::runtime_error("Invalid index");
      }
      if (idx >= shape_[i]) {
        throw std::runtime_error("Invalid index");
      }
      new_offset += idx * stride_[i];
    }
    return Tensor(new_shape, new_stride, new_offset, storage_);
  }

  Tensor Tensor::operator[](const vec<slice_t>& slices) const {
    return slice_h(slices);
  }

  Tensor Tensor::operator[](slice_t slice) const {
    return slice_h({slice});
  }

  Tensor Tensor::operator[](const veci& index) const {
    return index_h(index);
  }

  Tensor Tensor::operator[](int index) const {
    return index_h({index});
  }

  /*
    operators
  */
  
  static void require_float(const Tensor& x) {
    if (is_integer(x.type())) throw std::invalid_argument("Expected floating-point input");
  }

  template <class F>
  Tensor apply_unary_op(const Tensor& x, cuda::Unary kind, F op, float p = 0, float q = 0) {
    require_float(x);
    if (!x.device().is_cuda() && x.type() != DType::Float32)
      return apply_unary_op(x.as_float(), kind, op, p, q).cast(x.type());
    Tensor result = x.empty_like();
#ifdef LT_WITH_CUDA
    if (x.device().is_cuda()) {
      cuda::unary(x, result, kind, p, q);
      return result;
    }
#endif
    cpu::unary(x, result, op);
    return result;
  }

  template <class F>
  Tensor apply_binary_op(cuda::Binary kind, F op, const Tensor& lhs, const Tensor& rhs) {
#ifdef LT_WITH_CUDA
    if (lhs.device().is_cuda() || rhs.device().is_cuda()) {
      require_float(lhs);
      require_float(rhs);
      if (lhs.device() != rhs.device()) {
        bool left = lhs.device() == Device::CPU;
        const Tensor& scalar = left ? lhs : rhs;
        const Tensor& x = left ? rhs : lhs;
        if (scalar.device().is_cuda() || scalar.dim() != 0)
          throw std::invalid_argument("Cross-device operation");
        Tensor out = x.empty_like();
        cuda::scalar(x, out, kind, scalar.item(), left);
        return out;
      }
      if (lhs.type() != rhs.type()) {
        auto type = rhs.dim() == 0 ? lhs.type() : lhs.dim() == 0 ? rhs.type() : DType::Float32;
        return apply_binary_op(kind, op, lhs.as_float(), rhs.as_float()).cast(type);
      }
      if (lhs.get_shape() == rhs.get_shape()) {
        Tensor out = lhs.empty_like();
        cuda::binary(lhs, rhs, out, kind);
        return out;
      }
      const auto [a, b] = Tensor::broadcast(lhs, rhs);
      Tensor out = a.empty_like();
      cuda::binary(a, b, out, kind);
      return out;
    }
#endif
    if (lhs.device() != rhs.device()) throw std::invalid_argument("Cross-device operation");
    if (lhs.type() != DType::Float32 || rhs.type() != DType::Float32) {
      const auto out_type = lhs.type() == rhs.type() || rhs.dim() == 0 ? lhs.type() :
                            lhs.dim() == 0 ? rhs.type() : DType::Float32;
      return apply_binary_op(kind, op, lhs.as_float(), rhs.as_float()).cast(out_type);
    }
    if (lhs.get_shape() == rhs.get_shape()) {
      Tensor out(lhs.get_shape(), lhs.type(), lhs.device());
      if (lhs.is_contiguous() && rhs.is_contiguous()) {
        cpu::flat_binary(lhs, rhs, out, op);
        return out;
      }
      if (lhs.get_stride() == rhs.get_stride() && dense_permutation(lhs.get_shape(), lhs.get_stride())) {
        cpu::flat_binary(lhs, rhs, out, op);
        return Tensor(lhs.get_shape(), lhs.get_stride(), 0, out.get_storage());
      }
      cpu::binary(lhs, rhs, out, op);
      return out;
    }
    const auto [a, b] = Tensor::broadcast(lhs, rhs);
    Tensor out(a.get_shape(), a.type(), a.device());
    cpu::binary(a, b, out, op);
    return out;
  }

  Tensor Tensor::operator-() const {
    return apply_unary_op(*this, cuda::Unary::Neg, [](dtype d) {return -d;});
  }

  Tensor operator+(const Tensor& lhs, const Tensor& rhs) {
    return apply_binary_op(cuda::Binary::Add, [](dtype a, dtype b) { return a + b; }, lhs, rhs);
  }
  
  Tensor operator-(const Tensor& lhs, const Tensor& rhs) {
    return apply_binary_op(cuda::Binary::Sub, [](dtype a, dtype b) { return a - b; }, lhs, rhs);
  }

  Tensor operator*(const Tensor& lhs, const Tensor& rhs) {
    return apply_binary_op(cuda::Binary::Mul, [](dtype a, dtype b) { return a * b; }, lhs, rhs);
  }

  Tensor operator/(const Tensor& lhs, const Tensor& rhs) {
    return apply_binary_op(cuda::Binary::Div, [](dtype a, dtype b) { return a / b; }, lhs, rhs);
  }
  
  Tensor operator==(const Tensor& lhs, const Tensor& rhs) {
    return apply_binary_op(cuda::Binary::Eq, [](dtype a, dtype b) { return a == b ? 1.0f : 0.0f; }, lhs, rhs);
  }

  Tensor operator!=(const Tensor& lhs, const Tensor& rhs) {
    return apply_binary_op(cuda::Binary::Ne, [](dtype a, dtype b) { return a != b ? 1.0f : 0.0f; }, lhs, rhs);
  }

  Tensor operator<(const Tensor& lhs, const Tensor& rhs) {
    return apply_binary_op(cuda::Binary::Lt, [](dtype a, dtype b) { return a < b ? 1.0f : 0.0f; }, lhs, rhs);
  }

  Tensor operator<=(const Tensor& lhs, const Tensor& rhs) {
    return apply_binary_op(cuda::Binary::Le, [](dtype a, dtype b) { return a <= b ? 1.0f : 0.0f; }, lhs, rhs);
  }

  Tensor operator>=(const Tensor& lhs, const Tensor& rhs) {
    return apply_binary_op(cuda::Binary::Ge, [](dtype a, dtype b) { return a >= b ? 1.0f : 0.0f; }, lhs, rhs);
  }

  Tensor operator>(const Tensor& lhs, const Tensor& rhs) {
    return apply_binary_op(cuda::Binary::Gt, [](dtype a, dtype b) { return a > b ? 1.0f : 0.0f; }, lhs, rhs);
  }

  /*
    matrix multiplication
  */
  Tensor matmul_impl(const Tensor& lhs, const Tensor& rhs, bool reference) {
    if (lhs.type() != rhs.type() || lhs.device() != rhs.device())
      throw std::invalid_argument("Matmul expects matching device and dtype");
    require_float(lhs);
    if (lhs.device() == Device::CPU && lhs.type() != DType::Float32) return matmul(lhs.as_float(), rhs.as_float()).cast(lhs.type());
    if (lhs.dim() == 0 || rhs.dim() == 0) {
      throw std::runtime_error("matmul expects at least 1-D tensors");
    }

    if (lhs.device() == Device::CPU && lhs.dim() == 1 && rhs.dim() == 1) {
      if (lhs.shape_[0] != rhs.shape_[0]) {
        throw std::runtime_error("matmul shape mismatch");
      }

      dtype acc = 0;
      for (int i = 0; i < lhs.shape_[0]; ++i) {
        acc += lhs.data_at(i) * rhs.data_at(i);
      }
      return Tensor(acc);
    }

    auto gemm = kernels(lhs.device()).gemm;
#ifdef LT_WITH_CUDA
    if (reference) gemm = cuda::cublas_gemm;
#endif
    if (lhs.dim() == 2 && rhs.dim() == 2) {
      if (lhs.size(1) != rhs.size(0)) throw std::runtime_error("matmul shape mismatch");
      Tensor out({lhs.size(0), rhs.size(1)}, lhs.type(), lhs.device());
      gemm(lhs, rhs, out);
      return out;
    }

    Tensor lhs_mat = lhs;
    Tensor rhs_mat = rhs;

    if (lhs.dim() == 1) {
      lhs_mat = Tensor({1, lhs.shape_[0]}, {0, lhs.stride_[0]}, lhs.offset_, lhs.storage_);
    }
    if (rhs.dim() == 1) {
      rhs_mat = Tensor({rhs.shape_[0], 1}, {rhs.stride_[0], 0}, rhs.offset_, rhs.storage_);
    }

    int lhs_rank = lhs_mat.dim();
    int rhs_rank = rhs_mat.dim();
    int n = lhs_mat.shape_[lhs_rank - 2];
    int m = lhs_mat.shape_[lhs_rank - 1];
    int rhs_m = rhs_mat.shape_[rhs_rank - 2];
    int k = rhs_mat.shape_[rhs_rank - 1];

    if (m != rhs_m) {
      throw std::runtime_error("matmul shape mismatch");
    }

    shape_t lhs_batch(lhs_mat.shape_.begin(), lhs_mat.shape_.end() - 2);
    shape_t rhs_batch(rhs_mat.shape_.begin(), rhs_mat.shape_.end() - 2);
    shape_t batch_shape = infer_broadcast_shape(lhs_batch, rhs_batch);

    shape_t lhs_target = batch_shape;
    lhs_target.push_back(n);
    lhs_target.push_back(m);
    shape_t rhs_target = batch_shape;
    rhs_target.push_back(m);
    rhs_target.push_back(k);

    Tensor lhs_bc = lhs_mat.broadcast_to(lhs_target);
    Tensor rhs_bc = rhs_mat.broadcast_to(rhs_target);

    shape_t out_shape = batch_shape;
    out_shape.push_back(n);
    out_shape.push_back(k);
    Tensor out(out_shape, lhs.type(), lhs.device());
    gemm(lhs_bc, rhs_bc, out);

    if (lhs.dim() == 1) {
      out = out.squeeze(static_cast<int>(batch_shape.size()));
    }
    if (rhs.dim() == 1) {
      out = out.squeeze(out.dim() - 1);
    }

    return out;
  }

  Tensor matmul(const Tensor& lhs, const Tensor& rhs) {
    return matmul_impl(lhs, rhs, false);
  }

  Tensor cublas_matmul(const Tensor& lhs, const Tensor& rhs) {
    if (!lhs.device().is_cuda()) throw std::invalid_argument("cuBLAS requires CUDA tensors");
    return matmul_impl(lhs, rhs, true);
  }

  Tensor operator^(const Tensor& lhs, const Tensor& rhs) {
    return matmul(lhs, rhs);
  }

  /*
    other mathematical operations
  */
  Tensor Tensor::sign() const {
    return apply_unary_op(*this, cuda::Unary::Sign, [](dtype d) {if (d == 0) return 0; return (d > 0)? 1 : -1;});
  }

  Tensor Tensor::abs() const {
    return apply_unary_op(*this, cuda::Unary::Abs, [](dtype d) {return std::max(d, -d);});
  }
  Tensor abs(const Tensor& tensor) {
    return tensor.abs();
  }

  Tensor Tensor::sin() const {
    return apply_unary_op(*this, cuda::Unary::Sin, [](dtype d) {return std::sin(d);});
  }
  Tensor sin(const Tensor& tensor) {
    return tensor.sin();
  }

  Tensor Tensor::cos() const {
    return apply_unary_op(*this, cuda::Unary::Cos, [](dtype d) {return std::cos(d);});
  }
  Tensor cos(const Tensor& tensor) {
    return tensor.cos();
  }
  Tensor Tensor::tanh() const {
    if (device() == Device::CPU && is_contiguous() && type() == DType::Float32) {
      Tensor out(shape_, type(), device());
      cpu::tanh_contiguous(*this, out);
      return out;
    }
    return apply_unary_op(*this, cuda::Unary::Tanh, [](dtype d) {return std::tanh(d);});
  }
  Tensor tanh(const Tensor& tensor) {
    return tensor.tanh();
  }

  Tensor Tensor::clamp(dtype min, dtype max) const {
    return apply_unary_op(*this, cuda::Unary::Clamp, [min, max](dtype d) {return std::min(max, std::max(min, d));}, min, max);
  }

  Tensor clamp(const Tensor& tensor, dtype min, dtype max) {
    return tensor.clamp(min, max);
  }

  Tensor Tensor::log() const {
    return apply_unary_op(*this, cuda::Unary::Log, [](dtype d) {return std::log(d);});
  }

  Tensor log(const Tensor& tensor) {
    return tensor.log();
  }

  Tensor Tensor::exp() const {
    return apply_unary_op(*this, cuda::Unary::Exp, [](dtype d) {return std::exp(d);});
  }

  Tensor exp(const Tensor& tensor) {
    return tensor.exp();
  }

  Tensor Tensor::pow(dtype exponent) const {
    if (exponent == 2.f) return apply_unary_op(*this, cuda::Unary::Pow, [](float x) { return x*x; }, exponent);
    if (exponent == 1.f) return clone();
    return apply_unary_op(*this, cuda::Unary::Pow, [exponent](dtype d) {return std::pow(d, exponent);}, exponent);
  }

  Tensor pow(const Tensor& tensor, dtype exponent) {
    return tensor.pow(exponent);
  }

  Tensor Tensor::sqrt() const {
    return apply_unary_op(*this, cuda::Unary::Sqrt, [](dtype d) {return std::sqrt(d);});
  }

  Tensor sqrt(const Tensor& tensor) {
    return tensor.sqrt();
  }

  Tensor Tensor::sum(int dim, bool keepdims) const {
    dim = wrap_dim(dim, this->dim());

    require_float(*this);
    if (device() == Device::CPU && type() != DType::Float32) return as_float().sum(dim, keepdims).cast(type());
    Tensor out(reduction_shape(shape_, dim, keepdims), type(), device());
    kernels(device()).sum(*this, dim, out);
    return out;
  }

  Tensor sum(const Tensor& tensor, int dim, bool keepdims) {
    return tensor.sum(dim, keepdims);
  }

  std::pair<Tensor, Tensor> Tensor::max(int dim, bool keepdims) const {
    dim = wrap_dim(dim, this->dim());
    if (shape_[dim] == 0) {
      throw std::runtime_error("max expects non-empty reduction dim");
    }

    require_float(*this);
    if (device() == Device::CPU && type() != DType::Float32) {
      auto [values, indices] = as_float().max(dim, keepdims);
      return {values.cast(type()), indices};
    }
    shape_t out_shape = reduction_shape(shape_, dim, keepdims);
    Tensor values(out_shape, type(), device());
    Tensor indices(out_shape, device().is_cuda() ? DType::Int64 : DType::Float32, device());
    kernels(device()).maximum(*this, dim, values, indices);
    return {values, indices};
  }

  std::pair<Tensor, Tensor> max(const Tensor& tensor, int dim, bool keepdims) {
    return tensor.max(dim, keepdims);
  }

  Tensor Tensor::softmax(int dim) const {
    dim = wrap_dim(dim, this->dim());
    require_float(*this);
    if (device() == Device::CPU && type() != DType::Float32) return as_float().softmax(dim).cast(type());
    Tensor output(shape_, type(), device());
    kernels(device()).softmax(*this, dim, output);
    return output;
  }
  Tensor softmax(const Tensor& tensor, int dim) {
    return tensor.softmax(dim);
  }

  /*
    helper constructor
  */

  Tensor Tensor::ones_like() const {
    Tensor out = empty_like();
    out.fill_(1.f);
    return out;
  }
  Tensor Tensor::zeros_like() const {
    Tensor out = empty_like();
    out.fill_(0.f);
    return out;
  }
  Tensor Tensor::randn_like() const {
#ifdef LT_WITH_CUDA
    if (device().is_cuda()) {
      Tensor out = empty_like();
      cuda::randn(out);
      return out;
    }
#endif
    return randn(shape_).cast(type());
  }
  Tensor Tensor::empty_like() const {
    return Tensor(shape_, type(), device());
  }

  /*
    shape manipulation
  */

  // 这一部分的实现需要注意对连续性的分析，写了一个 check 函数
  Tensor Tensor::permute(veci p) const {
    if (p.size() > shape_.size()) throw std::runtime_error("permute: wrong dim");
    for (int& i : p) {
      if (i < 0) i += dim();
      if (i < 0 || i >= dim()) throw std::runtime_error("permute: invalid idx");
    }
    veci existed(dim(), 0);
    for (int i : p) {
      if (existed[i] == 1) throw std::runtime_error("permute: repeat idx");
      existed[i] = 1;
    }

    veci whole_perm;

    for (size_t i = 0; i < p.size(); i++) {
      whole_perm.push_back(p[i]);
    }

    for (int i = 0; i < dim(); i++) {
      if (existed[i] == 0) whole_perm.push_back(i);
    }

    shape_t new_shape(dim());
    stride_t new_stride(dim());

    for (int i = 0; i < dim(); i++) {
      new_shape[i] = shape_[whole_perm[i]];
      new_stride[i] = stride_[whole_perm[i]];
    }

    return Tensor(new_shape, new_stride, offset_, storage_);
  }

  Tensor Tensor::transpose(int dim1, int dim2) const {
    dim1 = wrap_dim(dim1, dim());
    dim2 = wrap_dim(dim2, dim());

    veci perm(dim());
    for (int i = 0; i < dim(); i++) {
      if (i == dim1) perm[i] = dim2;
      else if (i == dim2) perm[i] = dim1;
      else perm[i] = i;
    }
    return permute(perm);
  }

  Tensor Tensor::reshape(const shape_t& purposed_shape, bool copy) const {
    shape_t new_shape = infer_shape(purposed_shape, num_);

    if (!copy) {
      if (is_contiguous()) return Tensor(new_shape, compute_contiguous_stride(new_shape), offset_, storage_);
      if (auto strides = view_strides(shape_, stride_, new_shape))
        return Tensor(new_shape, *strides, offset_, storage_);
    }

    Tensor tmp = clone();
    return Tensor(new_shape, compute_contiguous_stride(new_shape), 0, tmp.storage_);
  }

  Tensor Tensor::view(const shape_t& purposed_shape) const {
    shape_t new_shape = infer_shape(purposed_shape, num_);
    if (!is_contiguous()) {
      if (auto strides = view_strides(shape_, stride_, new_shape))
        return Tensor(new_shape, *strides, offset_, storage_);
      throw std::runtime_error("View crosses non-contiguous axes, use reshape to copy");
    }
    return Tensor(new_shape, compute_contiguous_stride(new_shape), offset_, storage_);
  }

  Tensor Tensor::narrow(int dim, int start, int length, bool copy) const {
    dim = wrap_dim(dim, this->dim());
    if (length < 0) {
      throw std::runtime_error("invalid length");
    }

    int dim_size = shape_[dim];
    if (start < 0) {
      start += dim_size;
    }
    if (start < 0 || start > dim_size || length > dim_size - start) {
      throw std::runtime_error("narrow out of range");
    }

    shape_t new_shape = shape_;
    new_shape[dim] = length;
    Tensor out(new_shape, stride_, offset_ + start * stride_[dim], storage_);
    return copy ? out.clone() : out;
  }

  vec<Tensor> Tensor::chunk(int chunks, int dim) const {
    dim = wrap_dim(dim, this->dim());
    if (chunks <= 0) {
      throw std::runtime_error("invalid chunks");
    }

    int dim_size = shape_[dim];
    if (dim_size == 0) {
      vec<Tensor> outputs;
      outputs.reserve(chunks);
      for (int i = 0; i < chunks; ++i) {
        outputs.push_back(narrow(dim, 0, 0));
      }
      return outputs;
    }

    int chunk_size = (dim_size + chunks - 1) / chunks;
    return split(dim, chunk_size);
  }

  vec<Tensor> Tensor::split(int dim, int split_size) const {
    dim = wrap_dim(dim, this->dim());
    if (split_size < 0 || (split_size == 0 && shape_[dim] != 0)) {
      throw std::runtime_error("invalid split size");
    }

    vec<Tensor> outputs;
    int dim_size = shape_[dim];
    if (dim_size == 0) {
      outputs.push_back(narrow(dim, 0, 0));
      return outputs;
    }

    for (int start = 0; start < dim_size; start += split_size) {
      int length = std::min(split_size, dim_size - start);
      outputs.push_back(narrow(dim, start, length));
    }
    return outputs;
  }

  vec<Tensor> Tensor::split(int dim, veci split_sections) const {
    dim = wrap_dim(dim, this->dim());

    int total = 0;
    for (int length : split_sections) {
      if (length < 0) {
        throw std::runtime_error("invalid split size");
      }
      total += length;
    }
    if (total != shape_[dim]) {
      throw std::runtime_error("split sizes mismatch");
    }

    vec<Tensor> outputs;
    outputs.reserve(split_sections.size());
    int start = 0;
    for (int length : split_sections) {
      outputs.push_back(narrow(dim, start, length));
      start += length;
    }
    return outputs;
  }

  Tensor Tensor::stack(const vec<Tensor>& inputs, int dim) {
    if (inputs.empty()) {
      throw std::runtime_error("empty inputs");
    }

    int stack_dim = wrap_dim(dim, inputs[0].dim(), true);
    vec<Tensor> expanded;
    expanded.reserve(inputs.size());
    for (const Tensor& input : inputs) {
      expanded.push_back(input.unsqueeze(stack_dim));
    }
    return cat(expanded, stack_dim);
  }

  Tensor Tensor::cat(const vec<Tensor>& inputs, int dim) {
    if (inputs.empty()) {
      throw std::runtime_error("empty inputs");
    }

    dim = wrap_dim(dim, inputs[0].dim());
    shape_t out_shape = inputs[0].shape_;
    int cat_size = 0;

    for (const Tensor& input : inputs) {
      if (input.dim() != inputs[0].dim()) {
        throw std::runtime_error("rank mismatch");
      }
      for (int i = 0; i < input.dim(); ++i) {
        if (i != dim && input.shape_[i] != out_shape[i]) {
          throw std::runtime_error("shape mismatch");
        }
      }
      if (input.type() != inputs[0].type() || input.device() != inputs[0].device())
        throw std::invalid_argument("Concatenation requires matching dtype and device");
      if (cat_size > INT_MAX - input.shape_[dim]) throw std::overflow_error("Concatenation size overflow");
      cat_size += input.shape_[dim];
    }
    out_shape[dim] = cat_size;

    Tensor out(out_shape, inputs[0].type(), inputs[0].device());
    int dim_offset = 0;
    for (const Tensor& input : inputs) {
      out.narrow(dim, dim_offset, input.shape_[dim], false).copy_(input);
      dim_offset += input.shape_[dim];
    }
    return out;
  }

  Tensor Tensor::squeeze(int dim) const {
    dim = wrap_dim(dim, this->dim());
    if (shape_[dim] != 1) {
      throw std::runtime_error("cannot squeeze dim");
    }

    shape_t new_shape = shape_;
    stride_t new_stride = stride_;
    new_shape.erase(new_shape.begin() + dim);
    new_stride.erase(new_stride.begin() + dim);
    return Tensor(new_shape, new_stride, offset_, storage_);
  }

  Tensor Tensor::unsqueeze(int dim) const {
    dim = wrap_dim(dim, this->dim(), true);

    shape_t new_shape = shape_;
    stride_t new_stride = stride_;
    int inserted_stride = 1;
    if (dim < this->dim()) {
      inserted_stride = stride_[dim] * shape_[dim];
    }

    new_shape.insert(new_shape.begin() + dim, 1);
    new_stride.insert(new_stride.begin() + dim, inserted_stride);
    return Tensor(new_shape, new_stride, offset_, storage_);
  }

  Tensor Tensor::broadcast_to(const shape_t& shape) const {
    // 检查 shape
    for (int dim_size : shape) {
      if (dim_size < 0) {
        throw std::runtime_error("broadcast target shape dimensions must be non-negative");
      }
    }

    if (shape.size() < shape_.size()) {
      throw std::runtime_error("cannot broadcast to fewer dimensions");
    }

    stride_t new_stride(shape.size(), 0);
    int rank_offset = static_cast<int>(shape.size() - shape_.size());

    for (int out_dim = static_cast<int>(shape.size()) - 1; out_dim >= 0; --out_dim) {
      int in_dim = out_dim - rank_offset;
      int target_size = shape[out_dim];

      if (in_dim < 0) {
        new_stride[out_dim] = 0;
        continue;
      }

      int current_size = shape_[in_dim];
      if (current_size == target_size) {
        new_stride[out_dim] = stride_[in_dim];
      } else if (current_size == 1) {
        new_stride[out_dim] = 0;
      } else {
        throw std::runtime_error("shape is not broadcastable");
      }
    }

    return Tensor(shape, new_stride, offset_, storage_);
  }

  std::pair<Tensor, Tensor> Tensor::broadcast(const Tensor& lhs, const Tensor& rhs) {
    const auto out_shape = infer_broadcast_shape(lhs.shape_, rhs.shape_);
    return {lhs.broadcast_to(out_shape), rhs.broadcast_to(out_shape)};
  }

  vec<Tensor> Tensor::broadcast(const vec<Tensor>& tensors) {
    if (tensors.empty()) {
      throw std::runtime_error("broadcast expects at least one tensor");
    }

    shape_t out_shape;
    for (const Tensor& tensor : tensors) {
      out_shape = infer_broadcast_shape(out_shape, tensor.shape_);
    }

    vec<Tensor> outputs;
    outputs.reserve(tensors.size());
    for (const Tensor& tensor : tensors) {
      outputs.push_back(tensor.broadcast_to(out_shape));
    }
    return outputs;
  }



  /*
    helper constructors
  */
  Tensor to_singleton_tensor(dtype value, int dim) {
    if (dim < 0) {
      throw std::runtime_error("invalid dim");
    }
    return Tensor(shape_t(dim, 1), value);
  }

  Tensor ones(const shape_t& shape) {
    return Tensor(shape, 1.0f);
  }
  Tensor ones_like(const Tensor& ref) {
    return ref.ones_like();
  }

  Tensor zeros(const shape_t& shape) {
    return Tensor(shape, 0.0f);
  }
  Tensor zeros_like(const Tensor& ref) {
    return ref.zeros_like();
  }

  Tensor randn(const shape_t& shape) {
    return Tensor(shape, []() {
      return random::randn(random::mt19937_rng, 0.0f, 1.0f);
    });
  }
  Tensor randn_like(const Tensor& ref) {
    return ref.randn_like();
  }

  Tensor empty(const shape_t& shape) {
    return Tensor(shape);
  }
  Tensor empty_like(const Tensor& ref) {
    return ref.empty_like();
  }

  Tensor arange(dtype start, dtype end, dtype step) {
    if (step == 0) {
      throw std::runtime_error("step must be non-zero");
    }

    vec<dtype> data;
    if (step > 0) {
      for (dtype value = start; value < end; value += step) {
        data.push_back(value);
      }
    } else {
      for (dtype value = start; value > end; value += step) {
        data.push_back(value);
      }
    }

    return Tensor({static_cast<int>(data.size())}, data);
  }

  Tensor range(dtype start, dtype end, dtype step) {
    if (step == 0) {
      throw std::runtime_error("step must be non-zero");
    }

    vec<dtype> data;
    if (step > 0) {
      for (dtype value = start; value <= end; value += step) {
        data.push_back(value);
      }
    } else {
      for (dtype value = start; value >= end; value += step) {
        data.push_back(value);
      }
    }

    return Tensor({static_cast<int>(data.size())}, data);
  }

  Tensor linspace(dtype start, dtype end, int num_steps) {
    if (num_steps < 0) {
      throw std::runtime_error("num_steps must be non-negative");
    }

    Tensor out(shape_t{num_steps});
    if (num_steps == 0) {
      return out;
    }
    if (num_steps == 1) {
      out.data_at(0) = start;
      return out;
    }

    dtype step = (end - start) / static_cast<dtype>(num_steps - 1);
    for (int i = 0; i < num_steps; ++i) {
      out.data_at(i) = start + step * static_cast<dtype>(i);
    }
    out.data_at(num_steps - 1) = end;
    return out;
  }

  /*
    Week3 adds-on
  */
  Tensor Tensor::mean(int dim, bool keepdims) const {
    require_float(*this);
    if (device() == Device::CPU && type() != DType::Float32) return as_float().mean(dim, keepdims).cast(type());
    dim = wrap_dim(dim, this->dim());
    if (shape_[dim] == 0) {
      throw std::runtime_error("mean expects non-empty reduction dim");
    }
#ifdef LT_WITH_CUDA
    if (device().is_cuda()) {
      Tensor out(reduction_shape(shape_, dim, keepdims), type(), device());
      cuda::mean(*this, dim, out);
      return out;
    }
#endif
    return sum(dim, keepdims) / Tensor(static_cast<dtype>(shape_[dim]));
  }

  Tensor Tensor::var(int dim, bool keepdims, bool unbiased) const {
    dim = wrap_dim(dim, this->dim());
    if (shape_[dim] == 0) {
      throw std::runtime_error("var expects non-empty reduction dim");
    }

    require_float(*this);
    if (device() == Device::CPU && type() != DType::Float32) return as_float().var(dim, keepdims, unbiased).cast(type());
#ifdef LT_WITH_CUDA
    if (device().is_cuda()) {
      Tensor out(reduction_shape(shape_, dim, keepdims), type(), device());
      cuda::variance(*this, dim, unbiased, out);
      return out;
    }
#endif
    Tensor mean_values = mean(dim, true);
    Tensor diff = *this - mean_values;
    Tensor variance_sum = (diff * diff).sum(dim, keepdims);
    dtype denom = static_cast<dtype>(shape_[dim] - (unbiased ? 1 : 0));

    if (denom <= 0) {
      for (int i = 0; i < variance_sum.numel(); ++i) {
        variance_sum.data_at(i) = std::numeric_limits<dtype>::quiet_NaN();
      }
      return variance_sum;
    }

    return variance_sum / Tensor(denom);
  }

  Tensor Tensor::unfold2d(
    int kernel_height,
    int kernel_width,
    int padding_top,
    int padding_left,
    int output_height,
    int output_width
  ) const {
    if (dim() != 4) {
      throw std::runtime_error("unfold2d expects a 4D NCHW tensor");
    }
    if (
      kernel_height <= 0 || kernel_width <= 0
      || padding_top < 0 || padding_left < 0
      || output_height <= 0 || output_width <= 0
    ) {
      throw std::runtime_error("unfold2d received invalid dimensions");
    }

    int batches = shape_[0];
    int channels = shape_[1];
    int input_height = shape_[2];
    int input_width = shape_[3];
    int locations = compute_numel({output_height, output_width});
    int patch_size = compute_numel({kernel_height, kernel_width, channels});
    require_float(*this);
    if (device() == Device::CPU && type() != DType::Float32)
      return as_float().unfold2d(kernel_height, kernel_width, padding_top, padding_left,
                                 output_height, output_width).cast(type());
#ifdef LT_WITH_CUDA
    if (device().is_cuda()) {
      Tensor output({batches, locations, patch_size}, type(), device());
      cuda::patches(contiguous(), output, kernel_height, kernel_width, padding_top, padding_left,
                    output_height, output_width, false);
      return output;
    }
#endif
    Tensor output({batches, locations, patch_size}, 0.0f);

    parallel_detail::parallel_for(
      0,
      static_cast<size_t>(output.numel()),
      [&](size_t flat_index) {
        int patch_index = static_cast<int>(flat_index % patch_size);
        int location = static_cast<int>((flat_index / patch_size) % locations);
        int batch = static_cast<int>(flat_index / (patch_size * locations));

        int kernel_x = patch_index % kernel_width;
        int kernel_y = (patch_index / kernel_width) % kernel_height;
        int channel = patch_index / (kernel_width * kernel_height);
        int output_x = location % output_width;
        int output_y = location / output_width;
        int input_y = output_y + kernel_y - padding_top;
        int input_x = output_x + kernel_x - padding_left;

        if (
          input_y >= 0 && input_y < input_height
          && input_x >= 0 && input_x < input_width
        ) {
          size_t input_index = (
            ((batch * channels + channel) * input_height + input_y)
            * input_width + input_x
          );
          output.data_at(static_cast<int>(flat_index)) = data_at(input_index);
        }
      }
    );
    return output;
  }

  Tensor Tensor::fold2d(
    int output_height,
    int output_width,
    int kernel_height,
    int kernel_width,
    int padding_top,
    int padding_left
  ) const {
    if (dim() != 3) {
      throw std::runtime_error("fold2d expects a 3D column tensor");
    }
    if (
      output_height <= 0 || output_width <= 0
      || kernel_height <= 0 || kernel_width <= 0
      || padding_top < 0 || padding_left < 0
    ) {
      throw std::runtime_error("fold2d received invalid dimensions");
    }

    int batches = shape_[0];
    int locations = shape_[1];
    int patch_size = shape_[2];
    int kernel_area = compute_numel({kernel_height, kernel_width});
    if (locations != compute_numel({output_height, output_width}) || patch_size % kernel_area != 0) {
      throw std::runtime_error("fold2d column shape is incompatible with output");
    }

    int channels = patch_size / kernel_area;
    require_float(*this);
    if (device() == Device::CPU && type() != DType::Float32)
      return as_float().fold2d(output_height, output_width, kernel_height, kernel_width,
                               padding_top, padding_left).cast(type());
#ifdef LT_WITH_CUDA
    if (device().is_cuda()) {
      Tensor output({batches, channels, output_height, output_width}, type(), device());
      cuda::patches(contiguous(), output, kernel_height, kernel_width, padding_top, padding_left,
                    output_height, output_width, true);
      return output;
    }
#endif
    Tensor output({batches, channels, output_height, output_width}, 0.0f);
    parallel_detail::parallel_for(
      0,
      static_cast<size_t>(output.numel()),
      [&](size_t flat_index) {
        int output_x = static_cast<int>(flat_index % output_width);
        int output_y = static_cast<int>((flat_index / output_width) % output_height);
        int channel = static_cast<int>(
          (flat_index / (output_width * output_height)) % channels
        );
        int batch = static_cast<int>(
          flat_index / (output_width * output_height * channels)
        );

        dtype sum = 0.0f;
        for (int kernel_y = 0; kernel_y < kernel_height; ++kernel_y) {
          int patch_y = output_y + padding_top - kernel_y;
          if (patch_y < 0 || patch_y >= output_height) {
            continue;
          }
          for (int kernel_x = 0; kernel_x < kernel_width; ++kernel_x) {
            int patch_x = output_x + padding_left - kernel_x;
            if (patch_x < 0 || patch_x >= output_width) {
              continue;
            }
            int location = patch_y * output_width + patch_x;
            int patch_index = (
              (channel * kernel_height + kernel_y) * kernel_width + kernel_x
            );
            int column_index = (
              (batch * locations + location) * patch_size + patch_index
            );
            sum += data_at(column_index);
          }
        }
        output.data_at(static_cast<int>(flat_index)) = sum;
      }
    );
    return output;
  }
};
