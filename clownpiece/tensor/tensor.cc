#include "meta.h"
#include <cstddef>
#include <memory>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
#include "tensor.h"
#include <cmath>
#include <stdexcept>
#include <string>
#include <algorithm>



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

  int print_tensor_data_recursive(std::ostream& os, const Tensor& tensor, int dim_index, int data_index, std::string prefix) {
    if (tensor.dim() == 0) {
      if (tensor.numel() == 0)
        os << "[]";
      else
        os << tensor.data_at(0);
      return 0;
    }
    os << "[";
    if (dim_index == tensor.dim() - 1 || tensor.dim() == 0) {
      for (int i = 0; i < tensor.size(dim_index); ++i) {
        os << tensor.data_at(data_index++);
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
    print_tensor_data_recursive(os, tensor, 0, 0, prefix + " ");
    os << "\n  }\n)\n";
    return os;
  }

  /*
    Begin your implement here !
  */

  size_t compute_numel(const shape_t& shape) {
    size_t numel = 1;
    for (int dim : shape) {
      if (dim < 0) {
        throw std::runtime_error("shape dimensions must be non-negative");
      }
      numel *= static_cast<size_t>(dim);
    }
    return numel;
  }

  stride_t compute_contiguous_stride(const shape_t& shape) {
    stride_t stride(shape.size(), 1);
    int running_stride = 1;
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
      stride[i] = running_stride;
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
        if (coord[d] >= shape_[d]) {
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
    if (storage_.data == nullptr) {
      throw std::runtime_error("access to empty tensor");
    }
    return storage_[offset_at(index)];
  }

  /*
    constructors and assignments
  */
  Tensor::Tensor(): shape_{}, stride_{}, offset_(0), storage_(), is_con(true), num_(0) {}
  Tensor::Tensor(dtype value): shape_{}, stride_{}, offset_(0), storage_(), is_con(true), num_(1) {
    storage_ = Storage(1, value);
  }
  Tensor::Tensor(const shape_t& shape): shape_(shape), stride_(compute_contiguous_stride(shape)), offset_(0), storage_(), is_con(true), num_(compute_numel(shape)) {
    storage_ = Storage(num_);
  }
  Tensor::Tensor(const shape_t& shape, dtype value): shape_(shape), stride_(compute_contiguous_stride(shape)), offset_(0), storage_(), is_con(true), num_(compute_numel(shape)) {
    storage_ = Storage(num_, value);
  }
  Tensor::Tensor(const shape_t& shape, std::function<dtype()> generator): shape_(shape), stride_(compute_contiguous_stride(shape)), offset_(0), storage_(), is_con(true), num_(compute_numel(shape)) {
    storage_ = Storage(num_, generator);
  }
  Tensor::Tensor(const shape_t& shape, const vec<dtype>& data): shape_(shape), stride_(compute_contiguous_stride(shape)), offset_(0), storage_(), is_con(true), num_(compute_numel(shape)) {
    if (data.size() != num_) {
      throw std::runtime_error("wrong data dim");
    }
    storage_ = Storage(data);
  }
  Tensor::Tensor(const shape_t& shape, const stride_t& stride, int offset, Storage storage): 
   shape_(shape), stride_(stride), offset_(offset), storage_(storage), is_con(true), num_(0) {
      if (stride.size() != shape.size()) {
        throw std::runtime_error("shape and stride rank mismatch");
      }
      num_ = compute_numel(shape);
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
    data_at(0) = value;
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

    return (data_at(0));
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
    if (dim < 0 || dim >= shape_.size()) {
      throw std::out_of_range("dim out of range");
    }
    return shape_[dim];
  }

  bool Tensor::is_contiguous_real() const {
    int expected_stride = 1;
    for (int i = shape_.size() - 1; i >= 0; i--) {
      if (stride_[i] != expected_stride) {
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
    Tensor out(shape_);

    for (size_t i = 0; i < num_; ++i) {
        out.data_at(i) = data_at(i);
    }

    return out;
  }

  Tensor Tensor::contiguous() const {
    if (is_contiguous()) return *this;
    return clone();
  }

  Tensor Tensor::copy_(const Tensor& other) const {
    if (num_ != other.num_) throw std::runtime_error("mismatch numel");
    for (int i = 0; i < num_; i++) {
      data_at(i) = other.data_at(i);
    }
    return *this;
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


    for (size_t i = 0; i < src.num_; ++i) {
      shape_t coord = get_index(i, src.shape_);

      int target = static_cast<int>(index.data_at(i));
      if (target < 0 || static_cast<size_t>(target) >= shape_[dim]) {
          throw std::runtime_error("index value out of bounds");
      }

      coord[dim] = static_cast<size_t>(target);

      storage_[get_offset(coord)] = src.data_at(i);
    }

    return *this;
  }


  /*
    subscriptor
  */

  // Helper

  size_t slice_idx(int x, size_t n) {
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
    if (slices.size() > dim() || slices.size() <= 0) {
      throw std::runtime_error("Invalid slice dim");
    }
    shape_t new_shape = shape_;
    size_t new_offset = offset_;
    for (int i = 0; i < slices.size(); i++) {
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
    if (indices.size() > dim() || indices.size() == 0) {
      throw std::runtime_error("Invalid index dim");
    }
    shape_t new_shape = shape_t(shape_.begin() + indices.size(), shape_.end());
    stride_t new_stride = stride_t(stride_.begin() + indices.size(), stride_.end());
    size_t new_offset = offset_;
    for (int i = 0; i < indices.size(); i++) {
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
  
  Tensor Tensor::operator-() const {
    return apply_unary_op([](dtype d) {return -d;});
  }

  Tensor operator+(const Tensor& lhs, const Tensor& rhs) {
    return apply_binary_op([](dtype a, dtype b) { return a + b; }, lhs, rhs);
  }
  
  Tensor operator-(const Tensor& lhs, const Tensor& rhs) {
    return apply_binary_op([](dtype a, dtype b) { return a - b; }, lhs, rhs);
  }

  Tensor operator*(const Tensor& lhs, const Tensor& rhs) {
    return apply_binary_op([](dtype a, dtype b) { return a * b; }, lhs, rhs);
  }

  Tensor operator/(const Tensor& lhs, const Tensor& rhs) {
    return apply_binary_op([](dtype a, dtype b) { return a / b; }, lhs, rhs);
  }
  
  Tensor operator==(const Tensor& lhs, const Tensor& rhs) {
    return apply_binary_op([](dtype a, dtype b) { return a == b ? 1.0f : 0.0f; }, lhs, rhs);
  }

  Tensor operator!=(const Tensor& lhs, const Tensor& rhs) {
    return apply_binary_op([](dtype a, dtype b) { return a != b ? 1.0f : 0.0f; }, lhs, rhs);
  }

  Tensor operator<(const Tensor& lhs, const Tensor& rhs) {
    return apply_binary_op([](dtype a, dtype b) { return a < b ? 1.0f : 0.0f; }, lhs, rhs);
  }

  Tensor operator<=(const Tensor& lhs, const Tensor& rhs) {
    return apply_binary_op([](dtype a, dtype b) { return a <= b ? 1.0f : 0.0f; }, lhs, rhs);
  }

  Tensor operator>=(const Tensor& lhs, const Tensor& rhs) {
    return apply_binary_op([](dtype a, dtype b) { return a >= b ? 1.0f : 0.0f; }, lhs, rhs);
  }

  Tensor operator>(const Tensor& lhs, const Tensor& rhs) {
    return apply_binary_op([](dtype a, dtype b) { return a > b ? 1.0f : 0.0f; }, lhs, rhs);
  }

  /*
    matrix multiplication
  */
  Tensor matmul(const Tensor& lhs, const Tensor& rhs) {}

  Tensor operator^(const Tensor& lhs, const Tensor& rhs) {
  }

  /*
    other mathematical operations
  */
  Tensor Tensor::sign() const {
    return apply_unary_op([](dtype d) {if (d == 0) return 0; return (d > 0)? 1 : -1;});
  }

  Tensor Tensor::abs() const {
    return apply_unary_op([](dtype d) {return std::max(d, -d);});
  }
  Tensor abs(const Tensor& tensor) {
    return apply_unary_op(tensor, [](dtype d) {return std::max(d, -d);});
  }

  Tensor Tensor::sin() const {
    return apply_unary_op([](dtype d) {return std::sin(d);});
  }
  Tensor sin(const Tensor& tensor) {
    return apply_unary_op(tensor, [](dtype d) {return std::sin(d);});
  }

  Tensor Tensor::cos() const {
    return apply_unary_op([](dtype d) {return std::cos(d);});
  }
  Tensor cos(const Tensor& tensor) {
    return apply_unary_op(tensor, [](dtype d) {return std::cos(d);});
  }
  Tensor Tensor::tanh() const {
    return apply_unary_op([](dtype d) {return std::tanh(d);});
  }
  Tensor tanh(const Tensor& tensor) {
    return apply_unary_op(tensor, [](dtype d) {return std::tanh(d);});
  }

  Tensor Tensor::clamp(dtype min, dtype max) const {
    return apply_unary_op([min, max](dtype d) {return std::min(max, std::max(min, d));});
  }

  Tensor clamp(const Tensor& tensor, dtype min, dtype max) {
    return apply_unary_op(tensor, [min, max](dtype d) {return std::min(max, std::max(min, d));});
  }

  Tensor Tensor::log() const {
    return apply_unary_op([](dtype d) {return std::log(d);});
  }

  Tensor log(const Tensor& tensor) {
    return apply_unary_op(tensor, [](dtype d) {return std::log(d);});
  }

  Tensor Tensor::exp() const {
    return apply_unary_op([](dtype d) {return std::exp(d);});
  }

  Tensor exp(const Tensor& tensor) {
    return apply_unary_op(tensor, [](dtype d) {return std::exp(d);});
  }

  Tensor Tensor::pow(dtype exponent) const {
    return apply_unary_op([exponent](dtype d) {return std::pow(d, exponent);});
  }

  Tensor pow(const Tensor& tensor, dtype exponent) {
    return apply_unary_op(tensor, [exponent](dtype d) {return std::pow(d, exponent);});
  }

  Tensor Tensor::sqrt() const {
    return apply_unary_op([](dtype d) {return std::sqrt(d);});
  }

  Tensor sqrt(const Tensor& tensor) {
    return apply_unary_op(tensor, [](dtype d) {return std::sqrt(d);});
  }

  Tensor Tensor::sum(int dim, bool keepdims) const {}

  Tensor sum(const Tensor& tensor, int dim, bool keepdims) {}

  std::pair<Tensor, Tensor> Tensor::max(int dim, bool keepdims) const {}

  std::pair<Tensor, Tensor> max(const Tensor& tensor, int dim, bool keepdims) {}

  Tensor Tensor::softmax(int dim) const {}
  Tensor softmax(const Tensor& tensor, int dim) {}

  /*
    helper constructor
  */

  Tensor Tensor::ones_like() const {}
  Tensor Tensor::zeros_like() const {}
  Tensor Tensor::randn_like() const {}
  Tensor Tensor::empty_like() const {}

  /*
    shape manipulation
  */

  // 这一部分的实现需要注意对连续性的分析，写了一个 check 函数
  Tensor Tensor::permute(veci p) const {
    if (p.size() > dim()) throw std::runtime_error("permute: wrong dim");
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

    for (int i = 0; i < p.size(); i++) {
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

    if (!copy && is_contiguous()) {
      return Tensor(new_shape, compute_contiguous_stride(new_shape), offset_, storage_);
    }

    Tensor tmp = clone();
    return Tensor(new_shape, compute_contiguous_stride(new_shape), 0, tmp.storage_);
  }

  Tensor Tensor::view(const shape_t& purposed_shape) const {
    if (!is_contiguous()) {
      throw std::runtime_error("view needs contiguous tensor");
    }

    shape_t new_shape = infer_shape(purposed_shape, num_);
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
    if (start < 0 || start > dim_size || start + length > dim_size) {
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
      cat_size += input.shape_[dim];
    }
    out_shape[dim] = cat_size;

    Tensor out(out_shape);
    int dim_offset = 0;
    for (const Tensor& input : inputs) {
      for (size_t i = 0; i < input.num_; ++i) {
        shape_t coord = get_index(i, input.shape_);
        coord[dim] += dim_offset;
        out.storage_[out.get_offset(coord)] = input.data_at(i);
      }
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
    shape_t out_shape;
    int out_rank = std::max(lhs.dim(), rhs.dim());
    out_shape.resize(out_rank);

    for (int i = 0; i < out_rank; ++i) {
      int lhs_dim = static_cast<int>(lhs.shape_.size()) - out_rank + i;
      int rhs_dim = static_cast<int>(rhs.shape_.size()) - out_rank + i;
      int lhs_size = lhs_dim < 0 ? 1 : lhs.shape_[lhs_dim];
      int rhs_size = rhs_dim < 0 ? 1 : rhs.shape_[rhs_dim];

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

    return {lhs.broadcast_to(out_shape), rhs.broadcast_to(out_shape)};
  }

  vec<Tensor> Tensor::broadcast(const vec<Tensor>& tensors) {
    if (tensors.empty()) {
      throw std::runtime_error("broadcast expects at least one tensor");
    }

    shape_t out_shape;
    for (const Tensor& tensor : tensors) {
      int out_rank = std::max(static_cast<int>(out_shape.size()), tensor.dim());
      shape_t next_shape(out_rank, 1);

      for (int i = 0; i < out_rank; ++i) {
        int current_dim = static_cast<int>(out_shape.size()) - out_rank + i;
        int tensor_dim = tensor.dim() - out_rank + i;
        int current_size = current_dim < 0 ? 1 : out_shape[current_dim];
        int tensor_size = tensor_dim < 0 ? 1 : tensor.shape_[tensor_dim];

        if (current_size == tensor_size) {
          next_shape[i] = current_size;
        } else if (current_size == 1) {
          next_shape[i] = tensor_size;
        } else if (tensor_size == 1) {
          next_shape[i] = current_size;
        } else {
          throw std::runtime_error("shapes are not broadcastable");
        }
      }

      out_shape = next_shape;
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
  Tensor to_singleton_tensor(dtype value, int dim) {}

  Tensor ones(const shape_t& shape) {}
  Tensor ones_like(const Tensor& ref) {}

  Tensor zeros(const shape_t& shape) {}
  Tensor zeros_like(const Tensor& ref) {}

  Tensor randn(const shape_t& shape) {}
  Tensor randn_like(const Tensor& ref) {}

  Tensor empty(const shape_t& shape) {}
  Tensor empty_like(const Tensor& ref) {}

  Tensor arange(dtype start, dtype end, dtype step) {}

  Tensor range(dtype start, dtype end, dtype step) {}

  Tensor linspace(dtype start, dtype end, int num_steps) {}
  
  /*
    Week3 adds-on
  */
  Tensor Tensor::mean(int dim, bool keepdims) const {}

  Tensor Tensor::var(int dim, bool keepdims, bool unbiased) const {}
};
