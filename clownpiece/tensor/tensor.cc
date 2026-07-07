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

  dtype& Tensor::data_at(int index) const {
    // 纯空
    if (storage_.data == nullptr) {
      throw std::runtime_error("access to empty tensor");
    }
    // 标量
    if (shape_.size() == 0) {
      return storage_[offset_];
    }
    stride_t logic_stride;
    size_t cnt = num_;
    for (size_t i = 0; i < shape_.size(); i++) {
      cnt /= shape_[i];
      logic_stride.push_back(cnt);
    }
    shape_t coor(shape_.size(), 0);
    for (size_t i = 0; i < shape_.size(); i++) {
      coor[i] = (index / logic_stride[i]) % shape_[i];
    }
    size_t ans = offset_;
    for (size_t i = 0; i < shape_.size(); i++) {
      ans += coor[i] * stride_[i];
    }
    return storage_[ans];
  }

  // 这个实现似乎其实比较慢，可以改进

  /*
    constructors and assignments
  */
  Tensor::Tensor() = default;
  Tensor::Tensor(dtype value): offset_(0), shape_{}, stride_{}, num_(1) {
    storage_ = Storage(1, value);
  }
  Tensor::Tensor(const shape_t& shape):offset_(0), shape_(shape), stride_{} {
    size_t cnt = 1;
    for (size_t i : shape) {
      cnt *= i;
    }
    num_ = cnt;
    storage_ = Storage(cnt);

    if (shape.size()) {
      for (int i = 0; i <= shape.size() - 1; i++) {
        cnt /= shape[i];
        stride_.push_back(cnt);
      }
    }
  }
  Tensor::Tensor(const shape_t& shape, dtype value): offset_(0), shape_(shape), stride_{} {
    size_t cnt = 1;
    for (size_t i : shape) {
      cnt *= i;
    }
    num_ = cnt;
    storage_ = Storage(cnt, value);
    if (shape.size()) {
      for (int i = 0; i <= shape.size() - 1; i++) {
        cnt /= shape[i];
        stride_.push_back(cnt);
      }
    }
  }
  Tensor::Tensor(const shape_t& shape, std::function<dtype()> generator): offset_(0), shape_(shape), stride_{} {
    size_t cnt = 1;
    for (size_t i : shape) {
      cnt *= i;
    }
    num_ = cnt;
    storage_ = Storage(cnt, generator);
    if (shape.size()) {
      for (int i = 0; i <= shape.size() - 1; i++) {
        cnt /= shape[i];
        stride_.push_back(cnt);
      }
    }
  }
  Tensor::Tensor(const shape_t& shape, const vec<dtype>& data): offset_(0), shape_(shape), stride_{} {
    size_t cnt = 1;
    for (size_t i : shape) {
      cnt *= i;
    }
    num_ = cnt;
    if (data.size() != cnt) {
      throw std::runtime_error("wrong data dim");
    }
    storage_ = Storage(data);
    if (shape.size()) {
      for (int i = 0; i <= shape.size() - 1; i++) {
        cnt /= shape[i];
        stride_.push_back(cnt);
      }
    }
  }
  Tensor::Tensor(const shape_t& shape, const stride_t& stride, int offset, Storage storage): 
   shape_(shape), stride_(stride), offset_(offset), storage_(storage) {
      size_t cnt = 1;
      for (size_t i : shape) {
        cnt *= i;
      }
      num_ = cnt;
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
    if (shape_ != shape_t()) {
      throw std::runtime_error("Invalid for non-scalar tensor");
    }
    storage_ = Storage(1, value);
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
    if (shape_ != shape_t()) {
      throw std::runtime_error("Invalid for non-scalar tensor");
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
    if (dim > shape_.size()) {
      throw std::out_of_range("dim out of range");
    }
    return shape_[dim - 1];
  }

  bool Tensor::is_contiguous_real() const {
    if (shape_.size() <= 1) return true;
    bool flag = true;
    for (int i = 0; i < shape_.size() - 1; i++) {
      if (stride_[i] <= stride_[i + 1]) flag = false;
    }
    return flag;
  }

  bool Tensor::is_contiguous() const {
    return is_con;
  }


  /*
    clone, make contiguous, copy_ and scatter
  */
  Tensor Tensor::clone() const {}

  Tensor Tensor::contiguous() const {}

  Tensor Tensor::copy_(const Tensor& other) const {}

  Tensor Tensor::scatter_(int dim, const Tensor& index, const Tensor& src) const {}


  /*
    subscriptor
  */

  Tensor Tensor::operator[](const vec<slice_t>& slices) const {}

  Tensor Tensor::operator[](slice_t slice) const {}

  Tensor Tensor::operator[](const veci& index) const {}

  Tensor Tensor::operator[](int index) const {}

  /*
    operators
  */
  Tensor Tensor::operator-() const {}

  Tensor operator+(const Tensor& lhs, const Tensor& rhs) {}
  
  Tensor operator-(const Tensor& lhs, const Tensor& rhs) {}

  Tensor operator*(const Tensor& lhs, const Tensor& rhs) {}

  Tensor operator/(const Tensor& lhs, const Tensor& rhs) {}
  
  Tensor operator==(const Tensor& lhs, const Tensor& rhs) {
    return true;
  }

  Tensor operator!=(const Tensor& lhs, const Tensor& rhs) {}
  Tensor operator<(const Tensor& lhs, const Tensor& rhs) {}

  Tensor operator<=(const Tensor& lhs, const Tensor& rhs) {}

  Tensor operator>=(const Tensor& lhs, const Tensor& rhs) {}

  Tensor operator>(const Tensor& lhs, const Tensor& rhs) {}

  /*
    matrix multiplication
  */
  Tensor matmul(const Tensor& lhs, const Tensor& rhs) {}

  Tensor operator^(const Tensor& lhs, const Tensor& rhs) {
  }

  /*
    other mathematical operations
  */
  Tensor Tensor::sign() const {}

  Tensor Tensor::abs() const {}
  Tensor abs(const Tensor& tensor) {}

  Tensor Tensor::sin() const {}
  Tensor sin(const Tensor& tensor) {}

  Tensor Tensor::cos() const {}
  Tensor cos(const Tensor& tensor) {}
  Tensor Tensor::tanh() const {}
  Tensor tanh(const Tensor& tensor) {}

  Tensor Tensor::clamp(dtype min, dtype max) const {}

  Tensor clamp(const Tensor& tensor, dtype min, dtype max) {}

  Tensor Tensor::log() const {}

  Tensor log(const Tensor& tensor) {}

  Tensor Tensor::exp() const {}

  Tensor exp(const Tensor& tensor) {}

  Tensor Tensor::pow(dtype exponent) const {}

  Tensor pow(const Tensor& tensor, dtype exponent) {}

  Tensor Tensor::sqrt() const {}

  Tensor sqrt(const Tensor& tensor) {}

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

  Tensor Tensor::permute(veci p) const {}

  Tensor Tensor::transpose(int dim1, int dim2) const {}

  Tensor Tensor::reshape(const shape_t& purposed_shape, bool copy) const {}

  Tensor Tensor::view(const shape_t& purposed_shape) const {}

  Tensor Tensor::narrow(int dim, int start, int length, bool copy) const {}

  vec<Tensor> Tensor::chunk(int chunks, int dim) const {}

  vec<Tensor> Tensor::split(int dim, int split_size) const {}
  vec<Tensor> Tensor::split(int dim, veci split_sections) const {}

  Tensor Tensor::stack(const vec<Tensor>& inputs, int dim) {}

  Tensor Tensor::cat(const vec<Tensor>& inputs, int dim) {}

  Tensor Tensor::squeeze(int dim) const {}

  Tensor Tensor::unsqueeze(int dim) const {}

  Tensor Tensor::broadcast_to(const shape_t& shape) const {}

  std::pair<Tensor, Tensor> Tensor::broadcast(const Tensor& lhs, const Tensor& rhs) {}
  vec<Tensor> Tensor::broadcast(const vec<Tensor>& tensors) {}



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
