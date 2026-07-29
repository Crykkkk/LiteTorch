#include <cstddef>
#ifndef TENSOR_H
#define TENSOR_H 1

#include "meta.h"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iostream>
#include <mutex>
#include <queue>
#include <thread>

#ifdef CT_PARALLEL_OPENMP
#include <omp.h>
#endif

namespace at {

namespace parallel_detail {
  constexpr size_t kMinParallelWork = 4096;

  inline size_t configured_num_threads() {
    const char* env = std::getenv("CT_NUM_THREADS");
    if (env != nullptr) {
      char* end = nullptr;
      long parsed = std::strtol(env, &end, 10);
      if (end != env && parsed > 0) {
        return static_cast<size_t>(parsed);
      }
    }

    unsigned int hw = std::thread::hardware_concurrency();
    return hw == 0 ? 1 : static_cast<size_t>(hw);
  }

  inline size_t worker_count(size_t work) {
    if (work < kMinParallelWork) {
      return 1;
    }
    return std::max<size_t>(1, std::min(configured_num_threads(), work));
  }

  inline std::pair<size_t, size_t> chunk_bounds(size_t begin, size_t end, size_t task_id, size_t tasks) {
    size_t total = end - begin;
    size_t chunk_begin = begin + total * task_id / tasks;
    size_t chunk_end = begin + total * (task_id + 1) / tasks;
    return {chunk_begin, chunk_end};
  }

#ifdef CT_PARALLEL_THREAD_POOL
  class ThreadPool {
   public:
    explicit ThreadPool(size_t threads) : stop_(false) {
      threads = std::max<size_t>(1, threads);
      for (size_t i = 0; i < threads; ++i) {
        workers_.emplace_back([this]() { worker_loop(); });
      }
    }

    ~ThreadPool() {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
      }
      condition_.notify_all();
      for (std::thread& worker : workers_) {
        if (worker.joinable()) {
          worker.join();
        }
      }
    }

    void submit(std::function<void()> task) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        tasks_.push(std::move(task));
      }
      condition_.notify_one();
    }

   private:
    void worker_loop() {
      while (true) {
        std::function<void()> task;
        {
          std::unique_lock<std::mutex> lock(mutex_);
          condition_.wait(lock, [this]() { return stop_ || !tasks_.empty(); });
          if (stop_ && tasks_.empty()) {
            return;
          }
          task = std::move(tasks_.front());
          tasks_.pop();
        }
        task();
      }
    }

    vec<std::thread> workers_;
    std::queue<std::function<void()>> tasks_;
    std::mutex mutex_;
    std::condition_variable condition_;
    bool stop_;
  };

  inline ThreadPool& global_pool() {
    static ThreadPool pool(configured_num_threads());
    return pool;
  }
#endif

  template <typename Func>
  void sequential_for(size_t begin, size_t end, Func fn) {
    for (size_t i = begin; i < end; ++i) {
      fn(i);
    }
  }

  template <typename Func>
  void parallel_for(size_t begin, size_t end, Func fn) {
    if (end <= begin) {
      return;
    }

    size_t tasks = worker_count(end - begin);
    if (tasks == 1) {
      sequential_for(begin, end, fn);
      return;
    }

#ifdef CT_PARALLEL_THREAD_PER_OP
    vec<std::thread> workers;
    workers.reserve(tasks);
    std::exception_ptr error = nullptr;
    std::mutex error_mutex;

    for (size_t task_id = 0; task_id < tasks; ++task_id) {
      auto bounds = chunk_bounds(begin, end, task_id, tasks);
      workers.emplace_back([&, bounds]() {
        try {
          sequential_for(bounds.first, bounds.second, fn);
        } catch (...) {
          std::lock_guard<std::mutex> lock(error_mutex);
          if (error == nullptr) {
            error = std::current_exception();
          }
        }
      });
    }

    for (std::thread& worker : workers) {
      worker.join();
    }
    if (error != nullptr) {
      std::rethrow_exception(error);
    }
#elif defined(CT_PARALLEL_OPENMP)
    #pragma omp parallel for schedule(static) num_threads(tasks)
    for (long long i = static_cast<long long>(begin); i < static_cast<long long>(end); ++i) {
      fn(static_cast<size_t>(i));
    }
#elif defined(CT_PARALLEL_THREAD_POOL)
    std::atomic<size_t> remaining(tasks);
    std::exception_ptr error = nullptr;
    std::mutex error_mutex;
    std::mutex done_mutex;
    std::condition_variable done_condition;

    for (size_t task_id = 0; task_id < tasks; ++task_id) {
      auto bounds = chunk_bounds(begin, end, task_id, tasks);
      global_pool().submit([&, bounds]() {
        try {
          sequential_for(bounds.first, bounds.second, fn);
        } catch (...) {
          std::lock_guard<std::mutex> lock(error_mutex);
          if (error == nullptr) {
            error = std::current_exception();
          }
        }

        if (remaining.fetch_sub(1) == 1) {
          done_condition.notify_one();
        }
      });
    }

    std::unique_lock<std::mutex> lock(done_mutex);
    done_condition.wait(lock, [&]() { return remaining.load() == 0; });
    if (error != nullptr) {
      std::rethrow_exception(error);
    }
#else
    sequential_for(begin, end, fn);
#endif
  }
}

class Storage {

 public:
  sptr<dtype[]> data;
  size_t size;

  Storage() : size(0) {
    data = nullptr;
  }
  Storage(size_t size) : size(size) {
    data = sptr<dtype []>(new dtype[size]);
  }
  Storage(size_t size, dtype value) : size(size) {
    data = sptr<dtype []>(new dtype[size]);
    std::fill(data.get(), data.get() + size, value);
  }
  Storage(size_t size, std::function<dtype()> generator) : size(size) {
    data = sptr<dtype []>(new dtype[size]);
    for (size_t i = 0; i < size; ++i) {
      data[i] = generator();
    }
  }
  Storage(const vec<dtype>& data) : size(data.size()) {
    this->data = sptr<dtype []>(new dtype[size]);
    std::copy(data.begin(), data.end(), this->data.get());
  }
  
  ~Storage() = default;

  dtype& operator[](size_t index) const {
    return data[index];
  }

  // note that storage is essentally a wrapper of some meta data, so move assignment is unnecessary
  // same argument applies for tensors.
  Storage(const Storage& other) = default;
  Storage& operator=(const Storage& other) = default;

  Storage clone() const {
    Storage cloned = Storage(this->size);
    std::copy(data.get(), data.get() + size, cloned.data.get());
    return cloned;
  }
};



class Tensor {

 protected:
  shape_t shape_;
  stride_t stride_;
  int offset_;
  Storage storage_;
  bool is_con = true;
  size_t num_;

 private:
  /*
    other helper member variables/functions
  */
  friend int print_tensor_data_recursive(std::ostream& os, const Tensor& tensor, int dim_index, int flat_data_index, std::string prefix);

 public:
  /*
    constructors and assignments
  */
  dtype& data_at(int index) const;
  size_t offset_at(size_t index) const;
  Tensor();
  Tensor(dtype value);
  explicit Tensor(const shape_t& shape);
  explicit Tensor(const shape_t& shape, dtype value);
  explicit Tensor(const shape_t& shape, std::function<dtype()> generator);
  explicit Tensor(const shape_t& shape, const vec<dtype>& data);
  explicit Tensor(const shape_t& shape, const stride_t& stride, int offset, Storage storage);
  Tensor(const Tensor& other);

  Tensor& operator=(const Tensor& other);
  // only valid for singleton tensor
  Tensor& operator=(dtype value);
  /*
    destructor
  */
  ~Tensor();

  /*
    convert to dtype value
  */
  // only valid for singleton tensor
  dtype item() const;

  /*
    utils
  */
  int numel() const;
  int dim() const;
  veci size() const;
  int size(int dim) const;
  bool is_contiguous() const;
  bool is_contiguous_real() const;
  void check_contiguous();
  const shape_t& get_shape() const { return shape_; }               // for graderlib
  dtype& get_data_at(int index) const { return data_at(index); }    // for graderlib
  const stride_t& get_stride() const { return stride_; }            // for graderlib
  int get_offset() const { return offset_; }                        // for graderlib
  const Storage& get_storage() const { return storage_; }                        // for graderlib
  /*
    clone, make contiguous and copy_from
  */
  Tensor clone() const;
  Tensor contiguous() const;
  Tensor copy_(const Tensor& other) const;
  Tensor scatter_(int dim, const Tensor& index, const Tensor& src) const;
  
  // Helper
  size_t get_offset(const shape_t& coord) const;

  /*
    subscriptor
  */

  Tensor slice_h(const vec<slice_t>& slices) const;

  Tensor index_h(const veci& indices) const;

  Tensor operator[](const vec<slice_t>& slice) const;

  Tensor operator[](slice_t slice) const;

  Tensor operator[](const veci& index) const;

  Tensor operator[](int index) const;


  /*
    operators  
  */
  Tensor operator-() const;

  template <typename Func>
  Tensor apply_unary_op(Func f) const {
      Tensor out(get_shape());

      parallel_detail::parallel_for(0, num_, [&](size_t i) {
          out.data_at(i) = f(data_at(i));
      });

      return out;
  }

  template <typename Func>
  friend Tensor apply_binary_op(Func f, const Tensor& lhs, const Tensor& rhs) {
      std::pair<Tensor, Tensor> bc_lr = Tensor::broadcast(lhs, rhs);
      Tensor lhs_bc = bc_lr.first;
      Tensor rhs_bc = bc_lr.second;
      Tensor out = Tensor(lhs_bc.get_shape());

      parallel_detail::parallel_for(0, lhs_bc.numel(), [&](size_t i) {
          out.data_at(i) = f(lhs_bc.data_at(i), rhs_bc.data_at(i));
      });

      return out;
  }

  friend Tensor operator+(const Tensor& lhs, const Tensor& rhs);
  // how is tensor +-*/ scalar handled?
  //  scalar is convert to singletion tensor automatically,
  //  then the operator applies broadcast rule.
  //  so it's not necessary to overload scalar + Tensor, etc.

  friend Tensor operator-(const Tensor& lhs, const Tensor& rhs);

  friend Tensor operator*(const Tensor& lhs, const Tensor& rhs);

  friend Tensor operator/(const Tensor& lhs, const Tensor& rhs);

  // Comparison
  friend Tensor operator==(const Tensor& lhs, const Tensor& rhs);
  friend Tensor operator!=(const Tensor& lhs, const Tensor& rhs);
  friend Tensor operator<(const Tensor& lhs, const Tensor& rhs);
  friend Tensor operator<=(const Tensor& lhs, const Tensor& rhs);
  friend Tensor operator>=(const Tensor& lhs, const Tensor& rhs);
  friend Tensor operator>(const Tensor& lhs, const Tensor& rhs);

  /*
    matrix multiplication
  */
  friend Tensor matmul(const Tensor& lhs, const Tensor& rhs);
  friend Tensor operator^(const Tensor& lhs, const Tensor& rhs);
  
  /*
    other mathematical operations
  */
  Tensor sign() const;
  
  Tensor abs() const;

  Tensor sin() const;

  Tensor cos() const;

  Tensor tanh() const;

  Tensor clamp(dtype min, dtype max) const;

  Tensor log() const;

  Tensor exp() const;
  Tensor pow(dtype exponent) const;

  Tensor sqrt() const;

  Tensor sum(int dim, bool keepdims=false) const;

  std::pair<Tensor, Tensor> max(int dim, bool keepdims=false) const;

  Tensor softmax(int dim) const;

  /*
    helper constructor
  */

  Tensor ones_like() const;
  Tensor zeros_like() const;
  Tensor randn_like() const;
  Tensor empty_like() const;


  /*
    printing
  */
 friend std::ostream& operator<<(std::ostream& os, const Tensor& tensor);

  /*
    indexing, slicing, joining, mutating ops

    const means the metadata of the tensor is not changed, but the data may be changed (by shared underyling storage)
  */
  Tensor permute(veci p) const;
  Tensor transpose(int dim1, int dim2) const;

  Tensor reshape(const shape_t& purposed_shape, bool copy=false) const;
  Tensor view(const shape_t& purposed_shape) const;

  Tensor narrow(int dim, int start, int length, bool copy=false) const;
  vec<Tensor> chunk(int chunks, int dim) const;

  vec<Tensor> split(int dim, int split_size) const;
  vec<Tensor> split(int dim, veci split_sections) const;

  static Tensor stack(const vec<Tensor>& inputs, int dim=0);
  static Tensor cat(const vec<Tensor>& inputs, int dim=0);

  Tensor squeeze(int dim) const;
  Tensor unsqueeze(int dim) const;

  Tensor broadcast_to(const shape_t& shape) const;
  static std::pair<Tensor, Tensor> broadcast(const Tensor& lhs, const Tensor& rhs);
  static vec<Tensor> broadcast(const vec<Tensor>& tensors);


  /*
    Week3 add-ons
  */
  Tensor mean(int dim, bool keepdims=false) const;
  Tensor var(int dim, bool keepdims=false, bool unbiased=true) const;

  /*
    Week3 optional challenge: image patches.

    unfold2d maps NCHW images to [N, output_height * output_width,
    C * kernel_height * kernel_width]. fold2d performs the overlap-add
    operation used by unfold2d's backward.
  */
  Tensor unfold2d(
    int kernel_height,
    int kernel_width,
    int padding_top,
    int padding_left,
    int output_height,
    int output_width
  ) const;
  Tensor fold2d(
    int output_height,
    int output_width,
    int kernel_height,
    int kernel_width,
    int padding_top,
    int padding_left
  ) const;
};


/*
  non-member version operations on Tensor.
*/

template <typename Func>
Tensor apply_unary_op(Tensor in, Func f) {
    Tensor out(in.get_shape());

    parallel_detail::parallel_for(0, in.numel(), [&](size_t i) {
        out.data_at(i) = f(in.data_at(i));
    });

    return out;
}

// Binary Op 要先实现广播

Tensor abs(const Tensor& tensor);

Tensor sin(const Tensor& tensor);

Tensor cos(const Tensor& tensor);

Tensor tanh(const Tensor& tensor);

Tensor clamp(const Tensor& tensor, dtype min, dtype max);

Tensor log(const Tensor& tensor);

Tensor exp(const Tensor& tensor);

Tensor pow(const Tensor& tensor, dtype exponent);

Tensor sqrt(const Tensor& tensor);

Tensor sum(const Tensor& tensor, int dim, bool keepdims=false);

std::pair<Tensor, Tensor> max(const Tensor& tensor, int dim, bool keepdims=false);

Tensor softmax(const Tensor& tensor, int dim);



/*
  helper constructors
*/
Tensor to_singleton_tensor(dtype value, int dim);

Tensor ones(const shape_t& shape);
Tensor ones_like(const Tensor& ref);

Tensor zeros(const shape_t& shape);
Tensor zeros_like(const Tensor& ref);

Tensor randn(const shape_t& shape);
Tensor randn_like(const Tensor& ref);

Tensor empty(const shape_t& shape);
Tensor empty_like(const Tensor& ref);

Tensor arange(dtype start, dtype end, dtype step);

Tensor range(dtype start, dtype end, dtype step);

Tensor linspace(dtype start, dtype end, int num_steps);

// 辅助函数
shape_t get_index(size_t index, const shape_t& shape);
/*
  formal declaration of friend function
*/

Tensor matmul(const Tensor& lhs, const Tensor& rhs);

};
#endif
