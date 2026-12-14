#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#define CUDA_CHECK(expr)                                                          \
  do {                                                                            \
    const cudaError_t err__ = (expr);                                             \
    if (err__ != cudaSuccess) {                                                   \
      std::ostringstream oss__;                                                   \
      oss__ << "CUDA error at " << __FILE__ << ":" << __LINE__ << " (" << #expr   \
            << "): " << cudaGetErrorString(err__);                                \
      throw std::runtime_error(oss__.str());                                      \
    }                                                                             \
  } while (0)

#define CUDA_CHECK_LAST()                                                         \
  do {                                                                            \
    const cudaError_t err__ = cudaGetLastError();                                 \
    if (err__ != cudaSuccess) {                                                   \
      std::ostringstream oss__;                                                   \
      oss__ << "CUDA kernel launch error at " << __FILE__ << ":" << __LINE__      \
            << ": " << cudaGetErrorString(err__);                                 \
      throw std::runtime_error(oss__.str());                                      \
    }                                                                             \
  } while (0)

namespace llm::ops::cuda {

inline int ceil_div(int a, int b) {
  return (a + b - 1) / b;
}

inline std::size_t ceil_div_size(std::size_t a, std::size_t b) {
  return (a + b - 1) / b;
}

// Move-only RAII wrapper for a single contiguous CUDA device allocation.
class DeviceBuffer {
 public:
  DeviceBuffer() = default;

  explicit DeviceBuffer(std::size_t nbytes) { allocate(nbytes); }

  ~DeviceBuffer() { reset(); }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)),
        nbytes_(std::exchange(other.nbytes_, 0)) {}

  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      ptr_ = std::exchange(other.ptr_, nullptr);
      nbytes_ = std::exchange(other.nbytes_, 0);
    }
    return *this;
  }

  void allocate(std::size_t nbytes) {
    reset();
    if (nbytes == 0) {
      return;
    }
    CUDA_CHECK(cudaMalloc(&ptr_, nbytes));
    nbytes_ = nbytes;
  }

  void reset() noexcept {
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
      ptr_ = nullptr;
    }
    nbytes_ = 0;
  }

  void zero() {
    if (ptr_ != nullptr && nbytes_ > 0) {
      CUDA_CHECK(cudaMemset(ptr_, 0, nbytes_));
    }
  }

  void copy_from_host(const void* src, std::size_t nbytes) {
    if (nbytes > nbytes_) {
      throw std::invalid_argument("DeviceBuffer::copy_from_host exceeds capacity");
    }
    if (nbytes > 0) {
      CUDA_CHECK(cudaMemcpy(ptr_, src, nbytes, cudaMemcpyHostToDevice));
    }
  }

  void copy_to_host(void* dst, std::size_t nbytes) const {
    if (nbytes > nbytes_) {
      throw std::invalid_argument("DeviceBuffer::copy_to_host exceeds capacity");
    }
    if (nbytes > 0) {
      CUDA_CHECK(cudaMemcpy(dst, ptr_, nbytes, cudaMemcpyDeviceToHost));
    }
  }

  void* data() { return ptr_; }
  const void* data() const { return ptr_; }

  template <typename T>
  T* as() {
    return static_cast<T*>(ptr_);
  }

  template <typename T>
  const T* as() const {
    return static_cast<const T*>(ptr_);
  }

  std::size_t nbytes() const { return nbytes_; }
  bool empty() const { return ptr_ == nullptr || nbytes_ == 0; }

 private:
  void* ptr_ = nullptr;
  std::size_t nbytes_ = 0;
};

}  // namespace llm::ops::cuda
