#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace llm {

enum class DType : std::uint8_t {
  F32 = 0,
  F16 = 1,
  BF16 = 2,
  I8 = 3,
};

enum class Device : std::uint8_t {
  CPU = 0,
  CUDA = 1,
};

inline std::size_t dtype_size(DType dtype) {
  switch (dtype) {
    case DType::F32:
      return 4;
    case DType::F16:
    case DType::BF16:
      return 2;
    case DType::I8:
      return 1;
  }
  throw std::invalid_argument("Unknown DType");
}

inline const char* dtype_name(DType dtype) {
  switch (dtype) {
    case DType::F32:
      return "F32";
    case DType::F16:
      return "F16";
    case DType::BF16:
      return "BF16";
    case DType::I8:
      return "I8";
  }
  throw std::invalid_argument("Unknown DType");
}

inline DType parse_dtype(std::string_view name) {
  if (name == "F32" || name == "FP32" || name == "float32") {
    return DType::F32;
  }
  if (name == "F16" || name == "FP16" || name == "float16") {
    return DType::F16;
  }
  if (name == "BF16" || name == "bfloat16") {
    return DType::BF16;
  }
  if (name == "I8" || name == "INT8" || name == "int8") {
    return DType::I8;
  }
  throw std::invalid_argument("Unsupported DType string: " + std::string(name));
}

inline std::vector<std::int64_t> compute_contiguous_strides(
    const std::vector<std::int64_t>& shape) {
  std::vector<std::int64_t> strides(shape.size(), 1);
  if (shape.empty()) {
    return strides;
  }
  for (std::size_t i = shape.size(); i-- > 0;) {
    if (shape[i] < 0) {
      throw std::invalid_argument("Tensor dimension cannot be negative");
    }
    if (i + 1 < shape.size()) {
      strides[i] = strides[i + 1] * shape[i + 1];
    }
  }
  return strides;
}

inline std::size_t compute_numel(const std::vector<std::int64_t>& shape) {
  if (shape.empty()) {
    return 0;
  }
  std::size_t total = 1;
  for (std::int64_t d : shape) {
    if (d < 0) {
      throw std::invalid_argument("Tensor dimension cannot be negative");
    }
    total *= static_cast<std::size_t>(d);
  }
  return total;
}

// Non-owning view over host (CPU) or device (CUDA) tensor memory.
class TensorView {
 public:
  TensorView() = default;

  TensorView(void* data,
             std::vector<std::int64_t> shape,
             DType dtype,
             Device device = Device::CPU)
      : data_(data),
        shape_(std::move(shape)),
        strides_(compute_contiguous_strides(shape_)),
        dtype_(dtype),
        device_(device),
        read_only_(false) {}

  TensorView(const void* data,
             std::vector<std::int64_t> shape,
             DType dtype,
             Device device = Device::CPU)
      : data_(const_cast<void*>(data)),
        shape_(std::move(shape)),
        strides_(compute_contiguous_strides(shape_)),
        dtype_(dtype),
        device_(device),
        read_only_(true) {}

  TensorView(void* data,
             std::vector<std::int64_t> shape,
             std::vector<std::int64_t> strides,
             DType dtype,
             Device device = Device::CPU,
             bool read_only = false)
      : data_(data),
        shape_(std::move(shape)),
        strides_(std::move(strides)),
        dtype_(dtype),
        device_(device),
        read_only_(read_only) {
    if (shape_.size() != strides_.size()) {
      throw std::invalid_argument("TensorView shape and strides rank mismatch");
    }
    for (std::int64_t d : shape_) {
      if (d < 0) {
        throw std::invalid_argument("TensorView dimension cannot be negative");
      }
    }
  }

  const void* data() const { return data_; }

  void* mutable_data() const {
    if (read_only_) {
      throw std::logic_error("Cannot obtain mutable pointer to read-only TensorView");
    }
    return data_;
  }

  template <typename T>
  const T* data_as() const {
    return static_cast<const T*>(data_);
  }

  template <typename T>
  T* mutable_data_as() const {
    return static_cast<T*>(mutable_data());
  }

  const std::vector<std::int64_t>& shape() const { return shape_; }
  const std::vector<std::int64_t>& strides() const { return strides_; }
  std::size_t ndim() const { return shape_.size(); }

  std::int64_t dim(std::size_t axis) const {
    if (axis >= shape_.size()) {
      throw std::out_of_range("TensorView axis out of range");
    }
    return shape_[axis];
  }

  DType dtype() const { return dtype_; }
  Device device() const { return device_; }
  bool is_read_only() const { return read_only_; }
  bool empty() const { return numel() == 0; }

  std::size_t numel() const { return compute_numel(shape_); }
  std::size_t nbytes() const { return numel() * dtype_size(dtype_); }

  bool is_contiguous() const {
    return strides_ == compute_contiguous_strides(shape_);
  }

 private:
  void* data_ = nullptr;
  std::vector<std::int64_t> shape_;
  std::vector<std::int64_t> strides_;
  DType dtype_ = DType::F32;
  Device device_ = Device::CPU;
  bool read_only_ = false;
};

// Owning host (CPU) contiguous tensor buffer.
class Tensor {
 public:
  Tensor() = default;

  Tensor(std::vector<std::int64_t> shape, DType dtype)
      : shape_(std::move(shape)),
        strides_(compute_contiguous_strides(shape_)),
        dtype_(dtype),
        buffer_(compute_numel(shape_) * dtype_size(dtype)) {}

  static Tensor zeros(std::vector<std::int64_t> shape, DType dtype) {
    return Tensor(std::move(shape), dtype);
  }

  static Tensor from_f32(std::vector<std::int64_t> shape,
                         const std::vector<float>& values) {
    if (compute_numel(shape) != values.size()) {
      throw std::invalid_argument("Tensor::from_f32 shape does not match value count");
    }
    Tensor t(std::move(shape), DType::F32);
    if (!values.empty()) {
      std::memcpy(t.buffer_.data(), values.data(), values.size() * sizeof(float));
    }
    return t;
  }

  TensorView view() {
    return TensorView(buffer_.data(), shape_, strides_, dtype_, Device::CPU, false);
  }

  TensorView const_view() const {
    return TensorView(const_cast<std::uint8_t*>(buffer_.data()),
                      shape_,
                      strides_,
                      dtype_,
                      Device::CPU,
                      true);
  }

  void* data() { return buffer_.data(); }
  const void* data() const { return buffer_.data(); }

  template <typename T>
  T* data_as() {
    return reinterpret_cast<T*>(buffer_.data());
  }

  template <typename T>
  const T* data_as() const {
    return reinterpret_cast<const T*>(buffer_.data());
  }

  const std::vector<std::int64_t>& shape() const { return shape_; }
  const std::vector<std::int64_t>& strides() const { return strides_; }
  std::size_t ndim() const { return shape_.size(); }
  DType dtype() const { return dtype_; }
  Device device() const { return Device::CPU; }
  std::size_t numel() const { return compute_numel(shape_); }
  std::size_t nbytes() const { return buffer_.size(); }
  bool empty() const { return buffer_.empty(); }

 private:
  std::vector<std::int64_t> shape_;
  std::vector<std::int64_t> strides_;
  DType dtype_ = DType::F32;
  std::vector<std::uint8_t> buffer_;
};

}  // namespace llm
