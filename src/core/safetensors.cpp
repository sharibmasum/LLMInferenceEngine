#include "core/safetensors.hpp"

#include "core/json.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace llm {

float f16_to_f32(std::uint16_t bits) {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits >> 15) & 0x1u;
  const std::uint32_t exp = static_cast<std::uint32_t>(bits >> 10) & 0x1Fu;
  std::uint32_t mant = static_cast<std::uint32_t>(bits) & 0x3FFu;

  std::uint32_t out_bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      out_bits = sign << 31;
    } else {
      std::int32_t exp_val = -14;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --exp_val;
      }
      mant &= 0x3FFu;
      const std::uint32_t f32_exp = static_cast<std::uint32_t>(exp_val + 127);
      out_bits = (sign << 31) | (f32_exp << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    if (mant == 0) {
      out_bits = (sign << 31) | 0x7F800000u;
    } else {
      out_bits = (sign << 31) | 0x7FC00000u | (mant << 13);
    }
  } else {
    const std::uint32_t f32_exp = exp + 112u;  // 127 - 15
    out_bits = (sign << 31) | (f32_exp << 23) | (mant << 13);
  }

  float result = 0.0f;
  std::memcpy(&result, &out_bits, sizeof(float));
  return result;
}

float bf16_to_f32(std::uint16_t bits) {
  const std::uint32_t out_bits = static_cast<std::uint32_t>(bits) << 16;
  float result = 0.0f;
  std::memcpy(&result, &out_bits, sizeof(float));
  return result;
}

std::uint16_t f32_to_f16(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(float));

  const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
  const std::uint32_t exp = (bits >> 23) & 0xFFu;
  const std::uint32_t mant = bits & 0x7FFFFFu;

  if (exp == 255u) {
    // Inf or NaN
    if (mant == 0u) {
      return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    const std::uint16_t nan_mant = static_cast<std::uint16_t>(mant >> 13);
    return static_cast<std::uint16_t>(sign | 0x7C00u | (nan_mant ? nan_mant : 1u));
  }

  // Rebias exponent from FP32 (127) to FP16 (15).
  const std::int32_t new_exp = static_cast<std::int32_t>(exp) - 112;
  if (new_exp >= 31) {
    // Overflow to infinity
    return static_cast<std::uint16_t>(sign | 0x7C00u);
  }
  if (new_exp <= 0) {
    if (new_exp < -10) {
      // Underflow to signed zero
      return sign;
    }
    // Subnormal FP16 with round-to-nearest-even
    const std::uint32_t full_mant = mant | 0x800000u;
    const std::uint32_t shift = static_cast<std::uint32_t>(14 - new_exp);
    const std::uint32_t half_ulp = 1u << (shift - 1u);
    std::uint32_t rounded = full_mant >> shift;
    const std::uint32_t rem = full_mant & ((1u << shift) - 1u);
    if (rem > half_ulp || (rem == half_ulp && (rounded & 1u) != 0u)) {
      ++rounded;
    }
    return static_cast<std::uint16_t>(sign | rounded);
  }

  // Normal FP16 with round-to-nearest-even
  std::uint32_t f16_exp = static_cast<std::uint32_t>(new_exp);
  std::uint32_t f16_mant = mant >> 13;
  const std::uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (f16_mant & 1u) != 0u)) {
    ++f16_mant;
    if (f16_mant == 0x400u) {
      f16_mant = 0u;
      ++f16_exp;
      if (f16_exp >= 31u) {
        return static_cast<std::uint16_t>(sign | 0x7C00u);
      }
    }
  }
  return static_cast<std::uint16_t>(sign | (f16_exp << 10) | f16_mant);
}

namespace {

std::uint64_t read_le_u64(const std::uint8_t* ptr) {
  std::uint64_t val = 0;
  for (int i = 0; i < 8; ++i) {
    val |= static_cast<std::uint64_t>(ptr[i]) << (8 * i);
  }
  return val;
}

std::string format_shape(const std::vector<std::int64_t>& shape) {
  std::ostringstream oss;
  oss << "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) {
      oss << ", ";
    }
    oss << shape[i];
  }
  oss << "]";
  return oss.str();
}

}  // namespace

SafetensorsFile::~SafetensorsFile() {
  close();
}

SafetensorsFile::SafetensorsFile(SafetensorsFile&& other) noexcept
    : mapped_(std::exchange(other.mapped_, nullptr)),
      file_size_(std::exchange(other.file_size_, 0)),
      data_base_offset_(std::exchange(other.data_base_offset_, 0)),
      tensors_(std::move(other.tensors_)) {}

SafetensorsFile& SafetensorsFile::operator=(SafetensorsFile&& other) noexcept {
  if (this != &other) {
    close();
    mapped_ = std::exchange(other.mapped_, nullptr);
    file_size_ = std::exchange(other.file_size_, 0);
    data_base_offset_ = std::exchange(other.data_base_offset_, 0);
    tensors_ = std::move(other.tensors_);
  }
  return *this;
}

void SafetensorsFile::close() noexcept {
  if (mapped_ != nullptr) {
    ::munmap(mapped_, file_size_);
    mapped_ = nullptr;
  }
  file_size_ = 0;
  data_base_offset_ = 0;
  tensors_.clear();
}

SafetensorsFile SafetensorsFile::open(const std::string& path) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    throw std::runtime_error("Failed to open safetensors file '" + path +
                             "': " + std::strerror(errno));
  }

  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    const int err = errno;
    ::close(fd);
    throw std::runtime_error("Failed to stat safetensors file '" + path +
                             "': " + std::strerror(err));
  }
  if (!S_ISREG(st.st_mode)) {
    ::close(fd);
    throw std::runtime_error("Safetensors path is not a regular file: " + path);
  }
  if (st.st_size < 8) {
    ::close(fd);
    throw std::runtime_error("Safetensors file too small (< 8 bytes): " + path);
  }

  const std::size_t size = static_cast<std::size_t>(st.st_size);
  void* ptr = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  const int mmap_err = errno;
  ::close(fd);  // Mapping remains valid after closing fd on POSIX.

  if (ptr == MAP_FAILED) {
    throw std::runtime_error("Failed to mmap safetensors file '" + path +
                             "': " + std::strerror(mmap_err));
  }

  SafetensorsFile file;
  file.mapped_ = ptr;
  file.file_size_ = size;
  try {
    file.parse_header();
  } catch (...) {
    file.close();
    throw;
  }
  return file;
}

void SafetensorsFile::parse_header() {
  const auto* base = static_cast<const std::uint8_t*>(mapped_);
  const std::uint64_t header_len = read_le_u64(base);
  if (header_len == 0 || header_len > static_cast<std::uint64_t>(file_size_ - 8)) {
    throw std::runtime_error("Invalid safetensors header length: " +
                             std::to_string(header_len));
  }

  data_base_offset_ = 8u + static_cast<std::size_t>(header_len);
  const std::size_t payload_size = file_size_ - data_base_offset_;

  const std::string_view header_json(reinterpret_cast<const char*>(base + 8),
                                     static_cast<std::size_t>(header_len));
  const JsonValue root = parse_json(header_json);
  if (!root.is_object()) {
    throw std::runtime_error("Safetensors JSON header must be an object");
  }

  for (const auto& [name, entry] : root.as_object()) {
    if (name == "__metadata__") {
      continue;
    }
    if (!entry.is_object()) {
      throw std::runtime_error("Safetensors entry '" + name + "' must be an object");
    }

    TensorMeta meta;
    meta.name = name;
    meta.dtype = parse_dtype(entry.at("dtype").as_string());

    const auto& shape_arr = entry.at("shape").as_array();
    meta.shape.reserve(shape_arr.size());
    for (const JsonValue& dim_val : shape_arr) {
      const std::int64_t dim = dim_val.as_int();
      if (dim < 0) {
        throw std::runtime_error("Negative dimension in safetensors tensor: " + name);
      }
      meta.shape.push_back(dim);
    }

    const auto& offsets_arr = entry.at("data_offsets").as_array();
    if (offsets_arr.size() != 2) {
      throw std::runtime_error("Safetensors tensor '" + name +
                               "' data_offsets must have 2 elements");
    }
    const std::int64_t raw_begin = offsets_arr[0].as_int();
    const std::int64_t raw_end = offsets_arr[1].as_int();
    if (raw_begin < 0 || raw_end < raw_begin) {
      throw std::runtime_error("Invalid data_offsets range for tensor: " + name);
    }
    meta.data_begin = static_cast<std::size_t>(raw_begin);
    meta.data_end = static_cast<std::size_t>(raw_end);
    if (meta.data_end > payload_size) {
      throw std::runtime_error("Safetensors tensor '" + name +
                               "' data_offsets exceed file payload size");
    }

    const std::size_t elem_size = dtype_size(meta.dtype);
    const std::size_t numel = meta.shape.empty() ? 1u : compute_numel(meta.shape);
    if (numel > std::numeric_limits<std::size_t>::max() / elem_size) {
      throw std::runtime_error("Byte size overflow for safetensors tensor: " + name);
    }
    const std::size_t expected_bytes = numel * elem_size;
    const std::size_t actual_bytes = meta.data_end - meta.data_begin;
    if (actual_bytes != expected_bytes) {
      throw std::runtime_error("Byte size mismatch for safetensors tensor '" + name +
                               "': expected " + std::to_string(expected_bytes) +
                               ", got " + std::to_string(actual_bytes));
    }

    tensors_.emplace(name, std::move(meta));
  }
}

bool SafetensorsFile::contains(const std::string& name) const {
  return tensors_.find(name) != tensors_.end();
}

const TensorMeta& SafetensorsFile::meta(const std::string& name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) {
    throw std::out_of_range("Tensor not found in safetensors file: " + name);
  }
  return it->second;
}

std::vector<std::string> SafetensorsFile::tensor_names() const {
  std::vector<std::string> names;
  names.reserve(tensors_.size());
  for (const auto& [name, _] : tensors_) {
    names.push_back(name);
  }
  std::sort(names.begin(), names.end());
  return names;
}

TensorView SafetensorsFile::tensor_view(const std::string& name) const {
  if (!is_open()) {
    throw std::logic_error("SafetensorsFile is not open");
  }
  const TensorMeta& m = meta(name);
  const auto* ptr = static_cast<const std::uint8_t*>(mapped_) +
                    data_base_offset_ + m.data_begin;
  return TensorView(static_cast<const void*>(ptr), m.shape, m.dtype, Device::CPU);
}

void SafetensorsFile::copy_to_f32(const std::string& name,
                                  float* dst,
                                  std::size_t dst_numel) const {
  const TensorView view = tensor_view(name);
  const std::size_t n = view.numel();
  if (dst_numel != n) {
    throw std::invalid_argument("Destination buffer size mismatch for tensor '" + name +
                                "': expected " + std::to_string(n) + ", got " +
                                std::to_string(dst_numel));
  }

  const auto* src_bytes = static_cast<const std::uint8_t*>(view.data());
  switch (view.dtype()) {
    case DType::F32:
      if (n > 0) {
        std::memcpy(dst, src_bytes, n * sizeof(float));
      }
      return;
    case DType::F16:
      for (std::size_t i = 0; i < n; ++i) {
        std::uint16_t raw = 0;
        std::memcpy(&raw, src_bytes + i * sizeof(std::uint16_t), sizeof(std::uint16_t));
        dst[i] = f16_to_f32(raw);
      }
      return;
    case DType::BF16:
      for (std::size_t i = 0; i < n; ++i) {
        std::uint16_t raw = 0;
        std::memcpy(&raw, src_bytes + i * sizeof(std::uint16_t), sizeof(std::uint16_t));
        dst[i] = bf16_to_f32(raw);
      }
      return;
    case DType::I8:
      throw std::runtime_error("Cannot convert raw I8 tensor '" + name +
                               "' to F32 without quantization scales");
  }
}

Tensor SafetensorsFile::load_as_f32(const std::string& name) const {
  const TensorMeta& m = meta(name);
  Tensor out(m.shape, DType::F32);
  copy_to_f32(name, out.data_as<float>(), out.numel());
  return out;
}

void SafetensorsFile::copy_to_f16(const std::string& name,
                                  std::uint16_t* dst,
                                  std::size_t dst_numel) const {
  const TensorView view = tensor_view(name);
  const std::size_t n = view.numel();
  if (dst_numel != n) {
    throw std::invalid_argument("Destination buffer size mismatch for tensor '" + name +
                                "': expected " + std::to_string(n) + ", got " +
                                std::to_string(dst_numel));
  }

  const auto* src_bytes = static_cast<const std::uint8_t*>(view.data());
  switch (view.dtype()) {
    case DType::F16:
      if (n > 0) {
        std::memcpy(dst, src_bytes, n * sizeof(std::uint16_t));
      }
      return;
    case DType::F32:
      for (std::size_t i = 0; i < n; ++i) {
        float val = 0.0f;
        std::memcpy(&val, src_bytes + i * sizeof(float), sizeof(float));
        dst[i] = f32_to_f16(val);
      }
      return;
    case DType::BF16:
      for (std::size_t i = 0; i < n; ++i) {
        std::uint16_t raw = 0;
        std::memcpy(&raw, src_bytes + i * sizeof(std::uint16_t), sizeof(std::uint16_t));
        dst[i] = f32_to_f16(bf16_to_f32(raw));
      }
      return;
    case DType::I8:
      throw std::runtime_error("Cannot convert raw I8 tensor '" + name +
                               "' to F16 without quantization scales");
  }
}

TensorView SafetensorsFile::require_tensor(
    const std::string& name,
    const std::vector<std::int64_t>& expected_shape) const {
  if (!contains(name)) {
    throw std::runtime_error("Missing required Llama tensor: " + name);
  }
  TensorView view = tensor_view(name);
  if (view.shape() != expected_shape) {
    throw std::runtime_error("Shape mismatch for Llama tensor '" + name +
                             "': expected " + format_shape(expected_shape) + ", got " +
                             format_shape(view.shape()));
  }
  return view;
}

LlamaWeightViews SafetensorsFile::extract_llama_weights(const ModelConfig& cfg) const {
  cfg.validate();

  const std::int64_t V = cfg.vocab_size;
  const std::int64_t H = cfg.hidden_size;
  const std::int64_t I = cfg.intermediate_size;
  const std::int64_t KV = cfg.kv_dim();

  LlamaWeightViews weights;
  weights.embed_tokens = require_tensor("model.embed_tokens.weight", {V, H});
  weights.layers.resize(static_cast<std::size_t>(cfg.num_hidden_layers));

  for (int layer = 0; layer < cfg.num_hidden_layers; ++layer) {
    const std::string prefix = "model.layers." + std::to_string(layer) + ".";
    auto& lw = weights.layers[static_cast<std::size_t>(layer)];
    lw.input_layernorm = require_tensor(prefix + "input_layernorm.weight", {H});
    lw.q_proj = require_tensor(prefix + "self_attn.q_proj.weight", {H, H});
    lw.k_proj = require_tensor(prefix + "self_attn.k_proj.weight", {KV, H});
    lw.v_proj = require_tensor(prefix + "self_attn.v_proj.weight", {KV, H});
    lw.o_proj = require_tensor(prefix + "self_attn.o_proj.weight", {H, H});
    lw.post_attention_layernorm =
        require_tensor(prefix + "post_attention_layernorm.weight", {H});
    lw.gate_proj = require_tensor(prefix + "mlp.gate_proj.weight", {I, H});
    lw.up_proj = require_tensor(prefix + "mlp.up_proj.weight", {I, H});
    lw.down_proj = require_tensor(prefix + "mlp.down_proj.weight", {H, I});
  }

  weights.final_norm = require_tensor("model.norm.weight", {H});

  if (contains("lm_head.weight")) {
    weights.lm_head = require_tensor("lm_head.weight", {V, H});
  } else if (cfg.tie_word_embeddings) {
    weights.lm_head = weights.embed_tokens;
  } else {
    throw std::runtime_error(
        "Missing required Llama tensor 'lm_head.weight' (tie_word_embeddings=false)");
  }

  return weights;
}

}  // namespace llm
