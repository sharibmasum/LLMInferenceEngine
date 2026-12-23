#include "core/q8_loader.hpp"

#include "core/json.hpp"
#include "core/safetensors.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace llm {

namespace {

constexpr char kQ8Magic[8] = {'L', 'L', 'M', 'Q', '8', '\0', '\0', '\0'};
constexpr std::size_t kQ8PreambleBytes = 20;  // 8B magic + 4B version + 8B header_len

std::uint32_t read_le_u32(const std::uint8_t* ptr) {
  return static_cast<std::uint32_t>(ptr[0]) |
         (static_cast<std::uint32_t>(ptr[1]) << 8) |
         (static_cast<std::uint32_t>(ptr[2]) << 16) |
         (static_cast<std::uint32_t>(ptr[3]) << 24);
}

std::uint64_t read_le_u64(const std::uint8_t* ptr) {
  std::uint64_t val = 0;
  for (int i = 0; i < 8; ++i) {
    val |= static_cast<std::uint64_t>(ptr[i]) << (8 * i);
  }
  return val;
}

std::size_t align_up_64(std::size_t v) {
  return ((v + kQ8PayloadAlignment - 1) / kQ8PayloadAlignment) * kQ8PayloadAlignment;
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

ModelConfig parse_embedded_config(const JsonValue& cfg_obj) {
  if (!cfg_obj.is_object()) {
    throw std::runtime_error("Q8 header 'config' must be a JSON object");
  }
  auto req_int = [&](const std::string& key) -> int {
    const JsonValue& v = cfg_obj.at(key);
    return static_cast<int>(v.as_int());
  };

  ModelConfig cfg;
  cfg.vocab_size = req_int("vocab_size");
  cfg.hidden_size = req_int("hidden_size");
  cfg.intermediate_size = req_int("intermediate_size");
  cfg.num_hidden_layers = req_int("num_hidden_layers");
  cfg.num_attention_heads = req_int("num_attention_heads");
  cfg.num_key_value_heads = cfg_obj.contains("num_key_value_heads")
                                ? req_int("num_key_value_heads")
                                : cfg.num_attention_heads;
  cfg.max_position_embeddings = req_int("max_position_embeddings");
  cfg.rms_norm_eps = cfg_obj.contains("rms_norm_eps")
                         ? static_cast<float>(cfg_obj.at("rms_norm_eps").as_double())
                         : 1e-5f;
  cfg.rope_theta = cfg_obj.contains("rope_theta")
                       ? static_cast<float>(cfg_obj.at("rope_theta").as_double())
                       : 10000.0f;
  cfg.tie_word_embeddings = cfg_obj.contains("tie_word_embeddings")
                                ? cfg_obj.at("tie_word_embeddings").as_bool()
                                : false;
  cfg.validate();
  return cfg;
}

}  // namespace

const char* q8_dtype_name(Q8DType dtype) {
  switch (dtype) {
    case Q8DType::Q8_0_ROW:
      return "Q8_0_ROW";
    case Q8DType::F16:
      return "F16";
    case Q8DType::F32:
      return "F32";
  }
  throw std::invalid_argument("Unknown Q8DType");
}

Q8DType parse_q8_dtype(const std::string& name) {
  if (name == "Q8_0_ROW") {
    return Q8DType::Q8_0_ROW;
  }
  if (name == "F16") {
    return Q8DType::F16;
  }
  if (name == "F32") {
    return Q8DType::F32;
  }
  throw std::runtime_error("Unsupported .q8 tensor dtype: '" + name + "'");
}

Q8File::~Q8File() {
  close();
}

Q8File::Q8File(Q8File&& other) noexcept
    : mapped_(std::exchange(other.mapped_, nullptr)),
      file_size_(std::exchange(other.file_size_, 0)),
      version_(std::exchange(other.version_, 0)),
      quantized_lm_head_(std::exchange(other.quantized_lm_head_, false)),
      config_(other.config_),
      tensors_(std::move(other.tensors_)) {}

Q8File& Q8File::operator=(Q8File&& other) noexcept {
  if (this != &other) {
    close();
    mapped_ = std::exchange(other.mapped_, nullptr);
    file_size_ = std::exchange(other.file_size_, 0);
    version_ = std::exchange(other.version_, 0);
    quantized_lm_head_ = std::exchange(other.quantized_lm_head_, false);
    config_ = other.config_;
    tensors_ = std::move(other.tensors_);
  }
  return *this;
}

void Q8File::close() noexcept {
  if (mapped_ != nullptr) {
    ::munmap(mapped_, file_size_);
    mapped_ = nullptr;
  }
  file_size_ = 0;
  version_ = 0;
  quantized_lm_head_ = false;
  tensors_.clear();
}

Q8File Q8File::open(const std::string& path) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    throw std::runtime_error("Failed to open .q8 file '" + path +
                             "': " + std::strerror(errno));
  }

  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    const int err = errno;
    ::close(fd);
    throw std::runtime_error("Failed to stat .q8 file '" + path +
                             "': " + std::strerror(err));
  }
  if (st.st_size < static_cast<off_t>(kQ8PreambleBytes)) {
    ::close(fd);
    throw std::runtime_error(".q8 file '" + path +
                             "' is truncated (< 20-byte preamble)");
  }

  const std::size_t fsize = static_cast<std::size_t>(st.st_size);
  void* mapped = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
  const int mmap_err = errno;
  ::close(fd);
  if (mapped == MAP_FAILED) {
    throw std::runtime_error("mmap failed for .q8 file '" + path +
                             "': " + std::strerror(mmap_err));
  }

  Q8File file;
  file.mapped_ = mapped;
  file.file_size_ = fsize;
  file.parse_and_validate();
  return file;
}

void Q8File::parse_and_validate() {
  const auto* bytes = static_cast<const std::uint8_t*>(mapped_);

  if (std::memcmp(bytes, kQ8Magic, sizeof(kQ8Magic)) != 0) {
    throw std::runtime_error("Invalid .q8 magic header (expected 'LLMQ8\\0\\0\\0')");
  }

  version_ = read_le_u32(bytes + 8);
  if (version_ != kQ8FormatVersion) {
    throw std::runtime_error("Unsupported .q8 format version " +
                             std::to_string(version_) + " (expected " +
                             std::to_string(kQ8FormatVersion) + ")");
  }

  const std::uint64_t header_len = read_le_u64(bytes + 12);
  if (header_len == 0 || header_len > file_size_ - kQ8PreambleBytes) {
    throw std::runtime_error("Invalid .q8 header JSON length: " +
                             std::to_string(header_len));
  }

  const std::size_t min_payload_offset =
      align_up_64(kQ8PreambleBytes + static_cast<std::size_t>(header_len));

  const std::string_view header_sv(
      reinterpret_cast<const char*>(bytes + kQ8PreambleBytes),
      static_cast<std::size_t>(header_len));
  const JsonValue root = parse_json(header_sv);
  if (!root.is_object()) {
    throw std::runtime_error(".q8 header JSON root must be an object");
  }

  if (root.at("format").as_string() != "LLMQ8") {
    throw std::runtime_error(".q8 header 'format' field must be 'LLMQ8'");
  }
  if (root.contains("scale_dtype") && root.at("scale_dtype").as_string() != "F32") {
    throw std::runtime_error("Unsupported .q8 scale_dtype (expected 'F32')");
  }
  quantized_lm_head_ =
      root.contains("quantized_lm_head") ? root.at("quantized_lm_head").as_bool() : false;

  config_ = parse_embedded_config(root.at("config"));

  const JsonValue& tensors_obj = root.at("tensors");
  if (!tensors_obj.is_object()) {
    throw std::runtime_error(".q8 header 'tensors' must be a JSON object");
  }

  for (const auto& [name, entry] : tensors_obj.as_object()) {
    if (!entry.is_object()) {
      throw std::runtime_error(".q8 tensor entry '" + name + "' must be an object");
    }

    Q8TensorMeta meta;
    meta.name = name;
    meta.dtype = parse_q8_dtype(entry.at("dtype").as_string());

    const auto& shape_arr = entry.at("shape").as_array();
    if (shape_arr.empty()) {
      throw std::runtime_error(".q8 tensor '" + name + "' has empty shape");
    }
    meta.shape.reserve(shape_arr.size());
    for (const auto& dim_val : shape_arr) {
      const std::int64_t d = dim_val.as_int();
      if (d <= 0) {
        throw std::runtime_error(".q8 tensor '" + name + "' has non-positive dimension");
      }
      meta.shape.push_back(d);
    }

    const std::int64_t data_off = entry.at("data_offset").as_int();
    const std::int64_t data_bytes = entry.at("data_bytes").as_int();
    const std::int64_t scale_off = entry.at("scale_offset").as_int();
    const std::int64_t scale_bytes = entry.at("scale_bytes").as_int();

    if (data_off < 0 || data_bytes < 0 || scale_off < 0 || scale_bytes < 0) {
      throw std::runtime_error(".q8 tensor '" + name + "' has negative offset/size");
    }
    meta.data_offset = static_cast<std::size_t>(data_off);
    meta.data_bytes = static_cast<std::size_t>(data_bytes);
    meta.scale_offset = static_cast<std::size_t>(scale_off);
    meta.scale_bytes = static_cast<std::size_t>(scale_bytes);

    if ((meta.data_offset % kQ8PayloadAlignment) != 0) {
      throw std::runtime_error(".q8 tensor '" + name +
                               "' data_offset is not 64-byte aligned");
    }
    if (meta.data_offset < min_payload_offset ||
        meta.data_offset > file_size_ ||
        meta.data_bytes > file_size_ - meta.data_offset) {
      throw std::runtime_error(".q8 tensor '" + name + "' data range out of file bounds");
    }

    const std::size_t numel = compute_numel(meta.shape);
    std::size_t expected_data_bytes = 0;
    if (meta.dtype == Q8DType::Q8_0_ROW) {
      if (meta.shape.size() != 2) {
        throw std::runtime_error(".q8 Q8_0_ROW tensor '" + name + "' must be 2D");
      }
      expected_data_bytes = numel * sizeof(std::int8_t);
      const std::size_t expected_scale_bytes =
          static_cast<std::size_t>(meta.shape[0]) * sizeof(float);
      if (meta.scale_bytes != expected_scale_bytes) {
        throw std::runtime_error(".q8 tensor '" + name + "' scale_bytes mismatch");
      }
      if ((meta.scale_offset % kQ8PayloadAlignment) != 0) {
        throw std::runtime_error(".q8 tensor '" + name +
                                 "' scale_offset is not 64-byte aligned");
      }
      if (meta.scale_offset < min_payload_offset ||
          meta.scale_offset > file_size_ ||
          meta.scale_bytes > file_size_ - meta.scale_offset) {
        throw std::runtime_error(".q8 tensor '" + name +
                                 "' scale range out of file bounds");
      }
    } else if (meta.dtype == Q8DType::F16) {
      expected_data_bytes = numel * sizeof(std::uint16_t);
      if (meta.scale_bytes != 0 || meta.scale_offset != 0) {
        throw std::runtime_error(".q8 unquantized tensor '" + name +
                                 "' must have zero scale_offset/scale_bytes");
      }
    } else {
      expected_data_bytes = numel * sizeof(float);
      if (meta.scale_bytes != 0 || meta.scale_offset != 0) {
        throw std::runtime_error(".q8 unquantized tensor '" + name +
                                 "' must have zero scale_offset/scale_bytes");
      }
    }

    if (meta.data_bytes != expected_data_bytes) {
      throw std::runtime_error(".q8 tensor '" + name + "' data_bytes mismatch: expected " +
                               std::to_string(expected_data_bytes) + ", got " +
                               std::to_string(meta.data_bytes));
    }

    tensors_.emplace(name, std::move(meta));
  }
}

bool Q8File::contains(const std::string& name) const {
  return tensors_.find(name) != tensors_.end();
}

const Q8TensorMeta& Q8File::meta(const std::string& name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) {
    throw std::out_of_range("Tensor not found in .q8 file: " + name);
  }
  return it->second;
}

std::vector<std::string> Q8File::tensor_names() const {
  std::vector<std::string> names;
  names.reserve(tensors_.size());
  for (const auto& [name, _] : tensors_) {
    names.push_back(name);
  }
  std::sort(names.begin(), names.end());
  return names;
}

Q8TensorView Q8File::tensor_view(const std::string& name) const {
  if (!is_open()) {
    throw std::logic_error("Q8File is not open");
  }
  const Q8TensorMeta& m = meta(name);
  const auto* base = static_cast<const std::uint8_t*>(mapped_);

  Q8TensorView view;
  view.data = static_cast<const void*>(base + m.data_offset);
  view.scales = (m.dtype == Q8DType::Q8_0_ROW)
                    ? reinterpret_cast<const float*>(base + m.scale_offset)
                    : nullptr;
  view.shape = m.shape;
  view.dtype = m.dtype;
  view.data_bytes = m.data_bytes;
  view.scale_bytes = m.scale_bytes;
  return view;
}

void Q8File::dequantize_to_f32(const std::string& name,
                               float* dst,
                               std::size_t dst_numel) const {
  const Q8TensorView view = tensor_view(name);
  const std::size_t n = view.numel();
  if (dst_numel != n) {
    throw std::invalid_argument("Destination buffer size mismatch for .q8 tensor '" +
                                name + "': expected " + std::to_string(n) + ", got " +
                                std::to_string(dst_numel));
  }

  switch (view.dtype) {
    case Q8DType::Q8_0_ROW: {
      const std::size_t rows = static_cast<std::size_t>(view.rows());
      const std::size_t cols = static_cast<std::size_t>(view.cols());
      const std::int8_t* q = view.int8_data();
      const float* scales = view.scales;
      for (std::size_t r = 0; r < rows; ++r) {
        const float s = scales[r];
        const std::size_t row_off = r * cols;
        for (std::size_t c = 0; c < cols; ++c) {
          dst[row_off + c] = static_cast<float>(q[row_off + c]) * s;
        }
      }
      return;
    }
    case Q8DType::F16: {
      const std::uint16_t* src = view.f16_data();
      for (std::size_t i = 0; i < n; ++i) {
        dst[i] = f16_to_f32(src[i]);
      }
      return;
    }
    case Q8DType::F32:
      if (n > 0) {
        std::memcpy(dst, view.data, n * sizeof(float));
      }
      return;
  }
}

Tensor Q8File::load_dequantized_f32(const std::string& name) const {
  const Q8TensorMeta& m = meta(name);
  Tensor out(m.shape, DType::F32);
  dequantize_to_f32(name, out.data_as<float>(), out.numel());
  return out;
}

void Q8File::copy_unquantized_to_f16(const std::string& name,
                                     std::uint16_t* dst,
                                     std::size_t dst_numel) const {
  const Q8TensorView view = tensor_view(name);
  if (view.dtype == Q8DType::Q8_0_ROW) {
    throw std::invalid_argument("Cannot copy quantized tensor '" + name +
                                "' as unquantized F16");
  }
  const std::size_t n = view.numel();
  if (dst_numel != n) {
    throw std::invalid_argument("Destination buffer size mismatch for .q8 tensor '" +
                                name + "': expected " + std::to_string(n) + ", got " +
                                std::to_string(dst_numel));
  }
  if (view.dtype == Q8DType::F16) {
    if (n > 0) {
      std::memcpy(dst, view.data, n * sizeof(std::uint16_t));
    }
    return;
  }
  const float* src = view.f32_data();
  for (std::size_t i = 0; i < n; ++i) {
    dst[i] = f32_to_f16(src[i]);
  }
}

Q8TensorView Q8File::require_tensor(const std::string& name,
                                    const std::vector<std::int64_t>& expected_shape,
                                    bool require_q8) const {
  const Q8TensorView view = tensor_view(name);
  if (view.shape != expected_shape) {
    throw std::runtime_error(".q8 tensor '" + name + "' shape mismatch: expected " +
                             format_shape(expected_shape) + ", got " +
                             format_shape(view.shape));
  }
  if (require_q8 && view.dtype != Q8DType::Q8_0_ROW) {
    throw std::runtime_error(".q8 tensor '" + name + "' expected Q8_0_ROW, got " +
                             q8_dtype_name(view.dtype));
  }
  return view;
}

LlamaQ8Weights Q8File::extract_llama_weights() const {
  config_.validate();

  const std::int64_t V = config_.vocab_size;
  const std::int64_t H = config_.hidden_size;
  const std::int64_t I = config_.intermediate_size;
  const std::int64_t KV = config_.kv_dim();

  LlamaQ8Weights w;
  w.embed_tokens = require_tensor("model.embed_tokens.weight", {V, H}, false);
  w.layers.resize(static_cast<std::size_t>(config_.num_hidden_layers));
  for (int i = 0; i < config_.num_hidden_layers; ++i) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    auto& lw = w.layers[static_cast<std::size_t>(i)];
    lw.input_layernorm = require_tensor(p + "input_layernorm.weight", {H}, false);
    lw.q_proj = require_tensor(p + "self_attn.q_proj.weight", {H, H}, true);
    lw.k_proj = require_tensor(p + "self_attn.k_proj.weight", {KV, H}, true);
    lw.v_proj = require_tensor(p + "self_attn.v_proj.weight", {KV, H}, true);
    lw.o_proj = require_tensor(p + "self_attn.o_proj.weight", {H, H}, true);
    lw.post_attention_layernorm =
        require_tensor(p + "post_attention_layernorm.weight", {H}, false);
    lw.gate_proj = require_tensor(p + "mlp.gate_proj.weight", {I, H}, true);
    lw.up_proj = require_tensor(p + "mlp.up_proj.weight", {I, H}, true);
    lw.down_proj = require_tensor(p + "mlp.down_proj.weight", {H, I}, true);
  }
  w.final_norm = require_tensor("model.norm.weight", {H}, false);

  if (contains("lm_head.weight")) {
    w.lm_head = require_tensor("lm_head.weight", {V, H}, quantized_lm_head_);
  } else if (config_.tie_word_embeddings) {
    w.lm_head = w.embed_tokens;
  } else {
    throw std::runtime_error(
        ".q8 file missing 'lm_head.weight' while tie_word_embeddings=false");
  }
  return w;
}

}  // namespace llm
