#pragma once

#include "core/config.hpp"
#include "core/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace llm {

constexpr std::size_t kQ8PayloadAlignment = 64;
constexpr std::uint32_t kQ8FormatVersion = 1;

enum class Q8DType : std::uint8_t {
  Q8_0_ROW = 0,
  F16 = 1,
  F32 = 2,
};

const char* q8_dtype_name(Q8DType dtype);
Q8DType parse_q8_dtype(const std::string& name);

struct Q8TensorMeta {
  std::string name;
  Q8DType dtype = Q8DType::F16;
  std::vector<std::int64_t> shape;
  std::size_t data_offset = 0;   // Absolute 64-byte aligned file offset
  std::size_t data_bytes = 0;
  std::size_t scale_offset = 0;  // Absolute 64-byte aligned file offset (0 if unquantized)
  std::size_t scale_bytes = 0;   // out_dim * sizeof(float) for Q8_0_ROW, else 0
};

struct Q8TensorView {
  const void* data = nullptr;
  const float* scales = nullptr;  // Non-null iff dtype == Q8_0_ROW
  std::vector<std::int64_t> shape;
  Q8DType dtype = Q8DType::F16;
  std::size_t data_bytes = 0;
  std::size_t scale_bytes = 0;

  std::size_t numel() const { return compute_numel(shape); }
  std::int64_t rows() const { return shape.empty() ? 0 : shape[0]; }
  std::int64_t cols() const { return shape.size() < 2 ? 0 : shape[1]; }

  const std::int8_t* int8_data() const {
    return static_cast<const std::int8_t*>(data);
  }
  const std::uint16_t* f16_data() const {
    return static_cast<const std::uint16_t*>(data);
  }
  const float* f32_data() const { return static_cast<const float*>(data); }
};

struct LlamaQ8LayerViews {
  Q8TensorView input_layernorm;           // [hidden_size] (F16 or F32)
  Q8TensorView q_proj;                    // [hidden_size, hidden_size] (Q8_0_ROW)
  Q8TensorView k_proj;                    // [kv_dim, hidden_size] (Q8_0_ROW)
  Q8TensorView v_proj;                    // [kv_dim, hidden_size] (Q8_0_ROW)
  Q8TensorView o_proj;                    // [hidden_size, hidden_size] (Q8_0_ROW)
  Q8TensorView post_attention_layernorm;  // [hidden_size] (F16 or F32)
  Q8TensorView gate_proj;                 // [intermediate_size, hidden_size] (Q8_0_ROW)
  Q8TensorView up_proj;                   // [intermediate_size, hidden_size] (Q8_0_ROW)
  Q8TensorView down_proj;                 // [hidden_size, intermediate_size] (Q8_0_ROW)
};

struct LlamaQ8Weights {
  Q8TensorView embed_tokens;  // [vocab_size, hidden_size] (F16 or F32)
  std::vector<LlamaQ8LayerViews> layers;
  Q8TensorView final_norm;    // [hidden_size] (F16 or F32)
  Q8TensorView lm_head;       // [vocab_size, hidden_size] (F16, F32, or Q8_0_ROW)
};

// Move-only RAII zero-copy memory-mapped reader for 64-byte aligned .q8 checkpoints.
class Q8File {
 public:
  Q8File() = default;
  ~Q8File();

  Q8File(const Q8File&) = delete;
  Q8File& operator=(const Q8File&) = delete;

  Q8File(Q8File&& other) noexcept;
  Q8File& operator=(Q8File&& other) noexcept;

  static Q8File open(const std::string& path);

  bool is_open() const { return mapped_ != nullptr; }
  std::size_t file_size() const { return file_size_; }
  std::uint32_t version() const { return version_; }
  bool quantized_lm_head() const { return quantized_lm_head_; }
  const ModelConfig& config() const { return config_; }
  std::size_t num_tensors() const { return tensors_.size(); }

  bool contains(const std::string& name) const;
  const Q8TensorMeta& meta(const std::string& name) const;
  std::vector<std::string> tensor_names() const;

  // Returns a zero-copy read-only view directly into the 64-byte-aligned mmap payload.
  Q8TensorView tensor_view(const std::string& name) const;

  // Dequantizes (for Q8_0_ROW) or widens (for F16/F32) a tensor into caller-provided FP32 buffer.
  void dequantize_to_f32(const std::string& name,
                         float* dst,
                         std::size_t dst_numel) const;

  // Convenience returning an owning FP32 Tensor.
  Tensor load_dequantized_f32(const std::string& name) const;

  // Copies/converts an unquantized (F16 or F32) tensor to IEEE-754 FP16 bits.
  void copy_unquantized_to_f16(const std::string& name,
                               std::uint16_t* dst,
                               std::size_t dst_numel) const;

  // Validates the complete Llama tensor inventory and shapes and returns zero-copy views.
  LlamaQ8Weights extract_llama_weights() const;

 private:
  void close() noexcept;
  void parse_and_validate();
  Q8TensorView require_tensor(const std::string& name,
                              const std::vector<std::int64_t>& expected_shape,
                              bool require_q8) const;

  void* mapped_ = nullptr;
  std::size_t file_size_ = 0;
  std::uint32_t version_ = 0;
  bool quantized_lm_head_ = false;
  ModelConfig config_;
  std::unordered_map<std::string, Q8TensorMeta> tensors_;
};

}  // namespace llm
