#pragma once

#include "core/config.hpp"
#include "core/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace llm {

// IEEE-754 binary16 (FP16) and bfloat16 (BF16) conversion helpers.
float f16_to_f32(std::uint16_t bits);
std::uint16_t f32_to_f16(float value);
float bf16_to_f32(std::uint16_t bits);

struct TensorMeta {
  std::string name;
  DType dtype = DType::F32;
  std::vector<std::int64_t> shape;
  std::size_t data_begin = 0;  // Offset relative to start of payload section
  std::size_t data_end = 0;    // Exclusive offset relative to start of payload section
};

struct LlamaLayerWeightViews {
  TensorView input_layernorm;           // [hidden_size]
  TensorView q_proj;                    // [hidden_size, hidden_size]
  TensorView k_proj;                    // [kv_dim, hidden_size]
  TensorView v_proj;                    // [kv_dim, hidden_size]
  TensorView o_proj;                    // [hidden_size, hidden_size]
  TensorView post_attention_layernorm;  // [hidden_size]
  TensorView gate_proj;                 // [intermediate_size, hidden_size]
  TensorView up_proj;                   // [intermediate_size, hidden_size]
  TensorView down_proj;                 // [hidden_size, intermediate_size]
};

struct LlamaWeightViews {
  TensorView embed_tokens;  // [vocab_size, hidden_size]
  std::vector<LlamaLayerWeightViews> layers;
  TensorView final_norm;    // [hidden_size]
  TensorView lm_head;       // [vocab_size, hidden_size] (aliased to embed_tokens if tied)
};

// RAII zero-copy memory-mapped reader for HuggingFace .safetensors files.
class SafetensorsFile {
 public:
  SafetensorsFile() = default;
  ~SafetensorsFile();

  SafetensorsFile(const SafetensorsFile&) = delete;
  SafetensorsFile& operator=(const SafetensorsFile&) = delete;

  SafetensorsFile(SafetensorsFile&& other) noexcept;
  SafetensorsFile& operator=(SafetensorsFile&& other) noexcept;

  static SafetensorsFile open(const std::string& path);

  bool is_open() const { return mapped_ != nullptr; }
  std::size_t file_size() const { return file_size_; }
  std::size_t num_tensors() const { return tensors_.size(); }

  bool contains(const std::string& name) const;
  const TensorMeta& meta(const std::string& name) const;
  std::vector<std::string> tensor_names() const;

  // Returns a zero-copy read-only view directly into the mmap region.
  TensorView tensor_view(const std::string& name) const;

  // Converts an F32, F16, or BF16 tensor to an owning contiguous FP32 Tensor.
  Tensor load_as_f32(const std::string& name) const;

  // Converts an F32, F16, or BF16 tensor directly into caller-provided FP32 buffer.
  void copy_to_f32(const std::string& name, float* dst, std::size_t dst_numel) const;

  // Copies/converts an F16, BF16, or F32 tensor directly into caller-provided IEEE-754 FP16 bits.
  void copy_to_f16(const std::string& name,
                   std::uint16_t* dst,
                   std::size_t dst_numel) const;

  // Validates all required Llama tensor names/shapes and returns zero-copy views.
  LlamaWeightViews extract_llama_weights(const ModelConfig& cfg) const;

 private:
  void close() noexcept;
  void parse_header();
  TensorView require_tensor(const std::string& name,
                            const std::vector<std::int64_t>& expected_shape) const;

  void* mapped_ = nullptr;
  std::size_t file_size_ = 0;
  std::size_t data_base_offset_ = 0;
  std::unordered_map<std::string, TensorMeta> tensors_;
};

}  // namespace llm
