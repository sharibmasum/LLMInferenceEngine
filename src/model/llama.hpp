#pragma once

#include "core/config.hpp"
#include "core/safetensors.hpp"
#include "core/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace llm {

// Single contiguous pre-allocated FP32 scratchpad partitioned into 64-byte-aligned
// slices. Eliminates dynamic allocations during the forward pass (NFR-04).
struct CpuActivationArena {
  std::vector<float> storage;
  int max_seq_len = 0;

  float* x = nullptr;         // [max_seq_len, hidden_size]
  float* h = nullptr;         // [max_seq_len, hidden_size]
  float* q = nullptr;         // [max_seq_len, hidden_size]
  float* k = nullptr;         // [max_seq_len, kv_dim]
  float* v = nullptr;         // [max_seq_len, kv_dim]
  float* attn_out = nullptr;  // [max_seq_len, hidden_size]
  float* proj_out = nullptr;  // [max_seq_len, hidden_size]
  float* gate = nullptr;      // [max_seq_len, intermediate_size]
  float* up = nullptr;        // [max_seq_len, intermediate_size]
  float* scores = nullptr;    // [max_seq_len]
  float* logits = nullptr;    // [max_seq_len, vocab_size]

  void allocate(const ModelConfig& cfg, int max_seq);
  std::size_t total_bytes() const { return storage.size() * sizeof(float); }
};

struct ForwardOptions {
  // Compute LM head only for the final token position (returns [vocab_size]
  // instead of [seq_len, vocab_size]).
  bool last_token_only = false;

  // Optional output directory for layer activation dumps matching golden_ref.py:
  // embed.bin, layer_{i}_post_attn.bin, layer_{i}_out.bin, final_norm.bin.
  std::string dump_layers_dir;
};

struct LlamaLayerF32Weights {
  const float* input_layernorm = nullptr;
  const float* q_proj = nullptr;
  const float* k_proj = nullptr;
  const float* v_proj = nullptr;
  const float* o_proj = nullptr;
  const float* post_attention_layernorm = nullptr;
  const float* gate_proj = nullptr;
  const float* up_proj = nullptr;
  const float* down_proj = nullptr;
};

// Standalone Llama-2 / GQA model executing FP32 forward passes on CPU (Phase 1a).
class LlamaModel {
 public:
  // Loads config.json and model.safetensors from model_dir, pre-allocating
  // the activation arena for sequences up to max_seq_len (0 => config default).
  static LlamaModel load(const std::string& model_dir, int max_seq_len = 0);

  const ModelConfig& config() const { return config_; }
  int max_seq_len() const { return arena_.max_seq_len; }
  std::size_t arena_bytes() const { return arena_.total_bytes(); }

  // Executes one full uncached FP32 forward pass on CPU.
  // Returns a non-owning pointer into the internal logits buffer:
  //   - [vocab_size] when opts.last_token_only == true
  //   - [tokens.size(), vocab_size] when opts.last_token_only == false
  const float* forward_cpu(const std::vector<std::int32_t>& tokens,
                           const ForwardOptions& opts = {});

 private:
  const float* resolve_f32_weight(const std::string& name);

  ModelConfig config_;
  SafetensorsFile safetensors_;
  // Materialized FP32 buffers for F16/BF16 or unaligned mmap tensors.
  std::vector<Tensor> converted_weights_;

  const float* embed_tokens_ = nullptr;
  std::vector<LlamaLayerF32Weights> layers_;
  const float* final_norm_ = nullptr;
  const float* lm_head_ = nullptr;

  CpuActivationArena arena_;
};

}  // namespace llm
