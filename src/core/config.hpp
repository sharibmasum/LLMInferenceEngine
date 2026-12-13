#pragma once

#include <string>

namespace llm {

// Llama-2 / GQA model hyperparameters parsed from HuggingFace config.json.
struct ModelConfig {
  int vocab_size = 0;               // 32000 (TinyLlama-1.1B)
  int hidden_size = 0;              // 2048
  int intermediate_size = 0;        // 5632
  int num_hidden_layers = 0;        // 22
  int num_attention_heads = 0;      // 32
  int num_key_value_heads = 0;      // 4
  int max_position_embeddings = 0;  // 2048
  float rms_norm_eps = 1e-5f;       // 1e-5f
  float rope_theta = 10000.0f;      // 10000.0f
  bool tie_word_embeddings = false; // false (TinyLlama), true (Llama-3.2-1B)

  int head_dim() const { return hidden_size / num_attention_heads; }
  int kv_group_size() const { return num_attention_heads / num_key_value_heads; }
  int kv_dim() const { return num_key_value_heads * head_dim(); }

  void validate() const;

  static ModelConfig from_json_string(const std::string& json_text);
  static ModelConfig from_file(const std::string& path);
};

}  // namespace llm
