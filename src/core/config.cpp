#include "core/config.hpp"

#include "core/json.hpp"

#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace llm {

namespace {

int read_required_int(const JsonValue& root, const std::string& key) {
  if (!root.contains(key)) {
    throw std::runtime_error("ModelConfig missing required field: " + key);
  }
  const JsonValue& val = root.at(key);
  if (!val.is_int()) {
    throw std::runtime_error("ModelConfig field '" + key + "' must be an integer");
  }
  const std::int64_t raw = val.as_int();
  if (raw < std::numeric_limits<int>::min() || raw > std::numeric_limits<int>::max()) {
    throw std::runtime_error("ModelConfig field '" + key + "' out of int range");
  }
  return static_cast<int>(raw);
}

int read_optional_int(const JsonValue& root, const std::string& key, int fallback) {
  if (!root.contains(key) || root.at(key).is_null()) {
    return fallback;
  }
  return read_required_int(root, key);
}

float read_optional_float(const JsonValue& root,
                          const std::string& key,
                          float fallback) {
  if (!root.contains(key) || root.at(key).is_null()) {
    return fallback;
  }
  const JsonValue& val = root.at(key);
  if (!val.is_number()) {
    throw std::runtime_error("ModelConfig field '" + key + "' must be numeric");
  }
  return static_cast<float>(val.as_double());
}

bool read_optional_bool(const JsonValue& root,
                        const std::string& key,
                        bool fallback) {
  if (!root.contains(key) || root.at(key).is_null()) {
    return fallback;
  }
  const JsonValue& val = root.at(key);
  if (!val.is_bool()) {
    throw std::runtime_error("ModelConfig field '" + key + "' must be a boolean");
  }
  return val.as_bool();
}

}  // namespace

void ModelConfig::validate() const {
  if (vocab_size <= 0) {
    throw std::invalid_argument("ModelConfig: vocab_size must be positive");
  }
  if (hidden_size <= 0) {
    throw std::invalid_argument("ModelConfig: hidden_size must be positive");
  }
  if (intermediate_size <= 0) {
    throw std::invalid_argument("ModelConfig: intermediate_size must be positive");
  }
  if (num_hidden_layers <= 0) {
    throw std::invalid_argument("ModelConfig: num_hidden_layers must be positive");
  }
  if (num_attention_heads <= 0) {
    throw std::invalid_argument("ModelConfig: num_attention_heads must be positive");
  }
  if (num_key_value_heads <= 0) {
    throw std::invalid_argument("ModelConfig: num_key_value_heads must be positive");
  }
  if (max_position_embeddings <= 0) {
    throw std::invalid_argument("ModelConfig: max_position_embeddings must be positive");
  }
  if (hidden_size % num_attention_heads != 0) {
    throw std::invalid_argument(
        "ModelConfig: hidden_size must be divisible by num_attention_heads");
  }
  if (head_dim() % 2 != 0) {
    throw std::invalid_argument("ModelConfig: head_dim must be even for RoPE");
  }
  if (num_key_value_heads > num_attention_heads ||
      num_attention_heads % num_key_value_heads != 0) {
    throw std::invalid_argument(
        "ModelConfig: num_attention_heads must be a positive multiple of "
        "num_key_value_heads");
  }
  if (!std::isfinite(rms_norm_eps) || rms_norm_eps <= 0.0f) {
    throw std::invalid_argument("ModelConfig: rms_norm_eps must be finite and positive");
  }
  if (!std::isfinite(rope_theta) || rope_theta <= 0.0f) {
    throw std::invalid_argument("ModelConfig: rope_theta must be finite and positive");
  }
}

ModelConfig ModelConfig::from_json_string(const std::string& json_text) {
  const JsonValue root = parse_json(json_text);
  if (!root.is_object()) {
    throw std::runtime_error("ModelConfig JSON root must be an object");
  }

  ModelConfig cfg;
  cfg.vocab_size = read_required_int(root, "vocab_size");
  cfg.hidden_size = read_required_int(root, "hidden_size");
  cfg.intermediate_size = read_required_int(root, "intermediate_size");
  cfg.num_hidden_layers = read_required_int(root, "num_hidden_layers");
  cfg.num_attention_heads = read_required_int(root, "num_attention_heads");
  cfg.num_key_value_heads =
      read_optional_int(root, "num_key_value_heads", cfg.num_attention_heads);
  cfg.max_position_embeddings = read_required_int(root, "max_position_embeddings");
  cfg.rms_norm_eps = read_optional_float(root, "rms_norm_eps", 1e-5f);

  float rope_theta = 10000.0f;
  if (root.contains("rope_theta") && !root.at("rope_theta").is_null()) {
    rope_theta = read_optional_float(root, "rope_theta", 10000.0f);
  } else if (root.contains("rope_parameters") && root.at("rope_parameters").is_object()) {
    rope_theta = read_optional_float(root.at("rope_parameters"), "rope_theta", 10000.0f);
  }
  cfg.rope_theta = rope_theta;
  cfg.tie_word_embeddings = read_optional_bool(root, "tie_word_embeddings", false);

  cfg.validate();
  return cfg;
}

ModelConfig ModelConfig::from_file(const std::string& path) {
  std::ifstream file(path);
  if (!file.is_open()) {
    throw std::runtime_error("Failed to open config file: " + path);
  }
  std::ostringstream buffer;
  buffer << file.rdbuf();
  return from_json_string(buffer.str());
}

}  // namespace llm
