#pragma once

#include "core/config.hpp"
#include "model/llama.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace llm::bench {

constexpr double kTeslaT4PeakBwGbS = 320.0;

inline constexpr const char* kSection84CsvHeader =
    "engine,variant,precision,prompt_len,gen_len,ttft_ms_median,prefill_tok_s,"
    "decode_tok_s_median,decode_tok_s_p95,eff_bw_gb_s,pct_peak_bw,vram_mb,ppl_wikitext2";

// Linear-interpolation percentile matching numpy.percentile(..., method="linear").
inline double compute_percentile(std::vector<double> values, double pct) {
  if (values.empty()) {
    throw std::invalid_argument("compute_percentile: empty sample vector");
  }
  if (pct < 0.0 || pct > 100.0) {
    throw std::invalid_argument("compute_percentile: percentile must be in [0, 100]");
  }
  std::sort(values.begin(), values.end());
  if (values.size() == 1) {
    return values.front();
  }
  const double rank = (pct / 100.0) * static_cast<double>(values.size() - 1);
  const auto lo = static_cast<std::size_t>(std::floor(rank));
  const auto hi = static_cast<std::size_t>(std::ceil(rank));
  const double frac = rank - static_cast<double>(lo);
  return values[lo] + frac * (values[hi] - values[lo]);
}

inline double compute_median(const std::vector<double>& values) {
  return compute_percentile(values, 50.0);
}

// Estimates weight bytes streamed per single-token decode step (all layer
// weights + final norm + lm_head, plus 1 row of embed_tokens).
inline double estimate_decode_weight_bytes(const ModelConfig& cfg,
                                           Precision precision,
                                           bool lm_head_quantized) {
  const double V = static_cast<double>(cfg.vocab_size);
  const double H = static_cast<double>(cfg.hidden_size);
  const double I = static_cast<double>(cfg.intermediate_size);
  const double KV = static_cast<double>(cfg.kv_dim());
  const double L = static_cast<double>(cfg.num_hidden_layers);

  if (precision == Precision::INT8) {
    const double linear_weight_bytes_per_layer =
        (2.0 * H * H + 2.0 * KV * H + 3.0 * I * H) * sizeof(std::int8_t);
    const double linear_scale_bytes_per_layer =
        (2.0 * H + 2.0 * KV + 2.0 * I + H) * sizeof(float);
    const double norm_bytes_per_layer = 2.0 * H * sizeof(std::uint16_t);
    const double embed_and_final_norm_bytes = 2.0 * H * sizeof(std::uint16_t);
    const double lm_head_bytes =
        lm_head_quantized ? (V * H * sizeof(std::int8_t) + V * sizeof(float))
                          : (V * H * sizeof(std::uint16_t));
    return embed_and_final_norm_bytes +
           L * (linear_weight_bytes_per_layer + linear_scale_bytes_per_layer +
                norm_bytes_per_layer) +
           lm_head_bytes;
  }

  const double per_layer_params =
      2.0 * H +                // input_layernorm + post_attention_layernorm
      2.0 * H * H +            // q_proj + o_proj
      2.0 * KV * H +           // k_proj + v_proj
      3.0 * I * H;             // gate_proj + up_proj + down_proj
  const double total_params =
      H +                      // single token embedding row
      L * per_layer_params +
      H +                      // final_norm
      V * H;                   // lm_head
  const double elem_bytes = (precision == Precision::FP16)
                                ? static_cast<double>(sizeof(std::uint16_t))
                                : static_cast<double>(sizeof(float));
  return total_params * elem_bytes;
}

// Estimates average total DRAM bytes read per decode step (weights + KV cache reads).
inline double estimate_decode_step_bytes(const ModelConfig& cfg,
                                         Precision precision,
                                         bool lm_head_quantized,
                                         int prompt_len,
                                         int decode_steps) {
  const double kv_elem_bytes = (precision == Precision::FP32)
                                   ? static_cast<double>(sizeof(float))
                                   : static_cast<double>(sizeof(std::uint16_t));
  const double avg_ctx =
      static_cast<double>(prompt_len) + 0.5 * static_cast<double>(decode_steps);
  const double kv_read_bytes_per_step =
      static_cast<double>(cfg.num_hidden_layers) * 2.0 * avg_ctx *
      static_cast<double>(cfg.kv_dim()) * kv_elem_bytes;
  return estimate_decode_weight_bytes(cfg, precision, lm_head_quantized) +
         kv_read_bytes_per_step;
}

// Builds a deterministic token sequence of exact length prompt_len using valid
// non-EOS token IDs within [0, vocab_size).
inline std::vector<std::int32_t> build_deterministic_prompt(int prompt_len,
                                                            int vocab_size,
                                                            std::int32_t bos_id = 1,
                                                            std::int32_t eos_id = 2) {
  if (prompt_len <= 0) {
    throw std::invalid_argument("build_deterministic_prompt: prompt_len must be positive");
  }
  if (vocab_size <= 0) {
    throw std::invalid_argument("build_deterministic_prompt: vocab_size must be positive");
  }

  std::vector<std::int32_t> tokens;
  tokens.reserve(static_cast<std::size_t>(prompt_len));
  const std::int32_t first_tok = (bos_id >= 0 && bos_id < vocab_size) ? bos_id : 0;
  tokens.push_back(first_tok);

  std::int32_t candidate = 3 % vocab_size;
  for (int i = 1; i < prompt_len; ++i) {
    while (vocab_size > 2 && (candidate == eos_id || candidate == bos_id)) {
      candidate = (candidate + 1) % vocab_size;
    }
    tokens.push_back(candidate);
    candidate = (candidate + 1) % vocab_size;
  }
  return tokens;
}

inline std::string format_section84_metadata(const std::string& gpu,
                                             const std::string& driver,
                                             const std::string& cuda_ver,
                                             const std::string& nvcc_ver,
                                             const std::string& model,
                                             const std::string& llama_cpp_commit,
                                             const std::string& date_iso) {
  std::ostringstream oss;
  oss << "# gpu=" << gpu << ", driver=" << driver << ", cuda=" << cuda_ver
      << ", nvcc=" << nvcc_ver << ", model=" << model
      << ", llama_cpp_commit=" << llama_cpp_commit << ", date=" << date_iso;
  return oss.str();
}

struct BenchmarkRow {
  std::string engine = "llm_engine";
  std::string variant;
  std::string precision;
  int prompt_len = 0;
  int gen_len = 0;
  double ttft_ms_median = 0.0;
  double prefill_tok_s = 0.0;
  double decode_tok_s_median = 0.0;
  double decode_tok_s_p95 = 0.0;
  double eff_bw_gb_s = 0.0;
  double pct_peak_bw = 0.0;
  double vram_mb = 0.0;
  std::string ppl_wikitext2 = "NA";
};

inline std::string format_section84_row(const BenchmarkRow& row) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(2)
      << row.engine << "," << row.variant << "," << row.precision << ","
      << row.prompt_len << "," << row.gen_len << "," << row.ttft_ms_median << ","
      << row.prefill_tok_s << "," << row.decode_tok_s_median << ","
      << row.decode_tok_s_p95 << "," << row.eff_bw_gb_s << "," << row.pct_peak_bw << ","
      << row.vram_mb << "," << row.ppl_wikitext2;
  return oss.str();
}

}  // namespace llm::bench
