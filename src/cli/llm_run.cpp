#include "core/tokenizer.hpp"
#include "model/llama.hpp"
#include "model/sampler.hpp"

#if LLM_CUDA_ENABLED
#include "ops/cuda/timer.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kTeslaT4PeakBwGbS = 320.0;

void print_usage(const char* prog) {
  std::cerr
      << "Usage: " << prog << " --model <dir> (--prompt <text> | --prompt-file <path>)\n"
      << "Options:\n"
      << "  --model <dir>        Directory with config.json, model.safetensors, tokenizer.json\n"
      << "  --prompt <text>      Input prompt text\n"
      << "  --prompt-file <path> Read prompt text from file\n"
      << "  --max-tokens <N>     Maximum number of new tokens to generate (default: 128)\n"
      << "  --temp <float>       Sampling temperature; 0.0 = greedy (default: 0.0)\n"
      << "  --top-k <int>        Top-k filtering; 0 = disabled (default: 0)\n"
      << "  --top-p <float>      Top-p nucleus cutoff in (0, 1] (default: 1.0)\n"
      << "  --seed <uint64>      Deterministic RNG seed (default: 42)\n"
      << "  --backend <cpu|cuda> Execution backend (default: "
#if LLM_CUDA_ENABLED
      << "cuda"
#else
      << "cpu"
#endif
      << ")\n"
      << "  --precision <fp32|fp16|int8> Precision mode (default: fp32; fp16/int8 require cuda)\n"
      << "  --q8-path <file>     Optional explicit .q8 checkpoint path for --precision int8\n"
      << "  --use-dp4a           Use sm_75 __dp4a W8A8 decode GEMV (with --precision int8)\n"
      << "  --use-cublas         Dispatch GEMM/GEMV through cuBLAS for ablation benchmarking\n"
      << "  --no-fusion          Disable fused CUDA decode kernels for ablation benchmarking\n"
      << "  --max-seq-len <N>    Override KV cache / arena sequence capacity\n"
      << "  --no-eos             Do not stop early on EOS token (useful for benchmarking)\n"
      << "  --quiet              Suppress generated text output on stdout\n"
      << "  --csv-out <path>     Append a telemetry CSV row (PRD Section 8.4 format)\n"
      << "  -h, --help           Show this help message\n";
}

std::string read_text_file(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    throw std::runtime_error("Failed to open prompt file: " + path);
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

// Estimates weight bytes streamed per single-token decode step (all layer
// weights + final norm + lm_head, plus 1 row of embed_tokens).
double estimate_decode_weight_bytes(const llm::ModelConfig& cfg,
                                    llm::Precision precision,
                                    bool lm_head_quantized) {
  const double V = static_cast<double>(cfg.vocab_size);
  const double H = static_cast<double>(cfg.hidden_size);
  const double I = static_cast<double>(cfg.intermediate_size);
  const double KV = static_cast<double>(cfg.kv_dim());
  const double L = static_cast<double>(cfg.num_hidden_layers);

  if (precision == llm::Precision::INT8) {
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
  const double elem_bytes = (precision == llm::Precision::FP16)
                                ? static_cast<double>(sizeof(std::uint16_t))
                                : static_cast<double>(sizeof(float));
  return total_params * elem_bytes;
}

class ScopedStepTimer {
 public:
  explicit ScopedStepTimer(llm::Backend backend)
#if LLM_CUDA_ENABLED
      : backend_(backend)
#endif
  {
    (void)backend;
  }

  void start() {
#if LLM_CUDA_ENABLED
    if (backend_ == llm::Backend::CUDA) {
      gpu_timer_.start();
      return;
    }
#endif
    cpu_start_ = std::chrono::steady_clock::now();
  }

  double stop_ms() {
#if LLM_CUDA_ENABLED
    if (backend_ == llm::Backend::CUDA) {
      return static_cast<double>(gpu_timer_.stop_ms());
    }
#endif
    const auto end = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(end - cpu_start_).count();
  }

 private:
  std::chrono::steady_clock::time_point cpu_start_{};
#if LLM_CUDA_ENABLED
  llm::Backend backend_;
  llm::ops::cuda::GpuEventTimer gpu_timer_;
#endif
};

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string model_dir;
    std::string q8_path;
    std::string prompt;
    std::string prompt_file;
    bool has_prompt_arg = false;
    int max_tokens = 128;
    llm::SamplerConfig sampler_cfg;
    int max_seq_len = 0;
    bool stop_on_eos = true;
    bool quiet = false;
    bool use_cublas = false;
    bool use_fusion = true;
    bool use_dp4a = false;
    std::string csv_out_path;
#if LLM_CUDA_ENABLED
    std::string backend_str = "cuda";
#else
    std::string backend_str = "cpu";
#endif
    std::string precision_str = "fp32";

    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      auto require_val = [&](const std::string& flag) -> std::string {
        if (i + 1 >= argc) {
          throw std::invalid_argument("Missing value for " + flag);
        }
        return argv[++i];
      };

      if (arg == "-h" || arg == "--help") {
        print_usage(argv[0]);
        return 0;
      } else if (arg == "--model") {
        model_dir = require_val(arg);
      } else if (arg == "--prompt") {
        prompt = require_val(arg);
        has_prompt_arg = true;
      } else if (arg == "--prompt-file") {
        prompt_file = require_val(arg);
      } else if (arg == "--max-tokens") {
        max_tokens = std::stoi(require_val(arg));
      } else if (arg == "--temp") {
        sampler_cfg.temperature = std::stof(require_val(arg));
      } else if (arg == "--top-k") {
        sampler_cfg.top_k = std::stoi(require_val(arg));
      } else if (arg == "--top-p") {
        sampler_cfg.top_p = std::stof(require_val(arg));
      } else if (arg == "--seed") {
        sampler_cfg.seed = std::stoull(require_val(arg));
      } else if (arg == "--backend") {
        backend_str = require_val(arg);
      } else if (arg == "--precision") {
        precision_str = require_val(arg);
      } else if (arg == "--q8-path") {
        q8_path = require_val(arg);
      } else if (arg == "--use-dp4a") {
        use_dp4a = true;
      } else if (arg == "--max-seq-len") {
        max_seq_len = std::stoi(require_val(arg));
      } else if (arg == "--no-eos") {
        stop_on_eos = false;
      } else if (arg == "--quiet") {
        quiet = true;
      } else if (arg == "--use-cublas") {
        use_cublas = true;
      } else if (arg == "--no-fusion") {
        use_fusion = false;
      } else if (arg == "--csv-out") {
        csv_out_path = require_val(arg);
      } else {
        throw std::invalid_argument("Unknown argument: " + arg);
      }
    }

    if (model_dir.empty()) {
      print_usage(argv[0]);
      return 1;
    }
    if (!has_prompt_arg && prompt_file.empty()) {
      throw std::invalid_argument("Specify either --prompt or --prompt-file");
    }
    if (!prompt_file.empty()) {
      prompt = read_text_file(prompt_file);
    }
    if (max_tokens <= 0) {
      throw std::invalid_argument("--max-tokens must be positive");
    }

    llm::Backend exec_backend = llm::Backend::CPU;
    if (backend_str == "cpu") {
      exec_backend = llm::Backend::CPU;
    } else if (backend_str == "cuda") {
      exec_backend = llm::Backend::CUDA;
    } else {
      throw std::invalid_argument("Unsupported backend '" + backend_str +
                                  "' (expected 'cpu' or 'cuda')");
    }

    llm::Precision exec_precision = llm::Precision::FP32;
    if (precision_str == "fp32") {
      exec_precision = llm::Precision::FP32;
    } else if (precision_str == "fp16") {
      exec_precision = llm::Precision::FP16;
    } else if (precision_str == "int8") {
      exec_precision = llm::Precision::INT8;
    } else {
      throw std::invalid_argument("Unsupported precision '" + precision_str +
                                  "' (expected 'fp32', 'fp16', or 'int8')");
    }

    const std::filesystem::path dir(model_dir);
    const llm::BpeTokenizer tokenizer =
        llm::BpeTokenizer::from_file((dir / "tokenizer.json").string());
    const std::vector<std::int32_t> prompt_ids =
        tokenizer.encode(prompt, /*add_bos=*/true);
    if (prompt_ids.empty()) {
      throw std::runtime_error("Tokenizer produced empty token sequence");
    }

    const llm::ModelConfig cfg_peek =
        llm::ModelConfig::from_file((dir / "config.json").string());
    const int needed_seq =
        static_cast<int>(prompt_ids.size()) + max_tokens + 1;
    const int requested_max_seq =
        (max_seq_len > 0)
            ? max_seq_len
            : std::min(needed_seq, cfg_peek.max_position_embeddings);

    const std::string load_target =
        (exec_precision == llm::Precision::INT8 && !q8_path.empty()) ? q8_path : model_dir;
    const auto load_t0 = std::chrono::steady_clock::now();
    llm::LlamaModel::set_use_cublas(use_cublas);
    llm::LlamaModel model = llm::LlamaModel::load(
        load_target, requested_max_seq, exec_backend, exec_precision);
    model.set_use_fusion(use_fusion);
    model.set_use_dp4a(use_dp4a);
    const auto load_t1 = std::chrono::steady_clock::now();
    const double load_ms =
        std::chrono::duration<double, std::milli>(load_t1 - load_t0).count();

    llm::Sampler sampler(model.config().vocab_size, sampler_cfg);
    llm::BpeTokenizer::StreamDecoder streamer(tokenizer, /*skip_special_tokens=*/true);

    ScopedStepTimer prefill_timer(exec_backend);
    ScopedStepTimer decode_timer(exec_backend);

    // 1. Prefill prompt -> first generated token (TTFT)
    prefill_timer.start();
    const float* logits = model.prefill(prompt_ids);
    std::int32_t next_token = sampler.sample(logits);
    const double ttft_ms = prefill_timer.stop_ms();

    int generated_tokens = 0;
    int decode_steps = 0;
    double decode_ms = 0.0;

    if (!stop_on_eos || next_token != tokenizer.eos_id()) {
      ++generated_tokens;
      if (!quiet) {
        const std::string piece = streamer.push(next_token);
        if (!piece.empty()) {
          std::cout << piece << std::flush;
        }
      }

      // 2. Autoregressive single-token decode loop
      if (generated_tokens < max_tokens && model.cache_pos() < model.max_seq_len()) {
        decode_timer.start();
        while (generated_tokens < max_tokens && model.cache_pos() < model.max_seq_len()) {
          logits = model.decode_step(next_token);
          next_token = sampler.sample(logits);
          ++decode_steps;

          if (stop_on_eos && next_token == tokenizer.eos_id()) {
            break;
          }
          ++generated_tokens;
          if (!quiet) {
            const std::string piece = streamer.push(next_token);
            if (!piece.empty()) {
              std::cout << piece << std::flush;
            }
          }
        }
        decode_ms = decode_timer.stop_ms();
      }
    }

    if (!quiet) {
      const std::string tail = streamer.flush();
      if (!tail.empty()) {
        std::cout << tail;
      }
      std::cout << "\n" << std::flush;
    }

    const int prompt_len = static_cast<int>(prompt_ids.size());
    const double prefill_tok_s =
        (ttft_ms > 0.0) ? (static_cast<double>(prompt_len) / (ttft_ms / 1000.0)) : 0.0;
    const double decode_tok_s =
        (decode_steps > 0 && decode_ms > 0.0)
            ? (static_cast<double>(decode_steps) / (decode_ms / 1000.0))
            : 0.0;
    const double tpot_ms =
        (decode_steps > 0) ? (decode_ms / static_cast<double>(decode_steps)) : 0.0;

    const double kv_elem_bytes = (exec_precision == llm::Precision::FP32)
                                     ? static_cast<double>(sizeof(float))
                                     : static_cast<double>(sizeof(std::uint16_t));
    const double avg_ctx =
        static_cast<double>(prompt_len) + 0.5 * static_cast<double>(decode_steps);
    const double kv_read_bytes_per_step =
        static_cast<double>(model.config().num_hidden_layers) * 2.0 * avg_ctx *
        static_cast<double>(model.config().kv_dim()) * kv_elem_bytes;
    const double bytes_per_decode_step =
        estimate_decode_weight_bytes(
            model.config(), exec_precision, model.lm_head_quantized()) +
        kv_read_bytes_per_step;
    const double eff_bw_gb_s =
        (decode_steps > 0 && decode_ms > 0.0)
            ? ((bytes_per_decode_step * static_cast<double>(decode_steps)) /
               (decode_ms / 1000.0) / 1e9)
            : 0.0;
    const double pct_peak_bw = (eff_bw_gb_s / kTeslaT4PeakBwGbS) * 100.0;

    const double vram_mb =
        (exec_backend == llm::Backend::CUDA)
            ? static_cast<double>(model.gpu_weight_bytes() + model.kv_cache_bytes() +
                                  model.arena_bytes()) /
                  (1024.0 * 1024.0)
            : 0.0;

    const std::string prec_upper =
        (exec_precision == llm::Precision::INT8)
            ? "INT8"
            : ((exec_precision == llm::Precision::FP16) ? "FP16" : "FP32");
    std::string mode_tag;
    if (exec_backend == llm::Backend::CUDA) {
      mode_tag += use_fusion ? ", fused" : ", unfused";
    }
    if (exec_precision == llm::Precision::INT8) {
      mode_tag += use_dp4a ? ", W8A8 dp4a" : ", W8A16";
    }
    if (use_cublas) {
      mode_tag += ", cuBLAS ablation";
    }
    std::cerr << std::fixed << std::setprecision(2);
    std::cerr << "\n--- Telemetry (" << backend_str << ", " << prec_upper
              << " + KV Cache" << mode_tag << ") ---\n";
    std::cerr << "Load time:     " << load_ms << " ms\n";
    std::cerr << "Prompt tokens: " << prompt_len << "\n";
    std::cerr << "Generated:     " << generated_tokens << " tokens (" << decode_steps
              << " decode steps)\n";
    std::cerr << "TTFT:          " << ttft_ms << " ms\n";
    std::cerr << "Prefill:       " << prefill_tok_s << " tok/s\n";
    std::cerr << "Decode:        " << decode_tok_s << " tok/s (" << tpot_ms
              << " ms/tok)\n";
    std::cerr << "Achieved BW:   " << eff_bw_gb_s << " GB/s (" << pct_peak_bw
              << "% of 320 GB/s T4 peak)\n";
    if (exec_backend == llm::Backend::CUDA) {
      std::cerr << "VRAM used:     " << vram_mb << " MiB (weights="
                << static_cast<double>(model.gpu_weight_bytes()) / (1024.0 * 1024.0)
                << ", kv="
                << static_cast<double>(model.kv_cache_bytes()) / (1024.0 * 1024.0)
                << ", arena="
                << static_cast<double>(model.arena_bytes()) / (1024.0 * 1024.0)
                << ")\n";
    }

    if (!csv_out_path.empty()) {
      const std::filesystem::path out_p(csv_out_path);
      if (out_p.has_parent_path()) {
        std::filesystem::create_directories(out_p.parent_path());
      }
      const bool write_header = !std::filesystem::exists(out_p) ||
                                std::filesystem::file_size(out_p) == 0;
      std::ofstream ofs(out_p, std::ios::app);
      if (!ofs.is_open()) {
        throw std::runtime_error("Failed to open CSV output: " + csv_out_path);
      }
      if (write_header) {
        ofs << "engine,variant,precision,prompt_len,gen_len,ttft_ms_median,"
               "prefill_tok_s,decode_tok_s_median,decode_tok_s_p95,eff_bw_gb_s,"
               "pct_peak_bw,vram_mb,ppl_wikitext2\n";
      }
      std::string variant =
          (exec_precision == llm::Precision::INT8)
              ? ("phase3b_int8_" + backend_str)
              : ((exec_precision == llm::Precision::FP16)
                     ? ("phase3a_fp16_" + backend_str)
                     : ("phase2_kv_" + backend_str));
      if (exec_precision == llm::Precision::INT8 && use_dp4a) {
        variant += "_dp4a";
      }
      if (!use_fusion && exec_backend == llm::Backend::CUDA) {
        variant += "_unfused";
      }
      if (use_cublas) {
        variant += "_cublas";
      }
      ofs << std::fixed << std::setprecision(2)
          << "llm_engine," << variant << "," << precision_str << "," << prompt_len << ","
          << generated_tokens << "," << ttft_ms << "," << prefill_tok_s << ","
          << decode_tok_s << "," << decode_tok_s << "," << eff_bw_gb_s << ","
          << pct_peak_bw << "," << vram_mb << ",NA\n";
    }

    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}
