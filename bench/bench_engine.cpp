#include "bench_stats.hpp"
#include "core/config.hpp"
#include "core/tokenizer.hpp"
#include "model/llama.hpp"
#include "model/sampler.hpp"

#if LLM_CUDA_ENABLED
#include "ops/cuda/timer.hpp"
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
  std::cerr
      << "Usage: " << prog << " --model <dir> [options]\n"
      << "Options:\n"
      << "  --model <dir>             Directory with config.json and model.safetensors\n"
      << "  --q8-path <file>          Explicit .q8 checkpoint path for --precision int8\n"
      << "  --backend <cpu|cuda>      Execution backend (default: "
#if LLM_CUDA_ENABLED
      << "cuda"
#else
      << "cpu"
#endif
      << ")\n"
      << "  --precision <fp32|fp16|int8> Precision mode (default: fp32)\n"
      << "  --variant <name>          Override CSV variant label\n"
      << "  --prompt-len <N>          Synthetic prompt token count (default: 32)\n"
      << "  --gen-len <N>             Decode steps per trial (default: 128)\n"
      << "  --prompt <text>           Optional prompt text (overrides --prompt-len)\n"
      << "  --tokens <id1,id2,...>    Optional comma-separated token IDs (overrides --prompt-len)\n"
      << "  --warmup <N>              Warmup runs before timing (default: 2)\n"
      << "  --trials <N>              Timed trials for median/p95 stats (default: 7)\n"
      << "  --max-seq-len <N>         Override KV cache / arena sequence capacity\n"
      << "  --seed <uint64>           Deterministic sampler seed (default: 42)\n"
      << "  --use-dp4a                Use sm_75 __dp4a W8A8 decode GEMV (--precision int8)\n"
      << "  --use-cublas              Dispatch linear projections through cuBLAS\n"
      << "  --no-fusion               Disable fused CUDA decode kernels\n"
      << "  --naive-matmul            Use Phase 2 naive 16x16 FP32 matmul kernel\n"
      << "  --ppl <value>             Perplexity string for CSV ppl_wikitext2 column (default: NA)\n"
      << "  --csv-out <path>          Append Section 8.4 CSV row to path\n"
      << "  --no-csv-header           Do not emit metadata/CSV headers even if creating file\n"
      << "  --gpu-name <str>          Override GPU name in CSV metadata header\n"
      << "  --driver-version <str>    Override driver version in CSV metadata header\n"
      << "  --cuda-version <str>      Override CUDA runtime version in CSV metadata header\n"
      << "  --nvcc-version <str>      Override nvcc version in CSV metadata header\n"
      << "  --llama-cpp-commit <str>  Override llama.cpp commit hash in CSV metadata header\n"
      << "  -h, --help                Show this help message\n";
}

std::vector<std::int32_t> parse_token_csv(const std::string& raw) {
  std::vector<std::int32_t> ids;
  std::stringstream ss(raw);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (item.empty()) {
      throw std::invalid_argument("Empty token ID in --tokens");
    }
    ids.push_back(std::stoi(item));
  }
  if (ids.empty()) {
    throw std::invalid_argument("--tokens must contain at least one token ID");
  }
  return ids;
}

std::string current_utc_iso8601() {
  const std::time_t now = std::time(nullptr);
  std::tm utc_tm{};
#if defined(_WIN32)
  gmtime_s(&utc_tm, &now);
#else
  gmtime_r(&now, &utc_tm);
#endif
  char buf[32];
  if (std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &utc_tm) == 0) {
    return "unknown";
  }
  return std::string(buf);
}

class StepTimer {
 public:
  explicit StepTimer(llm::Backend backend)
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

std::string default_variant_name(const std::string& backend_str,
                                 llm::Precision precision,
                                 bool use_naive_matmul,
                                 bool use_fusion,
                                 bool use_dp4a,
                                 bool use_cublas) {
  std::string variant;
  if (precision == llm::Precision::INT8) {
    variant = use_dp4a ? "phase3b_int8_dp4a_" : "phase3b_int8_w8a16_";
  } else if (precision == llm::Precision::FP16) {
    variant = "phase3a_fp16_";
    if (!use_fusion) {
      variant += "unfused_";
    } else if (!use_cublas) {
      variant += "fused_";
    }
  } else if (use_naive_matmul) {
    variant = "phase2_fp32_naive_";
  } else {
    variant = "phase3a_fp32_opt_";
  }
  variant += backend_str;
  if (use_cublas) {
    variant += "_cublas";
  }
  return variant;
}

void detect_hardware_metadata(llm::Backend backend,
                              std::string& gpu_name,
                              std::string& driver_ver,
                              std::string& cuda_ver) {
#if LLM_CUDA_ENABLED
  if (backend == llm::Backend::CUDA) {
    if (gpu_name.empty()) {
      cudaDeviceProp prop{};
      if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        gpu_name = prop.name;
      } else {
        gpu_name = "CUDA GPU";
      }
    }
    if (cuda_ver.empty()) {
      int rt_ver = 0;
      if (cudaRuntimeGetVersion(&rt_ver) == cudaSuccess && rt_ver > 0) {
        cuda_ver = std::to_string(rt_ver / 1000) + "." + std::to_string((rt_ver % 1000) / 10);
      } else {
        cuda_ver = "unknown";
      }
    }
    if (driver_ver.empty()) {
      int drv_ver = 0;
      if (cudaDriverGetVersion(&drv_ver) == cudaSuccess && drv_ver > 0) {
        driver_ver = std::to_string(drv_ver / 1000) + "." + std::to_string((drv_ver % 1000) / 10);
      } else {
        driver_ver = "unknown";
      }
    }
    return;
  }
#endif
  (void)backend;
  if (gpu_name.empty()) {
    gpu_name = "CPU";
  }
  if (driver_ver.empty()) {
    driver_ver = "NA";
  }
  if (cuda_ver.empty()) {
    cuda_ver = "NA";
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string model_dir;
    std::string q8_path;
    std::string variant_override;
    std::string prompt_text;
    std::string tokens_csv;
    bool has_prompt = false;
    bool has_tokens = false;
    int prompt_len = 32;
    int gen_len = 128;
    int warmup = 2;
    int trials = 7;
    int max_seq_len = 0;
    std::uint64_t seed = 42;
    bool use_dp4a = false;
    bool use_cublas = false;
    bool use_fusion = true;
    bool use_naive_matmul = false;
    std::string ppl_str = "NA";
    std::string csv_out_path;
    bool no_csv_header = false;
    std::string gpu_name;
    std::string driver_ver;
    std::string cuda_ver;
    std::string nvcc_ver = "NA";
    std::string llama_cpp_commit = "NA";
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
      } else if (arg == "--q8-path") {
        q8_path = require_val(arg);
      } else if (arg == "--backend") {
        backend_str = require_val(arg);
      } else if (arg == "--precision") {
        precision_str = require_val(arg);
      } else if (arg == "--variant") {
        variant_override = require_val(arg);
      } else if (arg == "--prompt-len") {
        prompt_len = std::stoi(require_val(arg));
      } else if (arg == "--gen-len") {
        gen_len = std::stoi(require_val(arg));
      } else if (arg == "--prompt") {
        prompt_text = require_val(arg);
        has_prompt = true;
      } else if (arg == "--tokens") {
        tokens_csv = require_val(arg);
        has_tokens = true;
      } else if (arg == "--warmup") {
        warmup = std::stoi(require_val(arg));
      } else if (arg == "--trials") {
        trials = std::stoi(require_val(arg));
      } else if (arg == "--max-seq-len") {
        max_seq_len = std::stoi(require_val(arg));
      } else if (arg == "--seed") {
        seed = std::stoull(require_val(arg));
      } else if (arg == "--use-dp4a") {
        use_dp4a = true;
      } else if (arg == "--use-cublas") {
        use_cublas = true;
      } else if (arg == "--no-fusion") {
        use_fusion = false;
      } else if (arg == "--naive-matmul") {
        use_naive_matmul = true;
      } else if (arg == "--ppl") {
        ppl_str = require_val(arg);
      } else if (arg == "--csv-out") {
        csv_out_path = require_val(arg);
      } else if (arg == "--no-csv-header") {
        no_csv_header = true;
      } else if (arg == "--gpu-name") {
        gpu_name = require_val(arg);
      } else if (arg == "--driver-version") {
        driver_ver = require_val(arg);
      } else if (arg == "--cuda-version") {
        cuda_ver = require_val(arg);
      } else if (arg == "--nvcc-version") {
        nvcc_ver = require_val(arg);
      } else if (arg == "--llama-cpp-commit") {
        llama_cpp_commit = require_val(arg);
      } else {
        throw std::invalid_argument("Unknown argument: " + arg);
      }
    }

    if (model_dir.empty()) {
      print_usage(argv[0]);
      return 1;
    }
    if (prompt_len <= 0 || gen_len <= 0) {
      throw std::invalid_argument("--prompt-len and --gen-len must be positive");
    }
    if (warmup < 0 || trials <= 0) {
      throw std::invalid_argument("--warmup must be >= 0 and --trials must be > 0");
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

    if (use_naive_matmul && exec_precision != llm::Precision::FP32) {
      throw std::invalid_argument("--naive-matmul is only supported with --precision fp32");
    }

    const std::filesystem::path dir(model_dir);
    const llm::ModelConfig cfg_peek =
        llm::ModelConfig::from_file((dir / "config.json").string());

    std::vector<std::int32_t> prompt_ids;
    if (has_tokens) {
      prompt_ids = parse_token_csv(tokens_csv);
    } else if (has_prompt) {
      const std::filesystem::path tok_path = dir / "tokenizer.json";
      if (!std::filesystem::exists(tok_path)) {
        throw std::runtime_error("--prompt requires tokenizer.json in " + model_dir);
      }
      const llm::BpeTokenizer tokenizer = llm::BpeTokenizer::from_file(tok_path.string());
      prompt_ids = tokenizer.encode(prompt_text, /*add_bos=*/true);
    } else {
      const std::filesystem::path tok_path = dir / "tokenizer.json";
      if (std::filesystem::exists(tok_path) && cfg_peek.vocab_size >= 256) {
        const llm::BpeTokenizer tokenizer = llm::BpeTokenizer::from_file(tok_path.string());
        const std::vector<std::int32_t> seed_ids = tokenizer.encode(
            "Explain how GPU memory bandwidth and warp reductions accelerate "
            "autoregressive transformer decoding on modern hardware. ",
            /*add_bos=*/false);
        if (!seed_ids.empty()) {
          prompt_ids.reserve(static_cast<std::size_t>(prompt_len));
          prompt_ids.push_back(tokenizer.bos_id());
          for (int i = 1; i < prompt_len; ++i) {
            prompt_ids.push_back(
                seed_ids[static_cast<std::size_t>(i - 1) % seed_ids.size()]);
          }
        }
      }
      if (prompt_ids.empty()) {
        prompt_ids = llm::bench::build_deterministic_prompt(prompt_len, cfg_peek.vocab_size);
      }
    }

    const int actual_prompt_len = static_cast<int>(prompt_ids.size());
    const int needed_seq = actual_prompt_len + gen_len + 2;
    const int requested_max_seq =
        (max_seq_len > 0) ? max_seq_len : std::min(needed_seq, cfg_peek.max_position_embeddings);
    if (requested_max_seq < actual_prompt_len + gen_len) {
      throw std::invalid_argument(
          "Requested prompt_len + gen_len exceeds model max_position_embeddings (" +
          std::to_string(cfg_peek.max_position_embeddings) + ")");
    }

    const std::string load_target =
        (exec_precision == llm::Precision::INT8 && !q8_path.empty()) ? q8_path : model_dir;

    llm::LlamaModel::set_use_cublas(use_cublas);
    llm::LlamaModel::set_use_naive_matmul(use_naive_matmul);
    llm::LlamaModel model = llm::LlamaModel::load(
        load_target, requested_max_seq, exec_backend, exec_precision);
    model.set_use_fusion(use_fusion);
    model.set_use_dp4a(use_dp4a);

    llm::SamplerConfig sampler_cfg;
    sampler_cfg.temperature = 0.0f;
    sampler_cfg.seed = seed;
    llm::Sampler sampler(model.config().vocab_size, sampler_cfg);

    StepTimer prefill_timer(exec_backend);
    StepTimer decode_timer(exec_backend);

    const double bytes_per_decode_step = llm::bench::estimate_decode_step_bytes(
        model.config(), exec_precision, model.lm_head_quantized(), actual_prompt_len, gen_len);

    std::vector<double> ttft_ms_samples;
    std::vector<double> prefill_tok_s_samples;
    std::vector<double> decode_tok_s_samples;
    std::vector<double> tpot_ms_samples;
    std::vector<double> eff_bw_samples;
    std::vector<double> pct_bw_samples;

    ttft_ms_samples.reserve(static_cast<std::size_t>(trials));
    prefill_tok_s_samples.reserve(static_cast<std::size_t>(trials));
    decode_tok_s_samples.reserve(static_cast<std::size_t>(trials));
    tpot_ms_samples.reserve(static_cast<std::size_t>(trials));
    eff_bw_samples.reserve(static_cast<std::size_t>(trials));
    pct_bw_samples.reserve(static_cast<std::size_t>(trials));

    const int total_runs = warmup + trials;
    for (int run_idx = 0; run_idx < total_runs; ++run_idx) {
      model.reset_cache();

      prefill_timer.start();
      const float* logits = model.prefill(prompt_ids);
      std::int32_t next_token = sampler.sample(logits);
      const double ttft_ms = prefill_timer.stop_ms();

      decode_timer.start();
      for (int step = 0; step < gen_len; ++step) {
        logits = model.decode_step(next_token);
        next_token = sampler.sample(logits);
      }
      const double decode_ms = decode_timer.stop_ms();

      if (run_idx >= warmup) {
        const double prefill_tok_s =
            (ttft_ms > 0.0) ? (static_cast<double>(actual_prompt_len) / (ttft_ms / 1000.0)) : 0.0;
        const double decode_tok_s =
            (decode_ms > 0.0) ? (static_cast<double>(gen_len) / (decode_ms / 1000.0)) : 0.0;
        const double tpot_ms = decode_ms / static_cast<double>(gen_len);
        const double eff_bw_gb_s =
            (decode_ms > 0.0)
                ? ((bytes_per_decode_step * static_cast<double>(gen_len)) /
                   (decode_ms / 1000.0) / 1e9)
                : 0.0;
        const double pct_peak_bw = (eff_bw_gb_s / llm::bench::kTeslaT4PeakBwGbS) * 100.0;

        ttft_ms_samples.push_back(ttft_ms);
        prefill_tok_s_samples.push_back(prefill_tok_s);
        decode_tok_s_samples.push_back(decode_tok_s);
        tpot_ms_samples.push_back(tpot_ms);
        eff_bw_samples.push_back(eff_bw_gb_s);
        pct_bw_samples.push_back(pct_peak_bw);
      }
    }

    const double vram_mb =
        (exec_backend == llm::Backend::CUDA)
            ? static_cast<double>(model.gpu_weight_bytes() + model.kv_cache_bytes() +
                                  model.arena_bytes()) /
                  (1024.0 * 1024.0)
            : 0.0;

    llm::bench::BenchmarkRow row;
    row.engine = "llm_engine";
    row.variant = variant_override.empty()
                      ? default_variant_name(backend_str,
                                             exec_precision,
                                             use_naive_matmul,
                                             use_fusion,
                                             use_dp4a,
                                             use_cublas)
                      : variant_override;
    row.precision = precision_str;
    row.prompt_len = actual_prompt_len;
    row.gen_len = gen_len;
    row.ttft_ms_median = llm::bench::compute_median(ttft_ms_samples);
    row.prefill_tok_s = llm::bench::compute_median(prefill_tok_s_samples);
    row.decode_tok_s_median = llm::bench::compute_median(decode_tok_s_samples);
    row.decode_tok_s_p95 = llm::bench::compute_percentile(decode_tok_s_samples, 95.0);
    row.eff_bw_gb_s = llm::bench::compute_median(eff_bw_samples);
    row.pct_peak_bw = llm::bench::compute_median(pct_bw_samples);
    row.vram_mb = vram_mb;
    row.ppl_wikitext2 = ppl_str;

    const double tpot_median_ms = llm::bench::compute_median(tpot_ms_samples);
    const double tpot_p95_ms = llm::bench::compute_percentile(tpot_ms_samples, 95.0);

    std::cout << std::fixed << std::setprecision(2)
              << "[" << row.variant << "] p=" << row.prompt_len << " g=" << row.gen_len
              << " warmup=" << warmup << " trials=" << trials
              << " | TTFT=" << row.ttft_ms_median << " ms (" << row.prefill_tok_s << " tok/s)"
              << " | Decode median=" << row.decode_tok_s_median << " tok/s (" << tpot_median_ms
              << " ms/tok)"
              << ", p95=" << row.decode_tok_s_p95 << " tok/s (p95 lat=" << tpot_p95_ms
              << " ms/tok)"
              << " | BW=" << row.eff_bw_gb_s << " GB/s (" << row.pct_peak_bw << "% T4)"
              << " | VRAM=" << row.vram_mb << " MiB\n";

    if (!csv_out_path.empty()) {
      const std::filesystem::path out_p(csv_out_path);
      if (out_p.has_parent_path()) {
        std::filesystem::create_directories(out_p.parent_path());
      }
      const bool needs_header =
          !no_csv_header &&
          (!std::filesystem::exists(out_p) || std::filesystem::file_size(out_p) == 0);
      std::ofstream ofs(out_p, std::ios::app);
      if (!ofs.is_open()) {
        throw std::runtime_error("Failed to open CSV output: " + csv_out_path);
      }
      if (needs_header) {
        detect_hardware_metadata(exec_backend, gpu_name, driver_ver, cuda_ver);
        ofs << llm::bench::format_section84_metadata(gpu_name,
                                                     driver_ver,
                                                     cuda_ver,
                                                     nvcc_ver,
                                                     model_dir,
                                                     llama_cpp_commit,
                                                     current_utc_iso8601())
            << "\n";
        ofs << llm::bench::kSection84CsvHeader << "\n";
      }
      ofs << llm::bench::format_section84_row(row) << "\n";
    }

    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}
