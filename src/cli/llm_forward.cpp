#include "model/llama.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
  std::cerr
      << "Usage: " << prog << " --model <dir> (--tokens <id,...> | --tokens-file <bin> | --batch-jobs <tsv>)\n"
      << "Options:\n"
      << "  --model <dir>         Directory containing config.json and model.safetensors\n"
      << "  --backend <cpu|cuda>  Execution backend (default: cpu)\n"
      << "  --precision <fp32|fp16|int8> Precision mode (default: fp32; fp16/int8 require cuda)\n"
      << "  --q8-path <file>      Optional explicit .q8 checkpoint path for --precision int8\n"
      << "  --use-dp4a            Use sm_75 __dp4a W8A8 decode GEMV (with --precision int8)\n"
      << "  --use-cublas          Dispatch matmul through cuBLAS for ablation benchmarking\n"
      << "  --tokens <id,...>     Comma-separated input token IDs\n"
      << "  --tokens-file <bin>   Little-endian int32 binary file of input token IDs\n"
      << "  --batch-jobs <tsv>    TSV manifest (<tokens.bin>\\t<logits.bin>\\t<last_only 0|1>) reusing one model load\n"
      << "  --dump-logits <bin>   Write output FP32 logits binary\n"
      << "  --dump-layers <dir>   Write per-layer FP32 activation dumps\n"
      << "  --last-only           Compute/dump only the final position logits [vocab_size]\n"
      << "  --greedy-steps <N>    Run N naive uncached greedy decode steps after forward\n"
      << "  --verify-kv-steps <N> Verify KV-cached greedy decode matches uncached over N tokens\n"
      << "  --max-seq-len <N>     Override activation arena max sequence length\n"
      << "  -h, --help            Show this help message\n";
}

std::vector<std::int32_t> parse_tokens_csv(const std::string& raw) {
  std::vector<std::int32_t> ids;
  std::stringstream ss(raw);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) {
      ids.push_back(static_cast<std::int32_t>(std::stoi(item)));
    }
  }
  if (ids.empty()) {
    throw std::invalid_argument("--tokens must contain at least one integer token ID");
  }
  return ids;
}

std::vector<std::int32_t> read_tokens_bin(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    throw std::runtime_error("Failed to open tokens file: " + path);
  }
  const std::streamsize bytes = ifs.tellg();
  if (bytes <= 0 || (bytes % static_cast<std::streamsize>(sizeof(std::int32_t))) != 0) {
    throw std::runtime_error("Invalid int32 tokens file size: " + path);
  }
  ifs.seekg(0, std::ios::beg);
  std::vector<std::int32_t> ids(static_cast<std::size_t>(bytes) / sizeof(std::int32_t));
  ifs.read(reinterpret_cast<char*>(ids.data()), bytes);
  return ids;
}

void write_logits_bin(const std::string& path, const float* data, std::size_t count) {
  const std::filesystem::path out_path(path);
  if (out_path.has_parent_path()) {
    std::filesystem::create_directories(out_path.parent_path());
  }
  std::ofstream ofs(out_path, std::ios::binary);
  if (!ofs.is_open()) {
    throw std::runtime_error("Failed to open logits output file: " + path);
  }
  ofs.write(reinterpret_cast<const char*>(data),
            static_cast<std::streamsize>(count * sizeof(float)));
  if (!ofs.good()) {
    throw std::runtime_error("Failed while writing logits output file: " + path);
  }
}

struct BatchJob {
  std::vector<std::int32_t> tokens;
  std::string logits_out_path;
  bool last_only = false;
};

std::vector<BatchJob> read_batch_manifest(const std::string& manifest_path) {
  std::ifstream ifs(manifest_path);
  if (!ifs.is_open()) {
    throw std::runtime_error("Failed to open batch manifest: " + manifest_path);
  }
  std::vector<BatchJob> jobs;
  std::string line;
  int line_num = 0;
  while (std::getline(ifs, line)) {
    ++line_num;
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty() || line[0] == '#') {
      continue;
    }
    const std::size_t tab1 = line.find('\t');
    const std::size_t tab2 =
        (tab1 == std::string::npos) ? std::string::npos : line.find('\t', tab1 + 1);
    if (tab1 == std::string::npos || tab2 == std::string::npos ||
        line.find('\t', tab2 + 1) != std::string::npos) {
      throw std::invalid_argument("Invalid batch manifest line " + std::to_string(line_num) +
                                  ": expected 3 tab-separated columns");
    }
    const std::string tok_path = line.substr(0, tab1);
    const std::string out_path = line.substr(tab1 + 1, tab2 - tab1 - 1);
    const std::string last_flag = line.substr(tab2 + 1);
    if (tok_path.empty() || out_path.empty() ||
        (last_flag != "0" && last_flag != "1")) {
      throw std::invalid_argument("Invalid batch manifest fields on line " +
                                  std::to_string(line_num));
    }
    BatchJob job;
    job.tokens = read_tokens_bin(tok_path);
    job.logits_out_path = out_path;
    job.last_only = (last_flag == "1");
    jobs.push_back(std::move(job));
  }
  if (jobs.empty()) {
    throw std::invalid_argument("Batch manifest contains no jobs: " + manifest_path);
  }
  return jobs;
}

std::vector<std::int32_t> topk_ids(const float* logits, int vocab_size, int k) {
  const int count = std::min(k, vocab_size);
  std::vector<std::int32_t> idx(static_cast<std::size_t>(vocab_size));
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(),
                    idx.begin() + count,
                    idx.end(),
                    [logits](std::int32_t a, std::int32_t b) {
                      return logits[a] > logits[b];
                    });
  idx.resize(static_cast<std::size_t>(count));
  return idx;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string model_dir;
    std::string q8_path;
    std::string backend = "cpu";
    std::string precision = "fp32";
    std::string tokens_csv;
    std::string tokens_file;
    std::string batch_jobs_path;
    std::string dump_logits_path;
    std::string dump_layers_dir;
    bool last_only = false;
    bool use_cublas = false;
    bool use_dp4a = false;
    int greedy_steps = 0;
    int verify_kv_steps = 0;
    int max_seq_len = 0;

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
      } else if (arg == "--backend") {
        backend = require_val(arg);
      } else if (arg == "--precision") {
        precision = require_val(arg);
      } else if (arg == "--q8-path") {
        q8_path = require_val(arg);
      } else if (arg == "--use-dp4a") {
        use_dp4a = true;
      } else if (arg == "--tokens") {
        tokens_csv = require_val(arg);
      } else if (arg == "--tokens-file") {
        tokens_file = require_val(arg);
      } else if (arg == "--batch-jobs") {
        batch_jobs_path = require_val(arg);
      } else if (arg == "--dump-logits") {
        dump_logits_path = require_val(arg);
      } else if (arg == "--dump-layers") {
        dump_layers_dir = require_val(arg);
      } else if (arg == "--last-only") {
        last_only = true;
      } else if (arg == "--use-cublas") {
        use_cublas = true;
      } else if (arg == "--greedy-steps") {
        greedy_steps = std::stoi(require_val(arg));
      } else if (arg == "--verify-kv-steps") {
        verify_kv_steps = std::stoi(require_val(arg));
      } else if (arg == "--max-seq-len") {
        max_seq_len = std::stoi(require_val(arg));
      } else {
        throw std::invalid_argument("Unknown argument: " + arg);
      }
    }

    if (model_dir.empty()) {
      print_usage(argv[0]);
      return 1;
    }

    llm::Backend exec_backend = llm::Backend::CPU;
    if (backend == "cpu") {
      exec_backend = llm::Backend::CPU;
    } else if (backend == "cuda") {
      exec_backend = llm::Backend::CUDA;
    } else {
      throw std::invalid_argument("Unsupported backend '" + backend +
                                  "' (expected 'cpu' or 'cuda')");
    }

    llm::Precision exec_precision = llm::Precision::FP32;
    if (precision == "fp32") {
      exec_precision = llm::Precision::FP32;
    } else if (precision == "fp16") {
      exec_precision = llm::Precision::FP16;
    } else if (precision == "int8") {
      exec_precision = llm::Precision::INT8;
    } else {
      throw std::invalid_argument("Unsupported precision '" + precision +
                                  "' (expected 'fp32', 'fp16', or 'int8')");
    }

    const int input_modes = (!tokens_csv.empty() ? 1 : 0) +
                            (!tokens_file.empty() ? 1 : 0) +
                            (!batch_jobs_path.empty() ? 1 : 0);
    if (input_modes != 1) {
      throw std::invalid_argument(
          "Specify exactly one of --tokens, --tokens-file, or --batch-jobs");
    }

    if (!batch_jobs_path.empty()) {
      if (!dump_logits_path.empty() || !dump_layers_dir.empty() ||
          greedy_steps > 0 || verify_kv_steps > 0) {
        throw std::invalid_argument(
            "--batch-jobs cannot be combined with --dump-logits, --dump-layers, "
            "--greedy-steps, or --verify-kv-steps");
      }
      const std::vector<BatchJob> jobs = read_batch_manifest(batch_jobs_path);
      int max_job_seq = 0;
      for (const auto& job : jobs) {
        max_job_seq = std::max(max_job_seq, static_cast<int>(job.tokens.size()));
      }
      const int requested_max_seq = (max_seq_len > 0) ? max_seq_len : max_job_seq;

      const std::string load_target =
          (exec_precision == llm::Precision::INT8 && !q8_path.empty()) ? q8_path : model_dir;
      const auto t0 = std::chrono::steady_clock::now();
      llm::LlamaModel::set_use_cublas(use_cublas);
      llm::LlamaModel model = llm::LlamaModel::load(
          load_target, requested_max_seq, exec_backend, exec_precision);
      model.set_use_dp4a(use_dp4a);
      const auto t1 = std::chrono::steady_clock::now();

      const int V = model.config().vocab_size;
      for (const auto& job : jobs) {
        llm::ForwardOptions opts;
        opts.last_token_only = job.last_only;
        const float* logits = model.forward(job.tokens, opts);
        const std::size_t out_count =
            job.last_only ? static_cast<std::size_t>(V)
                          : job.tokens.size() * static_cast<std::size_t>(V);
        write_logits_bin(job.logits_out_path, logits, out_count);
      }
      const auto t2 = std::chrono::steady_clock::now();

      const double load_ms =
          std::chrono::duration<double, std::milli>(t1 - t0).count();
      const double fwd_ms =
          std::chrono::duration<double, std::milli>(t2 - t1).count();
      std::cout << std::fixed << std::setprecision(2);
      std::cout << "Backend:     " << backend << "\n";
      std::cout << "Precision:   " << precision << "\n";
      std::cout << "Batch jobs:  " << jobs.size() << "\n";
      std::cout << "Vocab size:  " << V << "\n";
      std::cout << "Load time:   " << load_ms << " ms\n";
      std::cout << "Forward:     " << fwd_ms << " ms\n";
      return 0;
    }

    std::vector<std::int32_t> tokens =
        !tokens_csv.empty() ? parse_tokens_csv(tokens_csv) : read_tokens_bin(tokens_file);

    const int needed_seq =
        static_cast<int>(tokens.size()) + std::max({0, greedy_steps, verify_kv_steps});
    const int requested_max_seq = (max_seq_len > 0) ? max_seq_len : needed_seq;

    const std::string load_target =
        (exec_precision == llm::Precision::INT8 && !q8_path.empty()) ? q8_path : model_dir;
    const auto t0 = std::chrono::steady_clock::now();
    llm::LlamaModel::set_use_cublas(use_cublas);
    llm::LlamaModel model = llm::LlamaModel::load(
        load_target, requested_max_seq, exec_backend, exec_precision);
    model.set_use_dp4a(use_dp4a);
    const auto t1 = std::chrono::steady_clock::now();

    llm::ForwardOptions opts;
    opts.last_token_only = last_only;
    opts.dump_layers_dir = dump_layers_dir;

    const float* logits = model.forward(tokens, opts);
    const auto t2 = std::chrono::steady_clock::now();

    const int V = model.config().vocab_size;
    const std::size_t out_count =
        last_only ? static_cast<std::size_t>(V)
                  : tokens.size() * static_cast<std::size_t>(V);
    if (!dump_logits_path.empty()) {
      write_logits_bin(dump_logits_path, logits, out_count);
    }

    const float* last_logits =
        last_only ? logits : logits + (tokens.size() - 1) * static_cast<std::size_t>(V);
    const auto top5 = topk_ids(last_logits, V, 5);

    const double load_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double fwd_ms =
        std::chrono::duration<double, std::milli>(t2 - t1).count();

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Backend:     " << backend << "\n";
    std::cout << "Precision:   " << precision << "\n";
    std::cout << "Seq len:     " << tokens.size() << "\n";
    std::cout << "Vocab size:  " << V << "\n";
    std::cout << "Load time:   " << load_ms << " ms\n";
    std::cout << "Forward:     " << fwd_ms << " ms\n";
    if (exec_backend == llm::Backend::CUDA) {
      const double weights_mb =
          static_cast<double>(model.gpu_weight_bytes()) / (1024.0 * 1024.0);
      const double arena_mb =
          static_cast<double>(model.arena_bytes()) / (1024.0 * 1024.0);
      std::cout << "GPU weights: " << weights_mb << " MiB\n";
      std::cout << "GPU arena:   " << arena_mb << " MiB\n";
    }
    std::cout << "Top-5 IDs:   [";
    for (std::size_t i = 0; i < top5.size(); ++i) {
      if (i > 0) {
        std::cout << ", ";
      }
      std::cout << top5[i] << " (" << std::setprecision(4) << last_logits[top5[i]] << ")";
    }
    std::cout << "]\n";

    if (greedy_steps > 0) {
      std::vector<std::int32_t> seq = tokens;
      std::vector<std::int32_t> generated;
      generated.reserve(static_cast<std::size_t>(greedy_steps));
      generated.push_back(top5[0]);
      seq.push_back(top5[0]);

      llm::ForwardOptions step_opts;
      step_opts.last_token_only = true;
      for (int step = 1; step < greedy_steps; ++step) {
        const float* step_logits = model.forward(seq, step_opts);
        const std::int32_t next_id = topk_ids(step_logits, V, 1)[0];
        generated.push_back(next_id);
        seq.push_back(next_id);
      }

      std::cout << "Greedy (" << greedy_steps << "): [";
      for (std::size_t i = 0; i < generated.size(); ++i) {
        if (i > 0) {
          std::cout << ", ";
        }
        std::cout << generated[i];
      }
      std::cout << "]\n";
    }

    if (verify_kv_steps > 0) {
      std::vector<std::int32_t> cached_ids;
      std::vector<std::int32_t> uncached_ids;
      cached_ids.reserve(static_cast<std::size_t>(verify_kv_steps));
      uncached_ids.reserve(static_cast<std::size_t>(verify_kv_steps));

      const float* prefill_logits = model.prefill(tokens);
      std::int32_t cur = topk_ids(prefill_logits, V, 1)[0];
      cached_ids.push_back(cur);
      for (int step = 1; step < verify_kv_steps; ++step) {
        const float* dec_logits = model.decode_step(cur);
        cur = topk_ids(dec_logits, V, 1)[0];
        cached_ids.push_back(cur);
      }

      std::vector<std::int32_t> seq = tokens;
      llm::ForwardOptions step_opts;
      step_opts.last_token_only = true;
      for (int step = 0; step < verify_kv_steps; ++step) {
        const float* step_logits = model.forward(seq, step_opts);
        const std::int32_t next_id = topk_ids(step_logits, V, 1)[0];
        uncached_ids.push_back(next_id);
        seq.push_back(next_id);
      }

      if (cached_ids != uncached_ids) {
        for (int i = 0; i < verify_kv_steps; ++i) {
          if (cached_ids[static_cast<std::size_t>(i)] !=
              uncached_ids[static_cast<std::size_t>(i)]) {
            throw std::runtime_error(
                "KV-cache mismatch at generated token " + std::to_string(i) +
                " (cached=" + std::to_string(cached_ids[static_cast<std::size_t>(i)]) +
                ", uncached=" +
                std::to_string(uncached_ids[static_cast<std::size_t>(i)]) + ")");
          }
        }
      }
      std::cout << "KV parity:   PASS (" << verify_kv_steps << "/" << verify_kv_steps
                << " tokens identical to uncached)\n";
    }

    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}
