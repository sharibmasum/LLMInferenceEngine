#include <gtest/gtest.h>

#include "model/llama.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace llm {
namespace {

class ScopedTempDir {
 public:
  explicit ScopedTempDir(std::filesystem::path dir) : dir_(std::move(dir)) {}
  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }
  const std::filesystem::path& path() const { return dir_; }

 private:
  std::filesystem::path dir_;
};

template <typename T>
std::vector<T> read_bin(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    throw std::runtime_error("Failed to open binary file: " + path);
  }
  const std::streamsize bytes = ifs.tellg();
  ifs.seekg(0, std::ios::beg);
  std::vector<T> data(static_cast<std::size_t>(bytes) / sizeof(T));
  ifs.read(reinterpret_cast<char*>(data.data()), bytes);
  return data;
}

float max_abs_diff(const float* a, const float* b, std::size_t n) {
  float max_err = 0.0f;
  for (std::size_t i = 0; i < n; ++i) {
    const float err = std::fabs(a[i] - b[i]);
    if (err > max_err) {
      max_err = err;
    }
  }
  return max_err;
}

std::int32_t argmax(const float* logits, int vocab_size) {
  std::int32_t best_id = 0;
  float best_val = logits[0];
  for (int i = 1; i < vocab_size; ++i) {
    if (logits[i] > best_val) {
      best_val = logits[i];
      best_id = i;
    }
  }
  return best_id;
}

TEST(ForwardCudaTest, TinyLlamaGpuMatchesPyTorchAndCpuAndLayerDumps) {
  const std::string fixture_dir =
      std::string(LLM_SOURCE_DIR) + "/tests/fixtures/tiny_llama";
  const std::string golden_dir = fixture_dir + "/golden";

  const auto tokens = read_bin<std::int32_t>(golden_dir + "/prompt_tokens.bin");
  const auto golden_logits = read_bin<float>(golden_dir + "/logits_ref.bin");
  ASSERT_EQ(tokens.size(), 8u);

  LlamaModel gpu_model = LlamaModel::load(fixture_dir, /*max_seq_len=*/16, Backend::CUDA);
  LlamaModel cpu_model = LlamaModel::load(fixture_dir, /*max_seq_len=*/16, Backend::CPU);
  EXPECT_EQ(gpu_model.backend(), Backend::CUDA);
  EXPECT_GT(gpu_model.gpu_weight_bytes(), 0u);
  EXPECT_GT(gpu_model.arena_bytes(), 0u);

  const int V = gpu_model.config().vocab_size;
  ASSERT_EQ(golden_logits.size(), tokens.size() * static_cast<std::size_t>(V));

  ScopedTempDir dump_dir(std::filesystem::temp_directory_path() /
                         "llm_test_forward_cuda_dumps");
  ForwardOptions opts;
  opts.last_token_only = false;
  opts.dump_layers_dir = dump_dir.path().string();

  const float* gpu_logits = gpu_model.forward(tokens, opts);
  const float* cpu_logits = cpu_model.forward(tokens);

  // 1. Verify all 6 GPU layer dumps against PyTorch golden dumps
  const std::vector<std::string> checkpoints = {
      "embed.bin",
      "layer_0_post_attn.bin",
      "layer_0_out.bin",
      "layer_1_post_attn.bin",
      "layer_1_out.bin",
      "final_norm.bin",
  };
  for (const std::string& name : checkpoints) {
    const auto ref = read_bin<float>(golden_dir + "/layer_dumps/" + name);
    const auto actual = read_bin<float>((dump_dir.path() / name).string());
    ASSERT_EQ(actual.size(), ref.size()) << "Size mismatch for " << name;
    const float err = max_abs_diff(actual.data(), ref.data(), ref.size());
    EXPECT_LE(err, 1e-3f) << "GPU layer dump " << name << " exceeded tolerance: " << err;
  }

  // 2. Verify full [T, vocab_size] GPU logits against PyTorch (<= 1e-3) and CPU (<= 1e-4)
  const float pytorch_err =
      max_abs_diff(gpu_logits, golden_logits.data(), golden_logits.size());
  const float cpu_err =
      max_abs_diff(gpu_logits, cpu_logits, golden_logits.size());
  EXPECT_LE(pytorch_err, 1e-3f) << "GPU vs PyTorch max abs error: " << pytorch_err;
  EXPECT_LE(cpu_err, 1e-4f) << "GPU vs CPU max abs error: " << cpu_err;

  // 3. Verify exact top-5 predicted token IDs at last position
  const float* last_logits =
      gpu_logits + (tokens.size() - 1) * static_cast<std::size_t>(V);
  std::vector<std::int32_t> idx(static_cast<std::size_t>(V));
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(),
                    idx.begin() + 5,
                    idx.end(),
                    [last_logits](std::int32_t a, std::int32_t b) {
                      return last_logits[a] > last_logits[b];
                    });
  const std::vector<std::int32_t> top5(idx.begin(), idx.begin() + 5);
  EXPECT_EQ(top5, (std::vector<std::int32_t>{11, 71, 148, 149, 166}));
}

TEST(ForwardCudaTest, LastTokenOnlyMatchesFullForwardPassOnGpu) {
  const std::string fixture_dir =
      std::string(LLM_SOURCE_DIR) + "/tests/fixtures/tiny_llama";
  const auto tokens =
      read_bin<std::int32_t>(fixture_dir + "/golden/prompt_tokens.bin");

  LlamaModel model = LlamaModel::load(fixture_dir, /*max_seq_len=*/16, Backend::CUDA);
  const int V = model.config().vocab_size;

  const float* full_ptr = model.forward(tokens);
  std::vector<float> full_last(
      full_ptr + (tokens.size() - 1) * static_cast<std::size_t>(V),
      full_ptr + tokens.size() * static_cast<std::size_t>(V));

  ForwardOptions opts;
  opts.last_token_only = true;
  const float* last_ptr = model.forward(tokens, opts);

  // M=1 uses warp-shuffle GEMV while M=T uses tiled GEMM; allow FP32 reduction-order drift.
  for (int i = 0; i < V; ++i) {
    EXPECT_NEAR(last_ptr[i], full_last[static_cast<std::size_t>(i)], 1e-5f);
  }
}

TEST(ForwardCudaTest, NaiveGreedyDecodeMatchesCpuTokenForToken) {
  const std::string fixture_dir =
      std::string(LLM_SOURCE_DIR) + "/tests/fixtures/tiny_llama";
  const auto prompt =
      read_bin<std::int32_t>(fixture_dir + "/golden/prompt_tokens.bin");

  LlamaModel gpu_model = LlamaModel::load(fixture_dir, /*max_seq_len=*/24, Backend::CUDA);
  LlamaModel cpu_model = LlamaModel::load(fixture_dir, /*max_seq_len=*/24, Backend::CPU);
  const int V = gpu_model.config().vocab_size;

  std::vector<std::int32_t> gpu_seq = prompt;
  std::vector<std::int32_t> cpu_seq = prompt;
  ForwardOptions opts;
  opts.last_token_only = true;

  for (int step = 0; step < 8; ++step) {
    const std::int32_t gpu_next = argmax(gpu_model.forward(gpu_seq, opts), V);
    const std::int32_t cpu_next = argmax(cpu_model.forward(cpu_seq, opts), V);
    EXPECT_EQ(gpu_next, cpu_next) << "Diverged at greedy step " << step;
    gpu_seq.push_back(gpu_next);
    cpu_seq.push_back(cpu_next);
  }
}

TEST(ForwardCudaTest, RejectsInvalidTokensAndOversizedSequencesOnGpu) {
  const std::string fixture_dir =
      std::string(LLM_SOURCE_DIR) + "/tests/fixtures/tiny_llama";
  LlamaModel model = LlamaModel::load(fixture_dir, /*max_seq_len=*/4, Backend::CUDA);

  EXPECT_THROW(model.forward({}), std::invalid_argument);
  EXPECT_THROW(model.forward({1, 2, 3, 4, 5}), std::invalid_argument);
  EXPECT_THROW(model.forward({-1}), std::out_of_range);
  EXPECT_THROW(model.forward({256}), std::out_of_range);
}

}  // namespace
}  // namespace llm
