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

TEST(ForwardCpuTest, TinyLlamaForwardPassMatchesPyTorchLogitsAndLayerDumps) {
  const std::string fixture_dir =
      std::string(LLM_SOURCE_DIR) + "/tests/fixtures/tiny_llama";
  const std::string golden_dir = fixture_dir + "/golden";

  const auto tokens = read_bin<std::int32_t>(golden_dir + "/prompt_tokens.bin");
  const auto golden_logits = read_bin<float>(golden_dir + "/logits_ref.bin");
  ASSERT_EQ(tokens.size(), 8u);

  LlamaModel model = LlamaModel::load(fixture_dir, /*max_seq_len=*/16);
  EXPECT_EQ(model.max_seq_len(), 16);
  EXPECT_GT(model.arena_bytes(), 0u);

  const int V = model.config().vocab_size;
  ASSERT_EQ(golden_logits.size(), tokens.size() * static_cast<std::size_t>(V));

  ScopedTempDir dump_dir(std::filesystem::temp_directory_path() /
                         "llm_test_forward_cpu_dumps");
  ForwardOptions opts;
  opts.last_token_only = false;
  opts.dump_layers_dir = dump_dir.path().string();

  const float* logits = model.forward_cpu(tokens, opts);

  // 1. Verify every intermediate layer checkpoint matches PyTorch FP32 <= 1e-4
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
    EXPECT_LE(err, 1e-4f) << "Layer dump " << name << " exceeded tolerance: " << err;
  }

  // 2. Verify full [T, vocab_size] logits match PyTorch FP32 <= 1e-4
  const float logits_err =
      max_abs_diff(logits, golden_logits.data(), golden_logits.size());
  EXPECT_LE(logits_err, 1e-4f) << "Logits max abs error: " << logits_err;

  // 3. Verify exact top-5 predicted token IDs at last position
  const float* last_logits =
      logits + (tokens.size() - 1) * static_cast<std::size_t>(V);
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

TEST(ForwardCpuTest, LastTokenOnlyMatchesFullForwardPass) {
  const std::string fixture_dir =
      std::string(LLM_SOURCE_DIR) + "/tests/fixtures/tiny_llama";
  const auto tokens =
      read_bin<std::int32_t>(fixture_dir + "/golden/prompt_tokens.bin");

  LlamaModel model = LlamaModel::load(fixture_dir, /*max_seq_len=*/16);
  const int V = model.config().vocab_size;

  const float* full_ptr = model.forward_cpu(tokens);
  std::vector<float> full_last(
      full_ptr + (tokens.size() - 1) * static_cast<std::size_t>(V),
      full_ptr + tokens.size() * static_cast<std::size_t>(V));

  ForwardOptions opts;
  opts.last_token_only = true;
  const float* last_ptr = model.forward_cpu(tokens, opts);

  for (int i = 0; i < V; ++i) {
    EXPECT_FLOAT_EQ(last_ptr[i], full_last[static_cast<std::size_t>(i)]);
  }
}

TEST(ForwardCpuTest, RejectsEmptyAndOversizedSequences) {
  const std::string fixture_dir =
      std::string(LLM_SOURCE_DIR) + "/tests/fixtures/tiny_llama";
  LlamaModel model = LlamaModel::load(fixture_dir, /*max_seq_len=*/4);

  EXPECT_THROW(model.forward_cpu({}), std::invalid_argument);
  EXPECT_THROW(model.forward_cpu({1, 2, 3, 4, 5}), std::invalid_argument);
}

}  // namespace
}  // namespace llm
