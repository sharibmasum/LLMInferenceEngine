#include <gtest/gtest.h>

#include "model/llama.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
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

float max_abs_diff(const float* a, const float* b, int n) {
  float m = 0.0f;
  for (int i = 0; i < n; ++i) {
    const float d = std::fabs(a[i] - b[i]);
    if (d > m) {
      m = d;
    }
  }
  return m;
}

// Clones tiny_llama fixture into a temp directory with an expanded
// max_position_embeddings so we can test 128 generated tokens in CI.
void make_extended_tiny_fixture(const std::filesystem::path& src_dir,
                                const std::filesystem::path& dst_dir,
                                int new_max_pos) {
  std::filesystem::create_directories(dst_dir);
  std::ifstream ifs(src_dir / "config.json");
  ASSERT_TRUE(ifs.is_open());
  std::ostringstream oss;
  oss << ifs.rdbuf();
  std::string cfg = oss.str();

  const std::string needle = "\"max_position_embeddings\": 64";
  const std::size_t pos = cfg.find(needle);
  ASSERT_NE(pos, std::string::npos);
  cfg.replace(pos,
              needle.size(),
              "\"max_position_embeddings\": " + std::to_string(new_max_pos));

  std::ofstream ofs(dst_dir / "config.json");
  ASSERT_TRUE(ofs.is_open());
  ofs << cfg;
  ASSERT_TRUE(ofs.good());

  std::filesystem::copy_file(src_dir / "model.safetensors",
                             dst_dir / "model.safetensors",
                             std::filesystem::copy_options::overwrite_existing);
}

TEST(KVCacheParityCpuTest, CachedMatchesUncachedOver128GeneratedTokens) {
  const std::filesystem::path src_dir =
      std::filesystem::path(LLM_SOURCE_DIR) / "tests/fixtures/tiny_llama";
  ScopedTempDir ext_dir(std::filesystem::temp_directory_path() /
                        "llm_test_kv_128_cpu");
  make_extended_tiny_fixture(src_dir, ext_dir.path(), /*new_max_pos=*/160);

  const std::vector<std::int32_t> prompt = {1, 5, 17, 42, 7, 128, 3, 99};
  constexpr int kGenTokens = 128;

  LlamaModel cached_model =
      LlamaModel::load(ext_dir.path().string(), /*max_seq_len=*/140, Backend::CPU);
  LlamaModel uncached_model =
      LlamaModel::load(ext_dir.path().string(), /*max_seq_len=*/140, Backend::CPU);
  const int V = cached_model.config().vocab_size;

  std::vector<std::int32_t> seq = prompt;
  ForwardOptions uncached_opts;
  uncached_opts.last_token_only = true;

  // Step 0: prefill vs uncached forward
  const float* cached_logits = cached_model.prefill(prompt);
  const float* uncached_logits = uncached_model.forward(seq, uncached_opts);
  EXPECT_EQ(cached_model.cache_pos(), static_cast<int>(prompt.size()));
  EXPECT_LE(max_abs_diff(cached_logits, uncached_logits, V), 1e-5f);

  std::int32_t next_tok = argmax(cached_logits, V);
  EXPECT_EQ(next_tok, argmax(uncached_logits, V));
  seq.push_back(next_tok);

  // Steps 1..127: single-token cached decode vs full-prefix recomputation
  for (int step = 1; step < kGenTokens; ++step) {
    cached_logits = cached_model.decode_step(next_tok);
    uncached_logits = uncached_model.forward(seq, uncached_opts);
    ASSERT_EQ(cached_model.cache_pos(), static_cast<int>(seq.size()));

    const float err = max_abs_diff(cached_logits, uncached_logits, V);
    ASSERT_LE(err, 1e-5f) << "Logit drift at generated token " << step << ": " << err;

    const std::int32_t cached_next = argmax(cached_logits, V);
    const std::int32_t uncached_next = argmax(uncached_logits, V);
    ASSERT_EQ(cached_next, uncached_next)
        << "Token mismatch at generated token " << step;

    next_tok = cached_next;
    seq.push_back(next_tok);
  }
}

TEST(KVCacheParityCpuTest, ResetCacheProducesBitIdenticalRepeatedRuns) {
  const std::string fixture_dir =
      std::string(LLM_SOURCE_DIR) + "/tests/fixtures/tiny_llama";
  LlamaModel model = LlamaModel::load(fixture_dir, /*max_seq_len=*/32, Backend::CPU);
  const int V = model.config().vocab_size;
  const std::vector<std::int32_t> prompt = {1, 5, 17, 42};

  auto run_once = [&]() {
    std::vector<std::int32_t> out;
    const float* logits = model.prefill(prompt);
    std::int32_t tok = argmax(logits, V);
    out.push_back(tok);
    for (int i = 0; i < 12; ++i) {
      logits = model.decode_step(tok);
      tok = argmax(logits, V);
      out.push_back(tok);
    }
    return out;
  };

  const auto run1 = run_once();
  model.reset_cache();
  EXPECT_EQ(model.cache_pos(), 0);
  const auto run2 = run_once();
  EXPECT_EQ(run1, run2);
}

}  // namespace
}  // namespace llm
