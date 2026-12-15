#include <gtest/gtest.h>

#include "core/config.hpp"
#include "model/kv_cache.hpp"
#include "model/llama.hpp"
#include "ops/cuda/cuda_utils.cuh"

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

TEST(KVCacheCudaTest, ContiguousLayoutAndAppendKernelOnGpu) {
  ModelConfig cfg;
  cfg.vocab_size = 256;
  cfg.hidden_size = 64;
  cfg.intermediate_size = 128;
  cfg.num_hidden_layers = 2;
  cfg.num_attention_heads = 4;
  cfg.num_key_value_heads = 2;
  cfg.max_position_embeddings = 64;

  KVCache cache;
  cache.allocate(cfg, /*max_seq_len=*/32, Device::CUDA);
  EXPECT_FALSE(cache.empty());
  EXPECT_EQ(cache.device(), Device::CUDA);

  const int kv_dim = cfg.kv_dim();
  const std::ptrdiff_t half_stride = static_cast<std::ptrdiff_t>(32) * kv_dim;
  EXPECT_EQ(cache.v_layer(0) - cache.k_layer(0), half_stride);
  EXPECT_EQ(cache.k_layer(1) - cache.v_layer(0), half_stride);

  // Append 3 tokens at pos 0, then 1 token at pos 3 on layer 1
  std::vector<float> k_pre(static_cast<std::size_t>(3 * kv_dim));
  std::vector<float> v_pre(static_cast<std::size_t>(3 * kv_dim));
  for (std::size_t i = 0; i < k_pre.size(); ++i) {
    k_pre[i] = static_cast<float>(i + 1) * 0.1f;
    v_pre[i] = -static_cast<float>(i + 1) * 0.2f;
  }

  ops::cuda::DeviceBuffer d_k(k_pre.size() * sizeof(float));
  ops::cuda::DeviceBuffer d_v(v_pre.size() * sizeof(float));
  d_k.copy_from_host(k_pre.data(), d_k.nbytes());
  d_v.copy_from_host(v_pre.data(), d_v.nbytes());

  cache.append(/*layer=*/1, d_k.as<float>(), d_v.as<float>(), /*pos=*/0, /*seq_len=*/3);
  cache.advance(3);

  std::vector<float> k_dec(static_cast<std::size_t>(kv_dim), 4.25f);
  std::vector<float> v_dec(static_cast<std::size_t>(kv_dim), -9.5f);
  d_k.copy_from_host(k_dec.data(), k_dec.size() * sizeof(float));
  d_v.copy_from_host(v_dec.data(), v_dec.size() * sizeof(float));

  cache.append(/*layer=*/1, d_k.as<float>(), d_v.as<float>(), /*pos=*/3, /*seq_len=*/1);
  cache.advance(1);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> host_k(static_cast<std::size_t>(4 * kv_dim), 0.0f);
  std::vector<float> host_v(static_cast<std::size_t>(4 * kv_dim), 0.0f);
  CUDA_CHECK(cudaMemcpy(
      host_k.data(), cache.k_layer(1), host_k.size() * sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(
      host_v.data(), cache.v_layer(1), host_v.size() * sizeof(float), cudaMemcpyDeviceToHost));

  for (std::size_t i = 0; i < k_pre.size(); ++i) {
    EXPECT_FLOAT_EQ(host_k[i], k_pre[i]);
    EXPECT_FLOAT_EQ(host_v[i], v_pre[i]);
  }
  for (int d = 0; d < kv_dim; ++d) {
    EXPECT_FLOAT_EQ(host_k[static_cast<std::size_t>(3 * kv_dim + d)], 4.25f);
    EXPECT_FLOAT_EQ(host_v[static_cast<std::size_t>(3 * kv_dim + d)], -9.5f);
  }

  EXPECT_THROW(cache.advance(29), std::out_of_range);
}

TEST(KVCacheCudaTest, GpuCachedMatchesUncachedAndCpuOver128Tokens) {
  const std::filesystem::path src_dir =
      std::filesystem::path(LLM_SOURCE_DIR) / "tests/fixtures/tiny_llama";
  ScopedTempDir ext_dir(std::filesystem::temp_directory_path() /
                        "llm_test_kv_128_cuda");
  std::filesystem::create_directories(ext_dir.path());

  {
    std::ifstream ifs(src_dir / "config.json");
    ASSERT_TRUE(ifs.is_open());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string cfg = oss.str();
    const std::string needle = "\"max_position_embeddings\": 64";
    const std::size_t pos = cfg.find(needle);
    ASSERT_NE(pos, std::string::npos);
    cfg.replace(pos, needle.size(), "\"max_position_embeddings\": 160");
    std::ofstream ofs(ext_dir.path() / "config.json");
    ofs << cfg;
    ASSERT_TRUE(ofs.good());
  }
  std::filesystem::copy_file(src_dir / "model.safetensors",
                             ext_dir.path() / "model.safetensors",
                             std::filesystem::copy_options::overwrite_existing);

  const std::vector<std::int32_t> prompt = {1, 5, 17, 42, 7, 128, 3, 99};
  constexpr int kGenTokens = 128;

  LlamaModel gpu_cached =
      LlamaModel::load(ext_dir.path().string(), /*max_seq_len=*/140, Backend::CUDA);
  LlamaModel gpu_uncached =
      LlamaModel::load(ext_dir.path().string(), /*max_seq_len=*/140, Backend::CUDA);
  LlamaModel cpu_cached =
      LlamaModel::load(ext_dir.path().string(), /*max_seq_len=*/140, Backend::CPU);
  const int V = gpu_cached.config().vocab_size;

  std::vector<std::int32_t> seq = prompt;
  ForwardOptions uncached_opts;
  uncached_opts.last_token_only = true;

  const float* gc = gpu_cached.prefill(prompt);
  const float* gu = gpu_uncached.forward(seq, uncached_opts);
  const float* cc = cpu_cached.prefill(prompt);
  EXPECT_LE(max_abs_diff(gc, gu, V), 1e-4f);
  EXPECT_LE(max_abs_diff(gc, cc, V), 1e-4f);

  std::int32_t next_tok = argmax(gc, V);
  EXPECT_EQ(next_tok, argmax(gu, V));
  EXPECT_EQ(next_tok, argmax(cc, V));
  seq.push_back(next_tok);

  for (int step = 1; step < kGenTokens; ++step) {
    gc = gpu_cached.decode_step(next_tok);
    gu = gpu_uncached.forward(seq, uncached_opts);
    cc = cpu_cached.decode_step(next_tok);

    ASSERT_LE(max_abs_diff(gc, gu, V), 1e-4f)
        << "GPU cached vs uncached drift at token " << step;
    ASSERT_LE(max_abs_diff(gc, cc, V), 1e-4f)
        << "GPU cached vs CPU cached drift at token " << step;

    const std::int32_t gc_id = argmax(gc, V);
    ASSERT_EQ(gc_id, argmax(gu, V)) << "Token mismatch vs uncached at " << step;
    ASSERT_EQ(gc_id, argmax(cc, V)) << "Token mismatch vs CPU at " << step;

    next_tok = gc_id;
    seq.push_back(next_tok);
  }
}

}  // namespace
}  // namespace llm
