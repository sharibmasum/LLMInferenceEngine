#include <gtest/gtest.h>

#include "ops/cpu/ops.hpp"
#include "ops/cuda/cuda_utils.cuh"
#include "ops/cuda/ops.cuh"

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace llm::ops::cuda {
namespace {

constexpr float kParityTol = 1e-5f;

std::vector<float> make_random_vec(std::size_t n, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = dist(rng);
  }
  return out;
}

void expect_parity(const std::vector<float>& gpu_out,
                   const std::vector<float>& cpu_out,
                   float tol = kParityTol) {
  ASSERT_EQ(gpu_out.size(), cpu_out.size());
  float max_err = 0.0f;
  for (std::size_t i = 0; i < gpu_out.size(); ++i) {
    const float err = std::fabs(gpu_out[i] - cpu_out[i]);
    if (err > max_err) {
      max_err = err;
    }
    EXPECT_LE(err, tol) << "Mismatch at index " << i << " (gpu=" << gpu_out[i]
                        << ", cpu=" << cpu_out[i] << ")";
  }
  EXPECT_LE(max_err, tol);
}

TEST(CudaOpsTest, EmbeddingLookupMatchesCpu) {
  const int seq_len = 9;
  const int vocab_size = 256;
  const int hidden_size = 64;
  const std::vector<std::int32_t> tokens = {1, 0, 255, 17, 42, 128, 3, 99, 64};
  const auto table = make_random_vec(vocab_size * hidden_size, 11);

  std::vector<float> cpu_out(seq_len * hidden_size, 0.0f);
  cpu::embedding_lookup(
      tokens.data(), table.data(), cpu_out.data(), seq_len, vocab_size, hidden_size);

  DeviceBuffer d_tokens(tokens.size() * sizeof(std::int32_t));
  DeviceBuffer d_table(table.size() * sizeof(float));
  DeviceBuffer d_out(cpu_out.size() * sizeof(float));
  d_tokens.copy_from_host(tokens.data(), d_tokens.nbytes());
  d_table.copy_from_host(table.data(), d_table.nbytes());

  embedding_lookup(d_tokens.as<std::int32_t>(),
                   d_table.as<float>(),
                   d_out.as<float>(),
                   seq_len,
                   vocab_size,
                   hidden_size);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> gpu_out(cpu_out.size(), 0.0f);
  d_out.copy_to_host(gpu_out.data(), d_out.nbytes());
  expect_parity(gpu_out, cpu_out, 0.0f);
}

TEST(CudaOpsTest, RMSNormMatchesCpuAcrossWidths) {
  for (int hidden_size : {64, 2048}) {
    const int seq_len = 7;
    const float eps = 1e-5f;
    const auto x = make_random_vec(static_cast<std::size_t>(seq_len * hidden_size), 21);
    const auto w = make_random_vec(static_cast<std::size_t>(hidden_size), 22);

    std::vector<float> cpu_out(x.size(), 0.0f);
    cpu::rmsnorm(x.data(), w.data(), cpu_out.data(), seq_len, hidden_size, eps);

    DeviceBuffer d_x(x.size() * sizeof(float));
    DeviceBuffer d_w(w.size() * sizeof(float));
    DeviceBuffer d_out(x.size() * sizeof(float));
    d_x.copy_from_host(x.data(), d_x.nbytes());
    d_w.copy_from_host(w.data(), d_w.nbytes());

    rmsnorm(d_x.as<float>(), d_w.as<float>(), d_out.as<float>(), seq_len, hidden_size, eps);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> gpu_out(x.size(), 0.0f);
    d_out.copy_to_host(gpu_out.data(), d_out.nbytes());
    expect_parity(gpu_out, cpu_out);
  }
}

TEST(CudaOpsTest, MatMulMatchesCpuOddAndDecodeShapes) {
  struct Shape {
    int M;
    int N;
    int K;
    float tol;
  };
  // GPU compiles dot products with FMA (fma.rn.f32), while x86 CPU without
  // -mfma uses separate mul+add; allow 1e-4 drift across K=2048 accumulations.
  const std::vector<Shape> shapes = {
      {7, 131, 67, kParityTol},  // odd non-multiple-of-16 dimensions
      {1, 256, 2048, 1e-4f},     // T=1 TinyLlama KV projection shape
  };

  for (const auto& s : shapes) {
    const auto x = make_random_vec(static_cast<std::size_t>(s.M * s.K), 31);
    const auto w = make_random_vec(static_cast<std::size_t>(s.N * s.K), 32);
    std::vector<float> cpu_y(static_cast<std::size_t>(s.M * s.N), 0.0f);
    cpu::matmul(x.data(), w.data(), cpu_y.data(), s.M, s.N, s.K);

    DeviceBuffer d_x(x.size() * sizeof(float));
    DeviceBuffer d_w(w.size() * sizeof(float));
    DeviceBuffer d_y(cpu_y.size() * sizeof(float));
    d_x.copy_from_host(x.data(), d_x.nbytes());
    d_w.copy_from_host(w.data(), d_w.nbytes());

    matmul(d_x.as<float>(), d_w.as<float>(), d_y.as<float>(), s.M, s.N, s.K);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> gpu_y(cpu_y.size(), 0.0f);
    d_y.copy_to_host(gpu_y.data(), d_y.nbytes());
    expect_parity(gpu_y, cpu_y, s.tol);
  }
}

TEST(CudaOpsTest, RoPEMatchesCpuForTinyLlamaGQA) {
  const int seq_len = 13;
  const int n_heads = 32;
  const int n_kv_heads = 4;
  const int head_dim = 64;
  const int pos_offset = 19;
  const float theta = 10000.0f;

  auto cpu_q = make_random_vec(
      static_cast<std::size_t>(seq_len * n_heads * head_dim), 41);
  auto cpu_k = make_random_vec(
      static_cast<std::size_t>(seq_len * n_kv_heads * head_dim), 42);
  const auto orig_q = cpu_q;
  const auto orig_k = cpu_k;

  cpu::rope(cpu_q.data(),
            cpu_k.data(),
            seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            pos_offset,
            theta);

  DeviceBuffer d_q(orig_q.size() * sizeof(float));
  DeviceBuffer d_k(orig_k.size() * sizeof(float));
  d_q.copy_from_host(orig_q.data(), d_q.nbytes());
  d_k.copy_from_host(orig_k.data(), d_k.nbytes());

  rope(d_q.as<float>(),
       d_k.as<float>(),
       seq_len,
       n_heads,
       n_kv_heads,
       head_dim,
       pos_offset,
       theta);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> gpu_q(orig_q.size(), 0.0f);
  std::vector<float> gpu_k(orig_k.size(), 0.0f);
  d_q.copy_to_host(gpu_q.data(), d_q.nbytes());
  d_k.copy_to_host(gpu_k.data(), d_k.nbytes());

  expect_parity(gpu_q, cpu_q);
  expect_parity(gpu_k, cpu_k);
}

TEST(CudaOpsTest, CausalGQAAttentionMatchesCpuPrefillAndDecode) {
  // TinyLlama-1.1B GQA geometry (32 Q heads, 4 KV heads, head_dim=64) with odd seq_len=13
  const int seq_len = 13;
  const int n_heads = 32;
  const int n_kv_heads = 4;
  const int head_dim = 64;

  const auto q = make_random_vec(
      static_cast<std::size_t>(seq_len * n_heads * head_dim), 51);
  const auto k = make_random_vec(
      static_cast<std::size_t>(seq_len * n_kv_heads * head_dim), 52);
  const auto v = make_random_vec(
      static_cast<std::size_t>(seq_len * n_kv_heads * head_dim), 53);

  std::vector<float> cpu_scores(static_cast<std::size_t>(seq_len), 0.0f);
  std::vector<float> cpu_out(q.size(), 0.0f);
  cpu::causal_gqa_attention(q.data(),
                            k.data(),
                            v.data(),
                            cpu_out.data(),
                            cpu_scores.data(),
                            seq_len,
                            seq_len,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            /*pos_offset=*/0);

  DeviceBuffer d_q(q.size() * sizeof(float));
  DeviceBuffer d_k(k.size() * sizeof(float));
  DeviceBuffer d_v(v.size() * sizeof(float));
  DeviceBuffer d_out(q.size() * sizeof(float));
  DeviceBuffer d_scores(
      static_cast<std::size_t>(seq_len * n_heads * seq_len) * sizeof(float));
  d_q.copy_from_host(q.data(), d_q.nbytes());
  d_k.copy_from_host(k.data(), d_k.nbytes());
  d_v.copy_from_host(v.data(), d_v.nbytes());

  causal_gqa_attention(d_q.as<float>(),
                       d_k.as<float>(),
                       d_v.as<float>(),
                       d_out.as<float>(),
                       d_scores.as<float>(),
                       seq_len,
                       seq_len,
                       seq_len,
                       n_heads,
                       n_kv_heads,
                       head_dim,
                       /*pos_offset=*/0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> gpu_out(q.size(), 0.0f);
  d_out.copy_to_host(gpu_out.data(), d_out.nbytes());
  expect_parity(gpu_out, cpu_out);

  // Decode step (q_len=1, kv_len=13, pos_offset=12) must match last token of prefill
  const std::size_t single_tok_elems = static_cast<std::size_t>(n_heads * head_dim);
  DeviceBuffer d_dec_out(single_tok_elems * sizeof(float));
  causal_gqa_attention(d_q.as<float>() + (seq_len - 1) * single_tok_elems,
                       d_k.as<float>(),
                       d_v.as<float>(),
                       d_dec_out.as<float>(),
                       d_scores.as<float>(),
                       /*q_len=*/1,
                       /*kv_len=*/seq_len,
                       /*max_kv_stride=*/seq_len,
                       n_heads,
                       n_kv_heads,
                       head_dim,
                       /*pos_offset=*/seq_len - 1);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> gpu_dec(single_tok_elems, 0.0f);
  d_dec_out.copy_to_host(gpu_dec.data(), d_dec_out.nbytes());
  std::vector<float> cpu_last(cpu_out.end() - static_cast<std::ptrdiff_t>(single_tok_elems),
                              cpu_out.end());
  expect_parity(gpu_dec, cpu_last);
}

TEST(CudaOpsTest, SwiGLUMatchesCpuAndSupportsInPlace) {
  const std::size_t n = 5633;
  const auto gate = make_random_vec(n, 61);
  const auto up = make_random_vec(n, 62);
  std::vector<float> cpu_out(n, 0.0f);
  cpu::swiglu(gate.data(), up.data(), cpu_out.data(), n);

  DeviceBuffer d_gate(n * sizeof(float));
  DeviceBuffer d_up(n * sizeof(float));
  d_gate.copy_from_host(gate.data(), d_gate.nbytes());
  d_up.copy_from_host(up.data(), d_up.nbytes());

  // In-place aliasing d_gate -> d_gate
  swiglu(d_gate.as<float>(), d_up.as<float>(), d_gate.as<float>(), n);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> gpu_out(n, 0.0f);
  d_gate.copy_to_host(gpu_out.data(), d_gate.nbytes());
  expect_parity(gpu_out, cpu_out);
}

TEST(CudaOpsTest, ResidualAddMatchesCpuAndSupportsInPlace) {
  const std::size_t n = 2051;
  const auto x = make_random_vec(n, 71);
  const auto y = make_random_vec(n, 72);
  std::vector<float> cpu_out(n, 0.0f);
  cpu::residual_add(x.data(), y.data(), cpu_out.data(), n);

  DeviceBuffer d_x(n * sizeof(float));
  DeviceBuffer d_y(n * sizeof(float));
  d_x.copy_from_host(x.data(), d_x.nbytes());
  d_y.copy_from_host(y.data(), d_y.nbytes());

  residual_add(d_x.as<float>(), d_y.as<float>(), d_x.as<float>(), n);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> gpu_out(n, 0.0f);
  d_x.copy_to_host(gpu_out.data(), d_x.nbytes());
  expect_parity(gpu_out, cpu_out, 0.0f);
}

}  // namespace
}  // namespace llm::ops::cuda
