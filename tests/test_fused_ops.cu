#include <gtest/gtest.h>

#include "core/safetensors.hpp"
#include "model/llama.hpp"
#include "ops/cuda/attention_decode.cuh"
#include "ops/cuda/cuda_utils.cuh"
#include "ops/cuda/fused_ops.cuh"
#include "ops/cuda/kv_cache.cuh"
#include "ops/cuda/ops.cuh"
#include "ops/cuda/ops_fp16.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace llm {
namespace {

std::vector<std::uint16_t> to_f16(const std::vector<float>& src) {
  std::vector<std::uint16_t> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) {
    out[i] = f32_to_f16(src[i]);
  }
  return out;
}

std::vector<float> from_f16(const std::vector<std::uint16_t>& src) {
  std::vector<float> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) {
    out[i] = f16_to_f32(src[i]);
  }
  return out;
}

std::int32_t argmax(const float* logits, int V) {
  std::int32_t best_id = 0;
  float best_val = logits[0];
  for (int i = 1; i < V; ++i) {
    if (logits[i] > best_val) {
      best_val = logits[i];
      best_id = i;
    }
  }
  return best_id;
}

TEST(FusedOpsCudaTest, FusedResidualRmsNormMatchesUnfusedFp32AndFp16) {
  const int T = 5;
  const int H = 2048;
  const float eps = 1e-5f;

  std::vector<float> h_x(static_cast<std::size_t>(T * H));
  std::vector<float> h_r(static_cast<std::size_t>(T * H));
  std::vector<float> h_w(static_cast<std::size_t>(H));
  for (std::size_t i = 0; i < h_x.size(); ++i) {
    h_x[i] = std::sin(static_cast<float>(i) * 0.03f) * 0.7f;
    h_r[i] = std::cos(static_cast<float>(i) * 0.05f) * 0.3f;
  }
  for (int i = 0; i < H; ++i) {
    h_w[static_cast<std::size_t>(i)] = 0.75f + 0.5f * std::sin(static_cast<float>(i));
  }

  // FP32
  ops::cuda::DeviceBuffer d_x_ref(h_x.size() * sizeof(float));
  ops::cuda::DeviceBuffer d_x_fused(h_x.size() * sizeof(float));
  ops::cuda::DeviceBuffer d_r(h_r.size() * sizeof(float));
  ops::cuda::DeviceBuffer d_w(h_w.size() * sizeof(float));
  ops::cuda::DeviceBuffer d_out_ref(h_x.size() * sizeof(float));
  ops::cuda::DeviceBuffer d_out_fused(h_x.size() * sizeof(float));
  d_x_ref.copy_from_host(h_x.data(), d_x_ref.nbytes());
  d_x_fused.copy_from_host(h_x.data(), d_x_fused.nbytes());
  d_r.copy_from_host(h_r.data(), d_r.nbytes());
  d_w.copy_from_host(h_w.data(), d_w.nbytes());

  ops::cuda::residual_add(
      d_x_ref.as<float>(), d_r.as<float>(), d_x_ref.as<float>(), h_x.size());
  ops::cuda::rmsnorm(
      d_x_ref.as<float>(), d_w.as<float>(), d_out_ref.as<float>(), T, H, eps);
  ops::cuda::fused_residual_rmsnorm_f32(d_x_fused.as<float>(),
                                        d_r.as<float>(),
                                        d_w.as<float>(),
                                        d_out_fused.as<float>(),
                                        T,
                                        H,
                                        eps);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> x_ref(h_x.size()), x_fused(h_x.size());
  std::vector<float> out_ref(h_x.size()), out_fused(h_x.size());
  d_x_ref.copy_to_host(x_ref.data(), d_x_ref.nbytes());
  d_x_fused.copy_to_host(x_fused.data(), d_x_fused.nbytes());
  d_out_ref.copy_to_host(out_ref.data(), d_out_ref.nbytes());
  d_out_fused.copy_to_host(out_fused.data(), d_out_fused.nbytes());

  for (std::size_t i = 0; i < h_x.size(); ++i) {
    EXPECT_NEAR(x_fused[i], x_ref[i], 1e-6f);
    EXPECT_NEAR(out_fused[i], out_ref[i], 1e-5f);
  }

  // FP16
  const auto h_x16 = to_f16(h_x);
  const auto h_r16 = to_f16(h_r);
  const auto h_w16 = to_f16(h_w);
  ops::cuda::DeviceBuffer d_x16_ref(h_x16.size() * sizeof(std::uint16_t));
  ops::cuda::DeviceBuffer d_x16_fused(h_x16.size() * sizeof(std::uint16_t));
  ops::cuda::DeviceBuffer d_r16(h_r16.size() * sizeof(std::uint16_t));
  ops::cuda::DeviceBuffer d_w16(h_w16.size() * sizeof(std::uint16_t));
  ops::cuda::DeviceBuffer d_o16_ref(h_x16.size() * sizeof(std::uint16_t));
  ops::cuda::DeviceBuffer d_o16_fused(h_x16.size() * sizeof(std::uint16_t));
  d_x16_ref.copy_from_host(h_x16.data(), d_x16_ref.nbytes());
  d_x16_fused.copy_from_host(h_x16.data(), d_x16_fused.nbytes());
  d_r16.copy_from_host(h_r16.data(), d_r16.nbytes());
  d_w16.copy_from_host(h_w16.data(), d_w16.nbytes());

  ops::cuda::residual_add_f16(d_x16_ref.as<std::uint16_t>(),
                              d_r16.as<std::uint16_t>(),
                              d_x16_ref.as<std::uint16_t>(),
                              h_x16.size());
  ops::cuda::rmsnorm_f16(d_x16_ref.as<std::uint16_t>(),
                         d_w16.as<std::uint16_t>(),
                         d_o16_ref.as<std::uint16_t>(),
                         T,
                         H,
                         eps);
  ops::cuda::fused_residual_rmsnorm_f16(d_x16_fused.as<std::uint16_t>(),
                                        d_r16.as<std::uint16_t>(),
                                        d_w16.as<std::uint16_t>(),
                                        d_o16_fused.as<std::uint16_t>(),
                                        T,
                                        H,
                                        eps);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<std::uint16_t> o16_ref(h_x16.size()), o16_fused(h_x16.size());
  d_o16_ref.copy_to_host(o16_ref.data(), d_o16_ref.nbytes());
  d_o16_fused.copy_to_host(o16_fused.data(), d_o16_fused.nbytes());
  for (std::size_t i = 0; i < o16_ref.size(); ++i) {
    EXPECT_NEAR(f16_to_f32(o16_fused[i]), f16_to_f32(o16_ref[i]), 1e-3f);
  }
}

TEST(FusedOpsCudaTest, FusedRopeKvAppendAndSwigluMatchUnfused) {
  const int T = 4;
  const int pos = 11;
  const int max_seq = 32;
  const int n_heads = 32;
  const int n_kv_heads = 4;
  const int head_dim = 64;
  const int kv_dim = n_kv_heads * head_dim;
  const float theta = 10000.0f;

  std::vector<float> h_q(static_cast<std::size_t>(T * n_heads * head_dim));
  std::vector<float> h_k(static_cast<std::size_t>(T * kv_dim));
  std::vector<float> h_v(static_cast<std::size_t>(T * kv_dim));
  for (std::size_t i = 0; i < h_q.size(); ++i) {
    h_q[i] = std::sin(static_cast<float>(i) * 0.07f);
  }
  for (std::size_t i = 0; i < h_k.size(); ++i) {
    h_k[i] = std::cos(static_cast<float>(i) * 0.09f);
    h_v[i] = std::sin(static_cast<float>(i) * 0.11f);
  }

  const std::size_t cache_elems = static_cast<std::size_t>(max_seq * kv_dim);
  ops::cuda::DeviceBuffer d_q_ref(h_q.size() * sizeof(float));
  ops::cuda::DeviceBuffer d_q_fused(h_q.size() * sizeof(float));
  ops::cuda::DeviceBuffer d_k_in(h_k.size() * sizeof(float));
  ops::cuda::DeviceBuffer d_k_ref(h_k.size() * sizeof(float));
  ops::cuda::DeviceBuffer d_v_in(h_v.size() * sizeof(float));
  ops::cuda::DeviceBuffer d_kc_ref(cache_elems * sizeof(float));
  ops::cuda::DeviceBuffer d_vc_ref(cache_elems * sizeof(float));
  ops::cuda::DeviceBuffer d_kc_fused(cache_elems * sizeof(float));
  ops::cuda::DeviceBuffer d_vc_fused(cache_elems * sizeof(float));

  d_q_ref.copy_from_host(h_q.data(), d_q_ref.nbytes());
  d_q_fused.copy_from_host(h_q.data(), d_q_fused.nbytes());
  d_k_in.copy_from_host(h_k.data(), d_k_in.nbytes());
  d_k_ref.copy_from_host(h_k.data(), d_k_ref.nbytes());
  d_v_in.copy_from_host(h_v.data(), d_v_in.nbytes());
  d_kc_ref.zero();
  d_vc_ref.zero();
  d_kc_fused.zero();
  d_vc_fused.zero();

  ops::cuda::rope(d_q_ref.as<float>(),
                  d_k_ref.as<float>(),
                  T,
                  n_heads,
                  n_kv_heads,
                  head_dim,
                  pos,
                  theta);
  ops::cuda::kv_cache_append(d_k_ref.as<float>(),
                             d_v_in.as<float>(),
                             d_kc_ref.as<float>(),
                             d_vc_ref.as<float>(),
                             pos,
                             T,
                             kv_dim);

  ops::cuda::fused_rope_kv_append_f32(d_q_fused.as<float>(),
                                      d_k_in.as<float>(),
                                      d_v_in.as<float>(),
                                      d_kc_fused.as<float>(),
                                      d_vc_fused.as<float>(),
                                      T,
                                      n_heads,
                                      n_kv_heads,
                                      head_dim,
                                      pos,
                                      theta);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> q_ref(h_q.size()), q_fused(h_q.size());
  std::vector<float> kc_ref(cache_elems), vc_ref(cache_elems);
  std::vector<float> kc_fused(cache_elems), vc_fused(cache_elems);
  d_q_ref.copy_to_host(q_ref.data(), d_q_ref.nbytes());
  d_q_fused.copy_to_host(q_fused.data(), d_q_fused.nbytes());
  d_kc_ref.copy_to_host(kc_ref.data(), d_kc_ref.nbytes());
  d_vc_ref.copy_to_host(vc_ref.data(), d_vc_ref.nbytes());
  d_kc_fused.copy_to_host(kc_fused.data(), d_kc_fused.nbytes());
  d_vc_fused.copy_to_host(vc_fused.data(), d_vc_fused.nbytes());

  for (std::size_t i = 0; i < q_ref.size(); ++i) {
    EXPECT_FLOAT_EQ(q_fused[i], q_ref[i]);
  }
  const std::size_t start = static_cast<std::size_t>(pos * kv_dim);
  const std::size_t count = static_cast<std::size_t>(T * kv_dim);
  for (std::size_t i = start; i < start + count; ++i) {
    EXPECT_FLOAT_EQ(kc_fused[i], kc_ref[i]);
    EXPECT_FLOAT_EQ(vc_fused[i], vc_ref[i]);
  }

  // Vectorized SwiGLU FP32 & FP16 (aligned multiple of 8 + odd tail)
  for (std::size_t n : {std::size_t{5632}, std::size_t{67}}) {
    std::vector<float> g(n), u(n);
    for (std::size_t i = 0; i < n; ++i) {
      g[i] = std::sin(static_cast<float>(i) * 0.13f) * 2.0f;
      u[i] = std::cos(static_cast<float>(i) * 0.17f);
    }
    ops::cuda::DeviceBuffer d_g(n * sizeof(float));
    ops::cuda::DeviceBuffer d_u(n * sizeof(float));
    ops::cuda::DeviceBuffer d_ref(n * sizeof(float));
    ops::cuda::DeviceBuffer d_act(n * sizeof(float));
    d_g.copy_from_host(g.data(), d_g.nbytes());
    d_u.copy_from_host(u.data(), d_u.nbytes());
    ops::cuda::swiglu(d_g.as<float>(), d_u.as<float>(), d_ref.as<float>(), n);
    ops::cuda::fused_swiglu_f32(d_g.as<float>(), d_u.as<float>(), d_act.as<float>(), n);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> ref(n), act(n);
    d_ref.copy_to_host(ref.data(), d_ref.nbytes());
    d_act.copy_to_host(act.data(), d_act.nbytes());
    for (std::size_t i = 0; i < n; ++i) {
      EXPECT_NEAR(act[i], ref[i], 1e-6f);
    }

    const auto g16 = to_f16(g);
    const auto u16 = to_f16(u);
    ops::cuda::DeviceBuffer d_g16(n * sizeof(std::uint16_t));
    ops::cuda::DeviceBuffer d_u16(n * sizeof(std::uint16_t));
    ops::cuda::DeviceBuffer d_ref16(n * sizeof(std::uint16_t));
    ops::cuda::DeviceBuffer d_act16(n * sizeof(std::uint16_t));
    d_g16.copy_from_host(g16.data(), d_g16.nbytes());
    d_u16.copy_from_host(u16.data(), d_u16.nbytes());
    ops::cuda::swiglu_f16(
        d_g16.as<std::uint16_t>(), d_u16.as<std::uint16_t>(), d_ref16.as<std::uint16_t>(), n);
    ops::cuda::fused_swiglu_f16(
        d_g16.as<std::uint16_t>(), d_u16.as<std::uint16_t>(), d_act16.as<std::uint16_t>(), n);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<std::uint16_t> ref16(n), act16(n);
    d_ref16.copy_to_host(ref16.data(), d_ref16.nbytes());
    d_act16.copy_to_host(act16.data(), d_act16.nbytes());
    for (std::size_t i = 0; i < n; ++i) {
      EXPECT_EQ(act16[i], ref16[i]);
    }
  }
}

TEST(FusedOpsCudaTest, WarpParallelDecodeGqaMatchesReferenceAcrossKvLengths) {
  const int n_heads = 32;
  const int n_kv_heads = 4;
  const int head_dim = 64;
  const int kv_dim = n_kv_heads * head_dim;

  for (int kv_len : {1, 3, 17, 128}) {
    std::vector<float> h_q(static_cast<std::size_t>(n_heads * head_dim));
    std::vector<float> h_k(static_cast<std::size_t>(kv_len * kv_dim));
    std::vector<float> h_v(static_cast<std::size_t>(kv_len * kv_dim));
    for (std::size_t i = 0; i < h_q.size(); ++i) {
      h_q[i] = std::sin(static_cast<float>(i) * 0.05f) * 0.5f;
    }
    for (std::size_t i = 0; i < h_k.size(); ++i) {
      h_k[i] = std::cos(static_cast<float>(i % 701u) * 0.04f) * 0.5f;
      h_v[i] = std::sin(static_cast<float>(i % 613u) * 0.06f) * 0.5f;
    }

    // FP32 decode attention vs causal_gqa_attention
    ops::cuda::DeviceBuffer d_q(h_q.size() * sizeof(float));
    ops::cuda::DeviceBuffer d_k(h_k.size() * sizeof(float));
    ops::cuda::DeviceBuffer d_v(h_v.size() * sizeof(float));
    ops::cuda::DeviceBuffer d_scores(static_cast<std::size_t>(n_heads * kv_len) *
                                     sizeof(float));
    ops::cuda::DeviceBuffer d_out_ref(h_q.size() * sizeof(float));
    ops::cuda::DeviceBuffer d_out_fast(h_q.size() * sizeof(float));
    d_q.copy_from_host(h_q.data(), d_q.nbytes());
    d_k.copy_from_host(h_k.data(), d_k.nbytes());
    d_v.copy_from_host(h_v.data(), d_v.nbytes());

    ops::cuda::causal_gqa_attention(d_q.as<float>(),
                                    d_k.as<float>(),
                                    d_v.as<float>(),
                                    d_out_ref.as<float>(),
                                    d_scores.as<float>(),
                                    /*q_len=*/1,
                                    kv_len,
                                    kv_len,
                                    n_heads,
                                    n_kv_heads,
                                    head_dim,
                                    /*pos_offset=*/kv_len - 1);
    ops::cuda::gqa_decode_attention_f32(d_q.as<float>(),
                                        d_k.as<float>(),
                                        d_v.as<float>(),
                                        d_out_fast.as<float>(),
                                        kv_len,
                                        n_heads,
                                        n_kv_heads,
                                        head_dim);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> ref(h_q.size()), fast(h_q.size());
    d_out_ref.copy_to_host(ref.data(), d_out_ref.nbytes());
    d_out_fast.copy_to_host(fast.data(), d_out_fast.nbytes());
    float max_err = 0.0f;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      max_err = std::max(max_err, std::fabs(fast[i] - ref[i]));
    }
    EXPECT_LE(max_err, 1e-5f) << "FP32 decode GQA kv_len=" << kv_len;

    // FP16 decode attention vs causal_gqa_attention_f16
    const auto h_q16 = to_f16(h_q);
    const auto h_k16 = to_f16(h_k);
    const auto h_v16 = to_f16(h_v);
    ops::cuda::DeviceBuffer d_q16(h_q16.size() * sizeof(std::uint16_t));
    ops::cuda::DeviceBuffer d_k16(h_k16.size() * sizeof(std::uint16_t));
    ops::cuda::DeviceBuffer d_v16(h_v16.size() * sizeof(std::uint16_t));
    ops::cuda::DeviceBuffer d_o16_ref(h_q16.size() * sizeof(std::uint16_t));
    ops::cuda::DeviceBuffer d_o16_fast(h_q16.size() * sizeof(std::uint16_t));
    d_q16.copy_from_host(h_q16.data(), d_q16.nbytes());
    d_k16.copy_from_host(h_k16.data(), d_k16.nbytes());
    d_v16.copy_from_host(h_v16.data(), d_v16.nbytes());

    ops::cuda::causal_gqa_attention_f16(d_q16.as<std::uint16_t>(),
                                        d_k16.as<std::uint16_t>(),
                                        d_v16.as<std::uint16_t>(),
                                        d_o16_ref.as<std::uint16_t>(),
                                        d_scores.as<float>(),
                                        /*q_len=*/1,
                                        kv_len,
                                        kv_len,
                                        n_heads,
                                        n_kv_heads,
                                        head_dim,
                                        /*pos_offset=*/kv_len - 1);
    ops::cuda::gqa_decode_attention_f16(d_q16.as<std::uint16_t>(),
                                        d_k16.as<std::uint16_t>(),
                                        d_v16.as<std::uint16_t>(),
                                        d_o16_fast.as<std::uint16_t>(),
                                        kv_len,
                                        n_heads,
                                        n_kv_heads,
                                        head_dim);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<std::uint16_t> o16_ref(h_q16.size()), o16_fast(h_q16.size());
    d_o16_ref.copy_to_host(o16_ref.data(), d_o16_ref.nbytes());
    d_o16_fast.copy_to_host(o16_fast.data(), d_o16_fast.nbytes());
    const auto r16 = from_f16(o16_ref);
    const auto f16 = from_f16(o16_fast);
    float max_err16 = 0.0f;
    for (std::size_t i = 0; i < r16.size(); ++i) {
      max_err16 = std::max(max_err16, std::fabs(f16[i] - r16[i]));
    }
    EXPECT_LE(max_err16, 1e-3f) << "FP16 decode GQA kv_len=" << kv_len;
  }
}

TEST(FusedOpsCudaTest, EndToEndFusedDecodeMatchesUnfusedTokenForToken) {
  const std::string model_dir =
      std::string(LLM_SOURCE_DIR) + "/tests/fixtures/tiny_llama";
  const std::vector<std::int32_t> prompt = {1, 42, 17, 103, 8, 255, 19, 64};

  for (Precision prec : {Precision::FP32, Precision::FP16}) {
    LlamaModel model = LlamaModel::load(model_dir, /*max_seq_len=*/64, Backend::CUDA, prec);
    const int V = model.config().vocab_size;
    const int steps = 48;

    model.set_use_fusion(false);
    std::vector<std::int32_t> unfused_ids;
    std::int32_t tok = argmax(model.prefill(prompt), V);
    unfused_ids.push_back(tok);
    for (int s = 1; s < steps; ++s) {
      tok = argmax(model.decode_step(tok), V);
      unfused_ids.push_back(tok);
    }

    model.set_use_fusion(true);
    std::vector<std::int32_t> fused_ids;
    tok = argmax(model.prefill(prompt), V);
    fused_ids.push_back(tok);
    for (int s = 1; s < steps; ++s) {
      tok = argmax(model.decode_step(tok), V);
      fused_ids.push_back(tok);
    }

    EXPECT_EQ(fused_ids, unfused_ids)
        << "Precision=" << (prec == Precision::FP16 ? "FP16" : "FP32");
  }
}

}  // namespace
}  // namespace llm
