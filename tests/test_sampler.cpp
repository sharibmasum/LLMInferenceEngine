#include <gtest/gtest.h>

#include "model/sampler.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>
#include <vector>

namespace llm {
namespace {

TEST(SamplerTest, GreedyArgmaxAndTieBreaking) {
  Sampler sampler(5, SamplerConfig{/*temperature=*/0.0f});
  const std::vector<float> logits = {1.0f, 3.5f, 3.5f, -2.0f, 0.5f};
  // Exact tie between index 1 and 2 resolves deterministically to smallest ID (1).
  EXPECT_EQ(sampler.sample(logits.data()), 1);

  // Top-k = 1 also behaves greedily regardless of temperature.
  Sampler topk1(5, SamplerConfig{/*temperature=*/1.5f, /*top_k=*/1, /*top_p=*/1.0f, 7});
  EXPECT_EQ(topk1.sample(logits.data()), 1);
}

TEST(SamplerTest, TopKRestrictsCandidateSupport) {
  // Indices 3 and 4 have highest logits; top_k=2 must never select 0, 1, or 2.
  const std::vector<float> logits = {0.1f, 0.2f, 0.3f, 2.0f, 2.1f};
  Sampler sampler(5, SamplerConfig{/*temperature=*/1.0f, /*top_k=*/2, /*top_p=*/1.0f, 123});
  std::set<std::int32_t> seen;
  for (int i = 0; i < 200; ++i) {
    const std::int32_t id = sampler.sample(logits.data());
    EXPECT_TRUE(id == 3 || id == 4) << "Unexpected token outside top-2: " << id;
    seen.insert(id);
  }
  EXPECT_EQ(seen.size(), 2u);
}

TEST(SamplerTest, TopPNucleusCutoffExcludesTail) {
  // With temperature=1.0:
  //   logit 10.0 vs 9.0 vs 0.0 -> probs ~ [0.731, 0.269, 3.3e-5]
  // With top_p=0.5, only index 0 (prob 0.731 >= 0.5) should ever be drawn.
  const std::vector<float> logits = {10.0f, 9.0f, 0.0f, -5.0f};
  Sampler s_tight(4, SamplerConfig{/*temperature=*/1.0f, /*top_k=*/0, /*top_p=*/0.5f, 99});
  for (int i = 0; i < 100; ++i) {
    EXPECT_EQ(s_tight.sample(logits.data()), 0);
  }

  // With top_p=0.95, indices 0 and 1 cover ~0.99996 >= 0.95, excluding 2 and 3.
  Sampler s_med(4, SamplerConfig{/*temperature=*/1.0f, /*top_k=*/0, /*top_p=*/0.95f, 99});
  std::set<std::int32_t> seen;
  for (int i = 0; i < 200; ++i) {
    const std::int32_t id = s_med.sample(logits.data());
    EXPECT_TRUE(id == 0 || id == 1) << "Unexpected tail token: " << id;
    seen.insert(id);
  }
  EXPECT_EQ(seen.size(), 2u);
}

TEST(SamplerTest, ExtremeLogitsAndNaNSafety) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float ninf = -std::numeric_limits<float>::infinity();

  // Huge logits (+1e30) must not overflow exp().
  const std::vector<float> huge = {1e30f - 10.0f, 1e30f, ninf, nan};
  Sampler s_temp(4, SamplerConfig{/*temperature=*/0.8f, /*top_k=*/0, /*top_p=*/0.9f, 7});
  for (int i = 0; i < 50; ++i) {
    const std::int32_t id = s_temp.sample(huge.data());
    EXPECT_TRUE(id == 0 || id == 1);
  }

  // Greedy skips NaNs and picks finite max.
  Sampler s_greedy(4, SamplerConfig{/*temperature=*/0.0f});
  const std::vector<float> with_nan = {nan, -5.0f, -2.0f, nan};
  EXPECT_EQ(s_greedy.sample(with_nan.data()), 2);

  // All-NaN fallback returns 0 without crashing.
  const std::vector<float> all_nan = {nan, nan, nan, nan};
  EXPECT_EQ(s_temp.sample(all_nan.data()), 0);
  EXPECT_EQ(s_greedy.sample(all_nan.data()), 0);
}

TEST(SamplerTest, SeededSamplingIsDeterministicAcrossRuns) {
  const std::vector<float> logits = {1.2f, 1.5f, 0.9f, 1.4f, 0.3f, 1.1f};
  const SamplerConfig cfg{/*temperature=*/0.9f, /*top_k=*/4, /*top_p=*/0.9f, /*seed=*/2026};

  Sampler s1(6, cfg);
  Sampler s2(6, cfg);
  std::vector<std::int32_t> seq1;
  std::vector<std::int32_t> seq2;
  for (int i = 0; i < 64; ++i) {
    seq1.push_back(s1.sample(logits.data()));
    seq2.push_back(s2.sample(logits.data()));
  }
  EXPECT_EQ(seq1, seq2);

  // Reseeding reproduces the exact same sequence.
  s1.reseed(2026);
  std::vector<std::int32_t> seq3;
  for (int i = 0; i < 64; ++i) {
    seq3.push_back(s1.sample(logits.data()));
  }
  EXPECT_EQ(seq1, seq3);
}

TEST(SamplerTest, RejectsInvalidConfig) {
  EXPECT_THROW(Sampler(0, SamplerConfig{}), std::invalid_argument);
  EXPECT_THROW(Sampler(4, SamplerConfig{-0.1f, 0, 1.0f, 1}), std::invalid_argument);
  EXPECT_THROW(Sampler(4, SamplerConfig{1.0f, -1, 1.0f, 1}), std::invalid_argument);
  EXPECT_THROW(Sampler(4, SamplerConfig{1.0f, 0, 0.0f, 1}), std::invalid_argument);
  EXPECT_THROW(Sampler(4, SamplerConfig{1.0f, 0, 1.1f, 1}), std::invalid_argument);
}

}  // namespace
}  // namespace llm
