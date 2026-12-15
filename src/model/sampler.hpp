#pragma once

#include <cstdint>
#include <random>
#include <vector>

namespace llm {

struct SamplerConfig {
  float temperature = 0.0f;  // 0.0f => deterministic greedy argmax
  int top_k = 0;             // 0 => disabled (consider full vocab)
  float top_p = 1.0f;        // 1.0f => disabled; (0, 1] nucleus cutoff
  std::uint64_t seed = 42;

  void validate() const;
};

// Token sampling stage supporting greedy, temperature, top-k, and top-p
// (nucleus) sampling with deterministic seeded RNG and zero hot-loop allocations.
class Sampler {
 public:
  explicit Sampler(int vocab_size, SamplerConfig cfg = {});

  std::int32_t sample(const float* logits);
  void reseed(std::uint64_t seed);

  int vocab_size() const { return vocab_size_; }
  const SamplerConfig& config() const { return cfg_; }

 private:
  struct Candidate {
    float prob_or_logit;
    std::int32_t id;
  };

  std::int32_t sample_greedy(const float* logits) const;

  int vocab_size_ = 0;
  SamplerConfig cfg_;
  std::mt19937_64 rng_;
  std::vector<Candidate> candidates_;
};

}  // namespace llm
