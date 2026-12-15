#include "model/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace llm {

void SamplerConfig::validate() const {
  if (!std::isfinite(temperature) || temperature < 0.0f) {
    throw std::invalid_argument("SamplerConfig: temperature must be finite and >= 0");
  }
  if (top_k < 0) {
    throw std::invalid_argument("SamplerConfig: top_k must be >= 0");
  }
  if (!std::isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f) {
    throw std::invalid_argument("SamplerConfig: top_p must be in (0, 1]");
  }
}

Sampler::Sampler(int vocab_size, SamplerConfig cfg)
    : vocab_size_(vocab_size), cfg_(cfg), rng_(cfg.seed) {
  if (vocab_size_ <= 0) {
    throw std::invalid_argument("Sampler: vocab_size must be positive");
  }
  cfg_.validate();
  candidates_.reserve(static_cast<std::size_t>(vocab_size_));
}

void Sampler::reseed(std::uint64_t seed) {
  cfg_.seed = seed;
  rng_.seed(seed);
}

std::int32_t Sampler::sample_greedy(const float* logits) const {
  std::int32_t best_id = 0;
  float best_val = -std::numeric_limits<float>::infinity();
  bool found = false;
  for (int i = 0; i < vocab_size_; ++i) {
    const float v = logits[i];
    if (std::isnan(v)) {
      continue;
    }
    if (!found || v > best_val) {
      best_val = v;
      best_id = i;
      found = true;
    }
  }
  return best_id;
}

std::int32_t Sampler::sample(const float* logits) {
  if (logits == nullptr) {
    throw std::invalid_argument("Sampler::sample: logits must not be null");
  }
  if (cfg_.temperature == 0.0f || cfg_.top_k == 1) {
    return sample_greedy(logits);
  }

  candidates_.clear();
  for (int i = 0; i < vocab_size_; ++i) {
    const float v = logits[i];
    if (!std::isnan(v) && v != -std::numeric_limits<float>::infinity()) {
      candidates_.push_back(Candidate{v, i});
    }
  }
  if (candidates_.empty()) {
    return 0;
  }

  auto desc_cmp = [](const Candidate& a, const Candidate& b) {
    if (a.prob_or_logit != b.prob_or_logit) {
      return a.prob_or_logit > b.prob_or_logit;
    }
    return a.id < b.id;
  };

  // Apply top-k filtering before softmax if enabled.
  std::size_t active = candidates_.size();
  const bool need_sort = (cfg_.top_p < 1.0f);
  if (cfg_.top_k > 0 && static_cast<std::size_t>(cfg_.top_k) < active) {
    active = static_cast<std::size_t>(cfg_.top_k);
    std::partial_sort(candidates_.begin(),
                      candidates_.begin() + static_cast<std::ptrdiff_t>(active),
                      candidates_.end(),
                      desc_cmp);
    candidates_.resize(active);
  } else if (need_sort) {
    std::sort(candidates_.begin(), candidates_.end(), desc_cmp);
  }

  // Numerically stable temperature-scaled softmax in double precision.
  float max_logit = candidates_[0].prob_or_logit;
  if (!need_sort && !(cfg_.top_k > 0 && active < static_cast<std::size_t>(vocab_size_))) {
    for (std::size_t i = 1; i < active; ++i) {
      if (candidates_[i].prob_or_logit > max_logit) {
        max_logit = candidates_[i].prob_or_logit;
      }
    }
  }

  const double inv_temp = 1.0 / static_cast<double>(cfg_.temperature);
  double sum_exp = 0.0;
  for (std::size_t i = 0; i < active; ++i) {
    const double scaled =
        (static_cast<double>(candidates_[i].prob_or_logit) -
         static_cast<double>(max_logit)) *
        inv_temp;
    const double p = std::exp(scaled);
    candidates_[i].prob_or_logit = static_cast<float>(p);
    sum_exp += p;
  }
  if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) {
    return sample_greedy(logits);
  }

  const double inv_sum = 1.0 / sum_exp;
  for (std::size_t i = 0; i < active; ++i) {
    candidates_[i].prob_or_logit =
        static_cast<float>(static_cast<double>(candidates_[i].prob_or_logit) * inv_sum);
  }

  // Apply top-p (nucleus) cutoff on descending-sorted probabilities.
  if (cfg_.top_p < 1.0f) {
    double cum = 0.0;
    std::size_t cutoff = 0;
    for (std::size_t i = 0; i < active; ++i) {
      cum += static_cast<double>(candidates_[i].prob_or_logit);
      cutoff = i + 1;
      if (cum >= static_cast<double>(cfg_.top_p)) {
        break;
      }
    }
    active = cutoff;
    sum_exp = cum;
  } else {
    sum_exp = 1.0;
  }

  // Deterministic draw using seeded Mersenne Twister.
  std::uniform_real_distribution<double> dist(0.0, 1.0);
  const double target = dist(rng_) * sum_exp;
  double acc = 0.0;
  for (std::size_t i = 0; i < active; ++i) {
    acc += static_cast<double>(candidates_[i].prob_or_logit);
    if (acc >= target) {
      return candidates_[i].id;
    }
  }
  return candidates_[active - 1].id;
}

}  // namespace llm
