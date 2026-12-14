#include "ops/cuda/cuda_utils.cuh"
#include "ops/cuda/ops.cuh"

#include <math_constants.h>

#include <cmath>
#include <stdexcept>

namespace llm::ops::cuda {

namespace {

constexpr int kAttnThreads = 128;

__global__ void causal_gqa_attention_kernel(const float* __restrict__ q,
                                            const float* __restrict__ k,
                                            const float* __restrict__ v,
                                            float* __restrict__ out,
                                            float* __restrict__ scores,
                                            int kv_len,
                                            int max_kv_stride,
                                            int n_heads,
                                            int n_kv_heads,
                                            int head_dim,
                                            int pos_offset) {
  const int h = static_cast<int>(blockIdx.x);
  const int qt = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);

  const int group_size = n_heads / n_kv_heads;
  const int kv_h = h / group_size;
  const int causal_limit = pos_offset + qt + 1;
  const int valid_kv = (causal_limit < kv_len) ? causal_limit : kv_len;
  const float scale = rsqrtf(static_cast<float>(head_dim));

  const std::size_t q_tok_stride =
      static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(head_dim);
  const std::size_t kv_tok_stride =
      static_cast<std::size_t>(n_kv_heads) * static_cast<std::size_t>(head_dim);

  const float* q_vec =
      q + static_cast<std::size_t>(qt) * q_tok_stride +
      static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
  float* out_vec =
      out + static_cast<std::size_t>(qt) * q_tok_stride +
      static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
  float* scores_row =
      scores +
      (static_cast<std::size_t>(qt) * static_cast<std::size_t>(n_heads) +
       static_cast<std::size_t>(h)) *
          static_cast<std::size_t>(max_kv_stride);

  // 1. Compute scaled Q·K^T scores and find block-wide maximum over [0, valid_kv)
  float local_max = -CUDART_INF_F;
  for (int kt = tid; kt < valid_kv; kt += kAttnThreads) {
    const float* k_vec =
        k + static_cast<std::size_t>(kt) * kv_tok_stride +
        static_cast<std::size_t>(kv_h) * static_cast<std::size_t>(head_dim);
    float dot = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
      dot += q_vec[d] * k_vec[d];
    }
    const float score = dot * scale;
    scores_row[kt] = score;
    local_max = fmaxf(local_max, score);
  }

  __shared__ float smax[kAttnThreads];
  smax[tid] = local_max;
  __syncthreads();

  for (int stride = kAttnThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      smax[tid] = fmaxf(smax[tid], smax[tid + stride]);
    }
    __syncthreads();
  }
  const float row_max = smax[0];
  __syncthreads();

  // 2. Numerically stable exp and FP64 sum reduction
  double local_sum = 0.0;
  for (int kt = tid; kt < valid_kv; kt += kAttnThreads) {
    const float e = expf(scores_row[kt] - row_max);
    scores_row[kt] = e;
    local_sum += static_cast<double>(e);
  }

  __shared__ double ssum[kAttnThreads];
  ssum[tid] = local_sum;
  __syncthreads();

  for (int stride = kAttnThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      ssum[tid] += ssum[tid + stride];
    }
    __syncthreads();
  }
  const float inv_sum = static_cast<float>(1.0 / ssum[0]);
  __syncthreads();

  // 3. Weighted sum of V vectors across head_dim
  for (int d = tid; d < head_dim; d += kAttnThreads) {
    float acc = 0.0f;
    for (int kt = 0; kt < valid_kv; ++kt) {
      const float prob = scores_row[kt] * inv_sum;
      const float* v_vec =
          v + static_cast<std::size_t>(kt) * kv_tok_stride +
          static_cast<std::size_t>(kv_h) * static_cast<std::size_t>(head_dim);
      acc += prob * v_vec[d];
    }
    out_vec[d] = acc;
  }
}

}  // namespace

void causal_gqa_attention(const float* d_q,
                          const float* d_k,
                          const float* d_v,
                          float* d_out,
                          float* d_scores,
                          int q_len,
                          int kv_len,
                          int max_kv_stride,
                          int n_heads,
                          int n_kv_heads,
                          int head_dim,
                          int pos_offset) {
  if (q_len < 0 || kv_len <= 0 || max_kv_stride < kv_len || n_heads <= 0 ||
      n_kv_heads <= 0 || head_dim <= 0 || pos_offset < 0 ||
      (n_heads % n_kv_heads) != 0) {
    throw std::invalid_argument("cuda::causal_gqa_attention: invalid dimensions");
  }
  if (d_scores == nullptr) {
    throw std::invalid_argument("cuda::causal_gqa_attention: d_scores must not be null");
  }
  if (q_len == 0) {
    return;
  }

  const dim3 grid(static_cast<unsigned int>(n_heads),
                  static_cast<unsigned int>(q_len));
  causal_gqa_attention_kernel<<<grid, kAttnThreads>>>(d_q,
                                                      d_k,
                                                      d_v,
                                                      d_out,
                                                      d_scores,
                                                      kv_len,
                                                      max_kv_stride,
                                                      n_heads,
                                                      n_kv_heads,
                                                      head_dim,
                                                      pos_offset);
  CUDA_CHECK_LAST();
}

}  // namespace llm::ops::cuda
