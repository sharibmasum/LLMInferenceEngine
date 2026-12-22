#include "ops/cuda/cuda_utils.cuh"
#include "ops/cuda/gemv.cuh"
#include "ops/cuda/ops_fp16.cuh"

#include <cuda_fp16.h>
#include <math_constants.h>

#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace llm::ops::cuda {

namespace {

static_assert(sizeof(__half) == sizeof(std::uint16_t) &&
                  alignof(__half) == alignof(std::uint16_t),
              "__half ABI must match uint16_t");

constexpr int kRmsNormThreads = 256;
constexpr int kAttnThreads = 128;

__global__ void embedding_lookup_f16_kernel(const std::int32_t* __restrict__ token_ids,
                                            const __half* __restrict__ embed_table,
                                            __half* __restrict__ out,
                                            int seq_len,
                                            int hidden_size) {
  const std::size_t total =
      static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(hidden_size);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const std::size_t t = idx / static_cast<std::size_t>(hidden_size);
  const std::size_t d = idx % static_cast<std::size_t>(hidden_size);
  const std::int32_t tok = token_ids[t];
  out[idx] = embed_table[static_cast<std::size_t>(tok) *
                             static_cast<std::size_t>(hidden_size) +
                         d];
}

__global__ void rmsnorm_f16_kernel(const __half* __restrict__ x,
                                   const __half* __restrict__ weight,
                                   __half* __restrict__ out,
                                   int hidden_size,
                                   float eps) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);

  const __half* x_row =
      x + static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden_size);
  __half* out_row =
      out + static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden_size);

  double local_sum = 0.0;
  for (int i = tid; i < hidden_size; i += kRmsNormThreads) {
    const double v = static_cast<double>(__half2float(x_row[i]));
    local_sum += v * v;
  }

  __shared__ double sdata[kRmsNormThreads];
  sdata[tid] = local_sum;
  __syncthreads();

  for (int stride = kRmsNormThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      sdata[tid] += sdata[tid + stride];
    }
    __syncthreads();
  }

  const float inv_rms = static_cast<float>(
      1.0 / sqrt(sdata[0] / static_cast<double>(hidden_size) + static_cast<double>(eps)));

  for (int i = tid; i < hidden_size; i += kRmsNormThreads) {
    const float val = __half2float(x_row[i]) * inv_rms * __half2float(weight[i]);
    out_row[i] = __float2half_rn(val);
  }
}

template <typename OutT>
__global__ void matmul_f16_kernel(const __half* __restrict__ x,
                                  const __half* __restrict__ w,
                                  OutT* __restrict__ y,
                                  int M,
                                  int N,
                                  int K) {
  const int n = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int m = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (m >= M || n >= N) {
    return;
  }

  const __half* x_row = x + static_cast<std::size_t>(m) * static_cast<std::size_t>(K);
  const __half* w_row = w + static_cast<std::size_t>(n) * static_cast<std::size_t>(K);

  float acc = 0.0f;
  for (int k = 0; k < K; ++k) {
    acc += __half2float(x_row[k]) * __half2float(w_row[k]);
  }
  const std::size_t out_idx =
      static_cast<std::size_t>(m) * static_cast<std::size_t>(N) +
      static_cast<std::size_t>(n);
  if constexpr (std::is_same_v<OutT, __half>) {
    y[out_idx] = __float2half_rn(acc);
  } else {
    y[out_idx] = acc;
  }
}

__global__ void rope_f16_kernel(__half* __restrict__ tensor,
                                int seq_len,
                                int n_heads,
                                int head_dim,
                                int pos_offset,
                                float rope_theta) {
  const int half_dim = head_dim / 2;
  const std::size_t total = static_cast<std::size_t>(seq_len) *
                            static_cast<std::size_t>(n_heads) *
                            static_cast<std::size_t>(half_dim);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  const int i = static_cast<int>(idx % static_cast<std::size_t>(half_dim));
  const std::size_t rem = idx / static_cast<std::size_t>(half_dim);
  const int h = static_cast<int>(rem % static_cast<std::size_t>(n_heads));
  const int t = static_cast<int>(rem / static_cast<std::size_t>(n_heads));

  const double pos = static_cast<double>(pos_offset + t);
  const double exponent = static_cast<double>(2 * i) / static_cast<double>(head_dim);
  const double inv_freq = 1.0 / pow(static_cast<double>(rope_theta), exponent);
  const double angle = pos * inv_freq;
  const float c = static_cast<float>(cos(angle));
  const float s = static_cast<float>(sin(angle));

  __half* vec = tensor + (static_cast<std::size_t>(t) * static_cast<std::size_t>(n_heads) +
                          static_cast<std::size_t>(h)) *
                             static_cast<std::size_t>(head_dim);
  const float x0 = __half2float(vec[i]);
  const float x1 = __half2float(vec[i + half_dim]);
  vec[i] = __float2half_rn(x0 * c - x1 * s);
  vec[i + half_dim] = __float2half_rn(x1 * c + x0 * s);
}

__global__ void causal_gqa_attention_f16_kernel(const __half* __restrict__ q,
                                                const __half* __restrict__ k,
                                                const __half* __restrict__ v,
                                                __half* __restrict__ out,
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

  const __half* q_vec =
      q + static_cast<std::size_t>(qt) * q_tok_stride +
      static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
  __half* out_vec =
      out + static_cast<std::size_t>(qt) * q_tok_stride +
      static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
  float* scores_row =
      scores +
      (static_cast<std::size_t>(qt) * static_cast<std::size_t>(n_heads) +
       static_cast<std::size_t>(h)) *
          static_cast<std::size_t>(max_kv_stride);

  float local_max = -CUDART_INF_F;
  for (int kt = tid; kt < valid_kv; kt += kAttnThreads) {
    const __half* k_vec =
        k + static_cast<std::size_t>(kt) * kv_tok_stride +
        static_cast<std::size_t>(kv_h) * static_cast<std::size_t>(head_dim);
    float dot = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
      dot += __half2float(q_vec[d]) * __half2float(k_vec[d]);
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

  for (int d = tid; d < head_dim; d += kAttnThreads) {
    float acc = 0.0f;
    for (int kt = 0; kt < valid_kv; ++kt) {
      const float prob = scores_row[kt] * inv_sum;
      const __half* v_vec =
          v + static_cast<std::size_t>(kt) * kv_tok_stride +
          static_cast<std::size_t>(kv_h) * static_cast<std::size_t>(head_dim);
      acc += prob * __half2float(v_vec[d]);
    }
    out_vec[d] = __float2half_rn(acc);
  }
}

__global__ void swiglu_f16_kernel(const __half* __restrict__ gate,
                                  const __half* __restrict__ up,
                                  __half* __restrict__ out,
                                  std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) {
    return;
  }
  const float g = __half2float(gate[idx]);
  const float u = __half2float(up[idx]);
  const float silu = g / (1.0f + expf(-g));
  out[idx] = __float2half_rn(silu * u);
}

__global__ void residual_add_f16_kernel(const __half* __restrict__ x,
                                        const __half* __restrict__ y,
                                        __half* __restrict__ out,
                                        std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) {
    return;
  }
  out[idx] = __float2half_rn(__half2float(x[idx]) + __half2float(y[idx]));
}

}  // namespace

void embedding_lookup_f16(const std::int32_t* d_token_ids,
                          const std::uint16_t* d_embed_table,
                          std::uint16_t* d_out,
                          int seq_len,
                          int vocab_size,
                          int hidden_size) {
  if (seq_len < 0 || vocab_size <= 0 || hidden_size <= 0) {
    throw std::invalid_argument("cuda::embedding_lookup_f16: invalid dimensions");
  }
  if (seq_len == 0) {
    return;
  }
  const std::size_t total =
      static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(hidden_size);
  constexpr std::size_t kThreads = 256;
  const unsigned int blocks =
      static_cast<unsigned int>(ceil_div_size(total, kThreads));
  embedding_lookup_f16_kernel<<<blocks, kThreads>>>(
      d_token_ids,
      reinterpret_cast<const __half*>(d_embed_table),
      reinterpret_cast<__half*>(d_out),
      seq_len,
      hidden_size);
  CUDA_CHECK_LAST();
}

void rmsnorm_f16(const std::uint16_t* d_x,
                 const std::uint16_t* d_weight,
                 std::uint16_t* d_out,
                 int seq_len,
                 int hidden_size,
                 float eps) {
  if (seq_len < 0 || hidden_size <= 0 || eps < 0.0f) {
    throw std::invalid_argument("cuda::rmsnorm_f16: invalid arguments");
  }
  if (seq_len == 0) {
    return;
  }
  rmsnorm_f16_kernel<<<static_cast<unsigned int>(seq_len), kRmsNormThreads>>>(
      reinterpret_cast<const __half*>(d_x),
      reinterpret_cast<const __half*>(d_weight),
      reinterpret_cast<__half*>(d_out),
      hidden_size,
      eps);
  CUDA_CHECK_LAST();
}

void matmul_f16(const std::uint16_t* d_x,
                const std::uint16_t* d_w,
                std::uint16_t* d_y,
                int M,
                int N,
                int K) {
  if (M < 0 || N < 0 || K < 0) {
    throw std::invalid_argument("cuda::matmul_f16: negative dimensions");
  }
  if (M == 0 || N == 0) {
    return;
  }
  if (M == 1) {
    gemv_f16(d_x, d_w, d_y, N, K);
    return;
  }
  const dim3 block(16, 16);
  const dim3 grid(static_cast<unsigned int>(ceil_div(N, 16)),
                  static_cast<unsigned int>(ceil_div(M, 16)));
  matmul_f16_kernel<__half><<<grid, block>>>(
      reinterpret_cast<const __half*>(d_x),
      reinterpret_cast<const __half*>(d_w),
      reinterpret_cast<__half*>(d_y),
      M,
      N,
      K);
  CUDA_CHECK_LAST();
}

void matmul_f16_to_f32(const std::uint16_t* d_x,
                       const std::uint16_t* d_w,
                       float* d_y,
                       int M,
                       int N,
                       int K) {
  if (M < 0 || N < 0 || K < 0) {
    throw std::invalid_argument("cuda::matmul_f16_to_f32: negative dimensions");
  }
  if (M == 0 || N == 0) {
    return;
  }
  if (M == 1) {
    gemv_f16_to_f32(d_x, d_w, d_y, N, K);
    return;
  }
  const dim3 block(16, 16);
  const dim3 grid(static_cast<unsigned int>(ceil_div(N, 16)),
                  static_cast<unsigned int>(ceil_div(M, 16)));
  matmul_f16_kernel<float><<<grid, block>>>(
      reinterpret_cast<const __half*>(d_x),
      reinterpret_cast<const __half*>(d_w),
      d_y,
      M,
      N,
      K);
  CUDA_CHECK_LAST();
}

void rope_f16(std::uint16_t* d_q,
              std::uint16_t* d_k,
              int seq_len,
              int n_heads,
              int n_kv_heads,
              int head_dim,
              int pos_offset,
              float rope_theta) {
  if (seq_len < 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
      (head_dim % 2) != 0 || pos_offset < 0 || rope_theta <= 0.0f) {
    throw std::invalid_argument("cuda::rope_f16: invalid arguments");
  }
  if (seq_len == 0) {
    return;
  }
  constexpr std::size_t kThreads = 256;
  const std::size_t half_dim = static_cast<std::size_t>(head_dim / 2);

  const std::size_t q_total =
      static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(n_heads) * half_dim;
  rope_f16_kernel<<<static_cast<unsigned int>(ceil_div_size(q_total, kThreads)),
                    kThreads>>>(
      reinterpret_cast<__half*>(d_q), seq_len, n_heads, head_dim, pos_offset, rope_theta);
  CUDA_CHECK_LAST();

  const std::size_t k_total =
      static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(n_kv_heads) * half_dim;
  rope_f16_kernel<<<static_cast<unsigned int>(ceil_div_size(k_total, kThreads)),
                    kThreads>>>(reinterpret_cast<__half*>(d_k),
                                seq_len,
                                n_kv_heads,
                                head_dim,
                                pos_offset,
                                rope_theta);
  CUDA_CHECK_LAST();
}

void causal_gqa_attention_f16(const std::uint16_t* d_q,
                              const std::uint16_t* d_k,
                              const std::uint16_t* d_v,
                              std::uint16_t* d_out,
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
    throw std::invalid_argument("cuda::causal_gqa_attention_f16: invalid dimensions");
  }
  if (d_scores == nullptr) {
    throw std::invalid_argument(
        "cuda::causal_gqa_attention_f16: d_scores must not be null");
  }
  if (q_len == 0) {
    return;
  }

  const dim3 grid(static_cast<unsigned int>(n_heads),
                  static_cast<unsigned int>(q_len));
  causal_gqa_attention_f16_kernel<<<grid, kAttnThreads>>>(
      reinterpret_cast<const __half*>(d_q),
      reinterpret_cast<const __half*>(d_k),
      reinterpret_cast<const __half*>(d_v),
      reinterpret_cast<__half*>(d_out),
      d_scores,
      kv_len,
      max_kv_stride,
      n_heads,
      n_kv_heads,
      head_dim,
      pos_offset);
  CUDA_CHECK_LAST();
}

void swiglu_f16(const std::uint16_t* d_gate,
                const std::uint16_t* d_up,
                std::uint16_t* d_out,
                std::size_t n) {
  if (n == 0) {
    return;
  }
  constexpr std::size_t kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>(ceil_div_size(n, kThreads));
  swiglu_f16_kernel<<<blocks, kThreads>>>(
      reinterpret_cast<const __half*>(d_gate),
      reinterpret_cast<const __half*>(d_up),
      reinterpret_cast<__half*>(d_out),
      n);
  CUDA_CHECK_LAST();
}

void residual_add_f16(const std::uint16_t* d_x,
                      const std::uint16_t* d_y,
                      std::uint16_t* d_out,
                      std::size_t n) {
  if (n == 0) {
    return;
  }
  constexpr std::size_t kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>(ceil_div_size(n, kThreads));
  residual_add_f16_kernel<<<blocks, kThreads>>>(
      reinterpret_cast<const __half*>(d_x),
      reinterpret_cast<const __half*>(d_y),
      reinterpret_cast<__half*>(d_out),
      n);
  CUDA_CHECK_LAST();
}

}  // namespace llm::ops::cuda
