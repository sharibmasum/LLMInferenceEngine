#include "ops/cuda/attention_decode.cuh"
#include "ops/cuda/cuda_utils.cuh"

#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace llm::ops::cuda {

namespace {

constexpr int kWarpSize = 32;
constexpr int kNumWarps = 4;
constexpr int kBlockThreads = kWarpSize * kNumWarps;  // 128 threads/block
constexpr int kMaxDimsPerLane = 8;
constexpr int kMaxHeadDim = kWarpSize * kMaxDimsPerLane;  // 256

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
  }
  return val;
}

template <typename T>
__device__ __forceinline__ float load_f32(const T* ptr) {
  if constexpr (std::is_same_v<T, __half>) {
    return __half2float(__ldg(ptr));
  } else {
    return __ldg(ptr);
  }
}

template <typename T>
__device__ __forceinline__ void store_f32(T* ptr, float val) {
  if constexpr (std::is_same_v<T, __half>) {
    *ptr = __float2half_rn(val);
  } else {
    *ptr = val;
  }
}

// One CTA (4 warps) per query head. Each warp strides over KV positions using
// online softmax in registers (m_w, l_w, o_acc[]), then merges across warps in
// shared memory. Zero global attn_scores memory traffic.
template <typename T>
__global__ void gqa_decode_attention_kernel(const T* __restrict__ q,
                                            const T* __restrict__ k_cache,
                                            const T* __restrict__ v_cache,
                                            T* __restrict__ out,
                                            int kv_len,
                                            int n_heads,
                                            int n_kv_heads,
                                            int head_dim) {
  const int h = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid / kWarpSize;
  const int lane = tid & (kWarpSize - 1);

  const int group_size = n_heads / n_kv_heads;
  const int kv_h = h / group_size;
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const std::size_t kv_tok_stride =
      static_cast<std::size_t>(n_kv_heads) * static_cast<std::size_t>(head_dim);

  const T* q_head = q + static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
  T* out_head = out + static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);

  __shared__ float s_q[kMaxHeadDim];
  for (int d = tid; d < head_dim; d += kBlockThreads) {
    s_q[d] = load_f32(q_head + d);
  }
  __syncthreads();

  float m_w = -CUDART_INF_F;
  float l_w = 0.0f;
  float o_acc[kMaxDimsPerLane];
#pragma unroll
  for (int j = 0; j < kMaxDimsPerLane; ++j) {
    o_acc[j] = 0.0f;
  }

  for (int kt = warp_id; kt < kv_len; kt += kNumWarps) {
    const std::size_t kv_off =
        static_cast<std::size_t>(kt) * kv_tok_stride +
        static_cast<std::size_t>(kv_h) * static_cast<std::size_t>(head_dim);
    const T* k_vec = k_cache + kv_off;
    const T* v_vec = v_cache + kv_off;

    float partial_dot = 0.0f;
#pragma unroll
    for (int j = 0; j < kMaxDimsPerLane; ++j) {
      const int d = lane + j * kWarpSize;
      if (d < head_dim) {
        partial_dot = fmaf(s_q[d], load_f32(k_vec + d), partial_dot);
      }
    }
    float dot = warp_reduce_sum(partial_dot);
    dot = __shfl_sync(0xFFFFFFFFu, dot, 0);
    const float score = dot * scale;

    const float m_new = fmaxf(m_w, score);
    const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
    const float beta = expf(score - m_new);
    l_w = l_w * alpha + beta;
    m_w = m_new;

#pragma unroll
    for (int j = 0; j < kMaxDimsPerLane; ++j) {
      const int d = lane + j * kWarpSize;
      if (d < head_dim) {
        o_acc[j] = fmaf(beta, load_f32(v_vec + d), o_acc[j] * alpha);
      }
    }
  }

  __shared__ float s_m[kNumWarps];
  __shared__ float s_l[kNumWarps];
  __shared__ float s_o[kNumWarps][kMaxHeadDim];

  if (lane == 0) {
    s_m[warp_id] = m_w;
    s_l[warp_id] = l_w;
  }
#pragma unroll
  for (int j = 0; j < kMaxDimsPerLane; ++j) {
    const int d = lane + j * kWarpSize;
    if (d < head_dim) {
      s_o[warp_id][d] = o_acc[j];
    }
  }
  __syncthreads();

  for (int d = tid; d < head_dim; d += kBlockThreads) {
    float m_all = -CUDART_INF_F;
#pragma unroll
    for (int w = 0; w < kNumWarps; ++w) {
      if (s_l[w] > 0.0f) {
        m_all = fmaxf(m_all, s_m[w]);
      }
    }

    float l_all = 0.0f;
    float o_all = 0.0f;
#pragma unroll
    for (int w = 0; w < kNumWarps; ++w) {
      if (s_l[w] > 0.0f) {
        const float factor = expf(s_m[w] - m_all);
        l_all += s_l[w] * factor;
        o_all += s_o[w][d] * factor;
      }
    }
    store_f32(out_head + d, o_all / l_all);
  }
}

void validate_decode_attn_args(int kv_len, int n_heads, int n_kv_heads, int head_dim) {
  if (kv_len <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
      head_dim > kMaxHeadDim || (n_heads % n_kv_heads) != 0) {
    throw std::invalid_argument("cuda::gqa_decode_attention: invalid dimensions");
  }
}

}  // namespace

void gqa_decode_attention_f32(const float* d_q,
                              const float* d_k_cache,
                              const float* d_v_cache,
                              float* d_out,
                              int kv_len,
                              int n_heads,
                              int n_kv_heads,
                              int head_dim) {
  validate_decode_attn_args(kv_len, n_heads, n_kv_heads, head_dim);
  gqa_decode_attention_kernel<float>
      <<<static_cast<unsigned int>(n_heads), kBlockThreads>>>(
          d_q, d_k_cache, d_v_cache, d_out, kv_len, n_heads, n_kv_heads, head_dim);
  CUDA_CHECK_LAST();
}

void gqa_decode_attention_f16(const std::uint16_t* d_q,
                              const std::uint16_t* d_k_cache,
                              const std::uint16_t* d_v_cache,
                              std::uint16_t* d_out,
                              int kv_len,
                              int n_heads,
                              int n_kv_heads,
                              int head_dim) {
  validate_decode_attn_args(kv_len, n_heads, n_kv_heads, head_dim);
  gqa_decode_attention_kernel<__half>
      <<<static_cast<unsigned int>(n_heads), kBlockThreads>>>(
          reinterpret_cast<const __half*>(d_q),
          reinterpret_cast<const __half*>(d_k_cache),
          reinterpret_cast<const __half*>(d_v_cache),
          reinterpret_cast<__half*>(d_out),
          kv_len,
          n_heads,
          n_kv_heads,
          head_dim);
  CUDA_CHECK_LAST();
}

}  // namespace llm::ops::cuda
