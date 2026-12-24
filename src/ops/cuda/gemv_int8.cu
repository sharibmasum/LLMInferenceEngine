#include "ops/cuda/cuda_utils.cuh"
#include "ops/cuda/gemv_int8.cuh"

#include <cuda_fp16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace llm::ops::cuda {

namespace {

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kBlockThreads = kWarpSize * kWarpsPerBlock;  // 128 threads/block

// Prefill tiled W8A16 GEMM dimensions (matches gemm.cu: 64x64x16, 4x4 reg tile).
constexpr int kBM = 64;
constexpr int kBN = 64;
constexpr int kBK = 16;
constexpr int kTM = 4;
constexpr int kTN = 4;
constexpr int kBlockX = kBN / kTN;  // 16
constexpr int kBlockY = kBM / kTM;  // 16 (256 threads/block)

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
  }
  return val;
}

__device__ __forceinline__ int warp_reduce_sum_i32(int val) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
  }
  return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, offset));
  }
  return val;
}

template <typename OutT>
__device__ __forceinline__ void store_out(OutT* dst, int idx, float val) {
  if constexpr (std::is_same_v<OutT, __half>) {
    dst[idx] = __float2half_rn(val);
  } else {
    dst[idx] = val;
  }
}

bool is_aligned_16(const void* ptr) {
  return (reinterpret_cast<std::uintptr_t>(ptr) & 15u) == 0u;
}

// Dot product of 4 packed signed int8 weights against 4 FP16 activations (as 2x half2).
__device__ __forceinline__ float dot_i8x4_half2x2(int packed_w,
                                                  __half2 x01,
                                                  __half2 x23) {
  const float2 xf0 = __half22float2(x01);
  const float2 xf1 = __half22float2(x23);
  const float w0 = static_cast<float>(static_cast<std::int8_t>(packed_w & 0xFF));
  const float w1 = static_cast<float>(static_cast<std::int8_t>((packed_w >> 8) & 0xFF));
  const float w2 = static_cast<float>(static_cast<std::int8_t>((packed_w >> 16) & 0xFF));
  const float w3 = static_cast<float>(static_cast<std::int8_t>((packed_w >> 24) & 0xFF));
  float acc = xf0.x * w0;
  acc = fmaf(xf0.y, w1, acc);
  acc = fmaf(xf1.x, w2, acc);
  acc = fmaf(xf1.y, w3, acc);
  return acc;
}

// Dot product of 16 packed int8 weights (int4 = 128-bit load) against 16 FP16
// activations (two 128-bit float4 loads).
__device__ __forceinline__ float dot_i8x16_half16(int4 wv, float4 xv_lo, float4 xv_hi) {
  const __half2* xh_lo = reinterpret_cast<const __half2*>(&xv_lo);
  const __half2* xh_hi = reinterpret_cast<const __half2*>(&xv_hi);
  float acc = dot_i8x4_half2x2(wv.x, xh_lo[0], xh_lo[1]);
  acc += dot_i8x4_half2x2(wv.y, xh_lo[2], xh_lo[3]);
  acc += dot_i8x4_half2x2(wv.z, xh_hi[0], xh_hi[1]);
  acc += dot_i8x4_half2x2(wv.w, xh_hi[2], xh_hi[3]);
  return acc;
}

// Hardware __dp4a on sm_61+ (including Tesla T4 sm_75) with scalar fallback.
__device__ __forceinline__ int dp4a_s8(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  return __dp4a(a, b, c);
#else
  const int a0 = static_cast<int>(static_cast<std::int8_t>(a & 0xFF));
  const int a1 = static_cast<int>(static_cast<std::int8_t>((a >> 8) & 0xFF));
  const int a2 = static_cast<int>(static_cast<std::int8_t>((a >> 16) & 0xFF));
  const int a3 = static_cast<int>(static_cast<std::int8_t>((a >> 24) & 0xFF));
  const int b0 = static_cast<int>(static_cast<std::int8_t>(b & 0xFF));
  const int b1 = static_cast<int>(static_cast<std::int8_t>((b >> 8) & 0xFF));
  const int b2 = static_cast<int>(static_cast<std::int8_t>((b >> 16) & 0xFF));
  const int b3 = static_cast<int>(static_cast<std::int8_t>((b >> 24) & 0xFF));
  return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
}

__device__ __forceinline__ int dot_dp4a_i8x16(int4 xv, int4 wv, int acc) {
  acc = dp4a_s8(xv.x, wv.x, acc);
  acc = dp4a_s8(xv.y, wv.y, acc);
  acc = dp4a_s8(xv.z, wv.z, acc);
  acc = dp4a_s8(xv.w, wv.w, acc);
  return acc;
}

// -----------------------------------------------------------------------------
// W8A16 Vectorized Decode GEMV Kernels
// -----------------------------------------------------------------------------

// Large-N vectorized W8A16 GEMV: 4 warps/block, 2 rows/warp (8 rows/block).
// Loads 16 int8 weights (128-bit int4) per thread per iteration and shares the
// two 128-bit activation loads across two output rows.
template <typename OutT>
__global__ void gemv_w8a16_vec16_2row_kernel(const __half* __restrict__ x,
                                             const std::int8_t* __restrict__ w_q,
                                             const float* __restrict__ scales,
                                             OutT* __restrict__ y,
                                             int N,
                                             int K) {
  const int warp_id = static_cast<int>(threadIdx.x) / kWarpSize;
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const int row0 = (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id) * 2;
  if (row0 >= N) {
    return;
  }
  const int row1 = row0 + 1;
  const bool has_row1 = (row1 < N);

  const int k_vec = K / 16;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  const int4* w0 =
      reinterpret_cast<const int4*>(w_q + static_cast<std::size_t>(row0) * K);
  const int4* w1 =
      has_row1 ? reinterpret_cast<const int4*>(w_q + static_cast<std::size_t>(row1) * K)
               : nullptr;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int i = lane; i < k_vec; i += kWarpSize) {
    const float4 xv_lo = __ldg(x4 + 2 * i);
    const float4 xv_hi = __ldg(x4 + 2 * i + 1);
    acc0 += dot_i8x16_half16(__ldg(w0 + i), xv_lo, xv_hi);
    if (has_row1) {
      acc1 += dot_i8x16_half16(__ldg(w1 + i), xv_lo, xv_hi);
    }
  }

  acc0 = warp_reduce_sum(acc0);
  if (has_row1) {
    acc1 = warp_reduce_sum(acc1);
  }
  if (lane == 0) {
    store_out(y, row0, acc0 * __ldg(scales + row0));
    if (has_row1) {
      store_out(y, row1, acc1 * __ldg(scales + row1));
    }
  }
}

// Small-N vectorized W8A16 GEMV: 1 row/block, 4 warps cooperatively reducing K.
// Keeps all 40 SMs on Tesla T4 active for small-N projections (k_proj/v_proj).
template <typename OutT>
__global__ void gemv_w8a16_vec16_1row_block_kernel(const __half* __restrict__ x,
                                                   const std::int8_t* __restrict__ w_q,
                                                   const float* __restrict__ scales,
                                                   OutT* __restrict__ y,
                                                   int N,
                                                   int K) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= N) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid / kWarpSize;
  const int lane = tid & (kWarpSize - 1);

  const int k_vec = K / 16;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  const int4* w4 =
      reinterpret_cast<const int4*>(w_q + static_cast<std::size_t>(row) * K);

  float acc = 0.0f;
  for (int i = tid; i < k_vec; i += kBlockThreads) {
    const float4 xv_lo = __ldg(x4 + 2 * i);
    const float4 xv_hi = __ldg(x4 + 2 * i + 1);
    acc += dot_i8x16_half16(__ldg(w4 + i), xv_lo, xv_hi);
  }
  acc = warp_reduce_sum(acc);

  __shared__ float warp_sums[kWarpsPerBlock];
  if (lane == 0) {
    warp_sums[warp_id] = acc;
  }
  __syncthreads();

  if (warp_id == 0) {
    float total = (lane < kWarpsPerBlock) ? warp_sums[lane] : 0.0f;
    total = warp_reduce_sum(total);
    if (lane == 0) {
      store_out(y, row, total * __ldg(scales + row));
    }
  }
}

// General W8A16 scalar warp-reduction fallback for non-multiple-of-16 or unaligned K.
template <typename OutT>
__global__ void gemv_w8a16_scalar_kernel(const __half* __restrict__ x,
                                         const std::int8_t* __restrict__ w_q,
                                         const float* __restrict__ scales,
                                         OutT* __restrict__ y,
                                         int N,
                                         int K) {
  const int warp_id = static_cast<int>(threadIdx.x) / kWarpSize;
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const int row = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id;
  if (row >= N) {
    return;
  }

  const std::int8_t* w_row = w_q + static_cast<std::size_t>(row) * K;
  float acc = 0.0f;
  for (int k = lane; k < K; k += kWarpSize) {
    acc = fmaf(__half2float(x[k]), static_cast<float>(w_row[k]), acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    store_out(y, row, acc * __ldg(scales + row));
  }
}

// -----------------------------------------------------------------------------
// W8A8 sm_75 __dp4a Activation Quantization + Decode GEMV Kernels
// -----------------------------------------------------------------------------

__global__ void quantize_row_f16_to_i8_kernel(const __half* __restrict__ x,
                                              std::int8_t* __restrict__ x_q,
                                              float* __restrict__ x_scale,
                                              int K) {
  constexpr int kQuantThreads = 256;
  constexpr int kQuantWarps = kQuantThreads / kWarpSize;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid / kWarpSize;
  const int lane = tid & (kWarpSize - 1);

  float local_max = 0.0f;
  for (int k = tid; k < K; k += kQuantThreads) {
    local_max = fmaxf(local_max, fabsf(__half2float(x[k])));
  }
  local_max = warp_reduce_max(local_max);

  __shared__ float warp_maxes[kQuantWarps];
  if (lane == 0) {
    warp_maxes[warp_id] = local_max;
  }
  __syncthreads();

  __shared__ float shared_inv_scale;
  if (warp_id == 0) {
    float row_max = (lane < kQuantWarps) ? warp_maxes[lane] : 0.0f;
    row_max = warp_reduce_max(row_max);
    if (lane == 0) {
      const float scale = (row_max > 0.0f) ? (row_max / 127.0f) : 1.0f;
      *x_scale = scale;
      shared_inv_scale = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    }
  }
  __syncthreads();

  const float inv_scale = shared_inv_scale;
  for (int k = tid; k < K; k += kQuantThreads) {
    const float scaled = __half2float(x[k]) * inv_scale;
    const int q = __float2int_rn(scaled);
    const int clamped = max(-127, min(127, q));
    x_q[k] = static_cast<std::int8_t>(clamped);
  }
}

template <typename OutT>
__global__ void gemv_w8a8_dp4a_vec16_2row_kernel(const std::int8_t* __restrict__ x_q,
                                                 const float* __restrict__ x_scale,
                                                 const std::int8_t* __restrict__ w_q,
                                                 const float* __restrict__ w_scales,
                                                 OutT* __restrict__ y,
                                                 int N,
                                                 int K) {
  const int warp_id = static_cast<int>(threadIdx.x) / kWarpSize;
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const int row0 = (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id) * 2;
  if (row0 >= N) {
    return;
  }
  const int row1 = row0 + 1;
  const bool has_row1 = (row1 < N);

  const int k_vec = K / 16;
  const int4* x4 = reinterpret_cast<const int4*>(x_q);
  const int4* w0 =
      reinterpret_cast<const int4*>(w_q + static_cast<std::size_t>(row0) * K);
  const int4* w1 =
      has_row1 ? reinterpret_cast<const int4*>(w_q + static_cast<std::size_t>(row1) * K)
               : nullptr;

  int acc0 = 0;
  int acc1 = 0;
  for (int i = lane; i < k_vec; i += kWarpSize) {
    const int4 xv = __ldg(x4 + i);
    acc0 = dot_dp4a_i8x16(xv, __ldg(w0 + i), acc0);
    if (has_row1) {
      acc1 = dot_dp4a_i8x16(xv, __ldg(w1 + i), acc1);
    }
  }

  acc0 = warp_reduce_sum_i32(acc0);
  if (has_row1) {
    acc1 = warp_reduce_sum_i32(acc1);
  }
  if (lane == 0) {
    const float xs = __ldg(x_scale);
    store_out(y, row0, static_cast<float>(acc0) * (__ldg(w_scales + row0) * xs));
    if (has_row1) {
      store_out(y, row1, static_cast<float>(acc1) * (__ldg(w_scales + row1) * xs));
    }
  }
}

template <typename OutT>
__global__ void gemv_w8a8_dp4a_vec16_1row_block_kernel(
    const std::int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const std::int8_t* __restrict__ w_q,
    const float* __restrict__ w_scales,
    OutT* __restrict__ y,
    int N,
    int K) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= N) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid / kWarpSize;
  const int lane = tid & (kWarpSize - 1);

  const int k_vec = K / 16;
  const int4* x4 = reinterpret_cast<const int4*>(x_q);
  const int4* w4 =
      reinterpret_cast<const int4*>(w_q + static_cast<std::size_t>(row) * K);

  int acc = 0;
  for (int i = tid; i < k_vec; i += kBlockThreads) {
    acc = dot_dp4a_i8x16(__ldg(x4 + i), __ldg(w4 + i), acc);
  }
  acc = warp_reduce_sum_i32(acc);

  __shared__ int warp_sums[kWarpsPerBlock];
  if (lane == 0) {
    warp_sums[warp_id] = acc;
  }
  __syncthreads();

  if (warp_id == 0) {
    int total = (lane < kWarpsPerBlock) ? warp_sums[lane] : 0;
    total = warp_reduce_sum_i32(total);
    if (lane == 0) {
      const float xs = __ldg(x_scale);
      store_out(y, row, static_cast<float>(total) * (__ldg(w_scales + row) * xs));
    }
  }
}

template <typename OutT>
__global__ void gemv_w8a8_dp4a_scalar_kernel(const std::int8_t* __restrict__ x_q,
                                             const float* __restrict__ x_scale,
                                             const std::int8_t* __restrict__ w_q,
                                             const float* __restrict__ w_scales,
                                             OutT* __restrict__ y,
                                             int N,
                                             int K) {
  const int warp_id = static_cast<int>(threadIdx.x) / kWarpSize;
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const int row = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id;
  if (row >= N) {
    return;
  }

  const std::int8_t* w_row = w_q + static_cast<std::size_t>(row) * K;
  int acc = 0;
  for (int k = lane; k < K; k += kWarpSize) {
    acc += static_cast<int>(x_q[k]) * static_cast<int>(w_row[k]);
  }
  acc = warp_reduce_sum_i32(acc);
  if (lane == 0) {
    const float xs = __ldg(x_scale);
    store_out(y, row, static_cast<float>(acc) * (__ldg(w_scales + row) * xs));
  }
}

// -----------------------------------------------------------------------------
// W8A16 Tiled Prefill GEMM Kernel (M > 1)
// -----------------------------------------------------------------------------

// 64x64x16 shared-memory + 4x4 register-tiled W8A16 GEMM for Y[M, N] = X[M, K] @ W[N, K]^T.
// Converts int8 weights to FP32 on load into shared memory and multiplies each
// output column by scales[n] once after the K reduction loop.
template <typename OutT>
__global__ void tiled_gemm_w8a16_kernel(const __half* __restrict__ x,
                                        const std::int8_t* __restrict__ w_q,
                                        const float* __restrict__ scales,
                                        OutT* __restrict__ y,
                                        int M,
                                        int N,
                                        int K) {
  __shared__ float As[kBM][kBK + 1];
  __shared__ float Bs[kBN][kBK + 1];

  const int tx = static_cast<int>(threadIdx.x);  // 0..15
  const int ty = static_cast<int>(threadIdx.y);  // 0..15
  const int tid = ty * kBlockX + tx;             // 0..255

  const int block_m = static_cast<int>(blockIdx.y) * kBM;
  const int block_n = static_cast<int>(blockIdx.x) * kBN;

  const int load_row_base = tid / kBK;  // 0..15
  const int load_k = tid % kBK;         // 0..15

  float acc[kTM][kTN];
#pragma unroll
  for (int i = 0; i < kTM; ++i) {
#pragma unroll
    for (int j = 0; j < kTN; ++j) {
      acc[i][j] = 0.0f;
    }
  }

  for (int k0 = 0; k0 < K; k0 += kBK) {
    const int gk = k0 + load_k;
    const bool k_valid = (gk < K);

#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int sr = load_row_base + s * 16;
      const int gm = block_m + sr;
      const int gn = block_n + sr;

      As[sr][load_k] =
          (gm < M && k_valid)
              ? __half2float(__ldg(x + static_cast<std::size_t>(gm) * K + gk))
              : 0.0f;
      Bs[sr][load_k] =
          (gn < N && k_valid)
              ? static_cast<float>(__ldg(w_q + static_cast<std::size_t>(gn) * K + gk))
              : 0.0f;
    }

    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < kBK; ++kk) {
      float a_reg[kTM];
      float b_reg[kTN];
#pragma unroll
      for (int i = 0; i < kTM; ++i) {
        a_reg[i] = As[ty * kTM + i][kk];
      }
#pragma unroll
      for (int j = 0; j < kTN; ++j) {
        b_reg[j] = Bs[tx * kTN + j][kk];
      }
#pragma unroll
      for (int i = 0; i < kTM; ++i) {
#pragma unroll
        for (int j = 0; j < kTN; ++j) {
          acc[i][j] = fmaf(a_reg[i], b_reg[j], acc[i][j]);
        }
      }
    }

    __syncthreads();
  }

  float col_scales[kTN];
#pragma unroll
  for (int j = 0; j < kTN; ++j) {
    const int gn = block_n + tx * kTN + j;
    col_scales[j] = (gn < N) ? __ldg(scales + gn) : 0.0f;
  }

#pragma unroll
  for (int i = 0; i < kTM; ++i) {
    const int gm = block_m + ty * kTM + i;
    if (gm >= M) {
      continue;
    }
#pragma unroll
    for (int j = 0; j < kTN; ++j) {
      const int gn = block_n + tx * kTN + j;
      if (gn < N) {
        store_out(y, static_cast<int>(static_cast<std::size_t>(gm) * N + gn),
                  acc[i][j] * col_scales[j]);
      }
    }
  }
}

template <typename OutT>
void dispatch_gemv_w8a16(const std::uint16_t* d_x,
                         const std::int8_t* d_w_q,
                         const float* d_w_scales,
                         OutT* d_y,
                         int N,
                         int K) {
  if (N < 0 || K < 0) {
    throw std::invalid_argument("cuda::gemv_w8a16: negative dimensions");
  }
  if (N == 0) {
    return;
  }

  const auto* hx = reinterpret_cast<const __half*>(d_x);
  const bool can_vec16 = (K >= 16) && ((K % 16) == 0) && is_aligned_16(d_x) &&
                         is_aligned_16(d_w_q);
  if (can_vec16) {
    if (N < 1024) {
      gemv_w8a16_vec16_1row_block_kernel<OutT>
          <<<static_cast<unsigned int>(N), kBlockThreads>>>(
              hx, d_w_q, d_w_scales, d_y, N, K);
    } else {
      constexpr int kRowsPerBlock = kWarpsPerBlock * 2;
      const unsigned int blocks =
          static_cast<unsigned int>(ceil_div(N, kRowsPerBlock));
      gemv_w8a16_vec16_2row_kernel<OutT><<<blocks, kBlockThreads>>>(
          hx, d_w_q, d_w_scales, d_y, N, K);
    }
  } else {
    const unsigned int blocks =
        static_cast<unsigned int>(ceil_div(N, kWarpsPerBlock));
    gemv_w8a16_scalar_kernel<OutT><<<blocks, kBlockThreads>>>(
        hx, d_w_q, d_w_scales, d_y, N, K);
  }
  CUDA_CHECK_LAST();
}

template <typename OutT>
void dispatch_gemv_w8a8_dp4a(const std::uint16_t* d_x,
                             const std::int8_t* d_w_q,
                             const float* d_w_scales,
                             OutT* d_y,
                             std::int8_t* d_x_q_scratch,
                             float* d_x_scale_scratch,
                             int N,
                             int K) {
  if (N < 0 || K < 0) {
    throw std::invalid_argument("cuda::gemv_w8a8_dp4a: negative dimensions");
  }
  if (N == 0) {
    return;
  }
  if (d_x_q_scratch == nullptr || d_x_scale_scratch == nullptr) {
    throw std::invalid_argument(
        "cuda::gemv_w8a8_dp4a: pre-allocated activation scratch buffers required");
  }

  quantize_row_f16_to_i8(d_x, d_x_q_scratch, d_x_scale_scratch, K);

  const bool can_vec16 = (K >= 16) && ((K % 16) == 0) &&
                         is_aligned_16(d_x_q_scratch) && is_aligned_16(d_w_q);
  if (can_vec16) {
    if (N < 1024) {
      gemv_w8a8_dp4a_vec16_1row_block_kernel<OutT>
          <<<static_cast<unsigned int>(N), kBlockThreads>>>(
              d_x_q_scratch, d_x_scale_scratch, d_w_q, d_w_scales, d_y, N, K);
    } else {
      constexpr int kRowsPerBlock = kWarpsPerBlock * 2;
      const unsigned int blocks =
          static_cast<unsigned int>(ceil_div(N, kRowsPerBlock));
      gemv_w8a8_dp4a_vec16_2row_kernel<OutT><<<blocks, kBlockThreads>>>(
          d_x_q_scratch, d_x_scale_scratch, d_w_q, d_w_scales, d_y, N, K);
    }
  } else {
    const unsigned int blocks =
        static_cast<unsigned int>(ceil_div(N, kWarpsPerBlock));
    gemv_w8a8_dp4a_scalar_kernel<OutT><<<blocks, kBlockThreads>>>(
        d_x_q_scratch, d_x_scale_scratch, d_w_q, d_w_scales, d_y, N, K);
  }
  CUDA_CHECK_LAST();
}

template <typename OutT>
void dispatch_matmul_w8a16(const std::uint16_t* d_x,
                           const std::int8_t* d_w_q,
                           const float* d_w_scales,
                           OutT* d_y,
                           int M,
                           int N,
                           int K,
                           bool use_dp4a,
                           std::int8_t* d_x_q_scratch,
                           float* d_x_scale_scratch) {
  if (M < 0 || N < 0 || K < 0) {
    throw std::invalid_argument("cuda::matmul_w8a16: negative dimensions");
  }
  if (M == 0 || N == 0) {
    return;
  }
  if (M == 1) {
    if (use_dp4a) {
      dispatch_gemv_w8a8_dp4a<OutT>(
          d_x, d_w_q, d_w_scales, d_y, d_x_q_scratch, d_x_scale_scratch, N, K);
    } else {
      dispatch_gemv_w8a16<OutT>(d_x, d_w_q, d_w_scales, d_y, N, K);
    }
    return;
  }

  const dim3 block(kBlockX, kBlockY);
  const dim3 grid(static_cast<unsigned int>(ceil_div(N, kBN)),
                  static_cast<unsigned int>(ceil_div(M, kBM)));
  tiled_gemm_w8a16_kernel<OutT><<<grid, block>>>(
      reinterpret_cast<const __half*>(d_x), d_w_q, d_w_scales, d_y, M, N, K);
  CUDA_CHECK_LAST();
}

}  // namespace

void quantize_row_f16_to_i8(const std::uint16_t* d_x,
                            std::int8_t* d_x_q,
                            float* d_x_scale,
                            int K) {
  if (K < 0) {
    throw std::invalid_argument("cuda::quantize_row_f16_to_i8: negative K");
  }
  quantize_row_f16_to_i8_kernel<<<1, 256>>>(
      reinterpret_cast<const __half*>(d_x), d_x_q, d_x_scale, K);
  CUDA_CHECK_LAST();
}

void gemv_w8a16_f16(const std::uint16_t* d_x,
                    const std::int8_t* d_w_q,
                    const float* d_w_scales,
                    std::uint16_t* d_y,
                    int N,
                    int K) {
  dispatch_gemv_w8a16<__half>(
      d_x, d_w_q, d_w_scales, reinterpret_cast<__half*>(d_y), N, K);
}

void gemv_w8a16_f16_to_f32(const std::uint16_t* d_x,
                           const std::int8_t* d_w_q,
                           const float* d_w_scales,
                           float* d_y,
                           int N,
                           int K) {
  dispatch_gemv_w8a16<float>(d_x, d_w_q, d_w_scales, d_y, N, K);
}

void gemv_w8a8_dp4a_f16(const std::uint16_t* d_x,
                        const std::int8_t* d_w_q,
                        const float* d_w_scales,
                        std::uint16_t* d_y,
                        std::int8_t* d_x_q_scratch,
                        float* d_x_scale_scratch,
                        int N,
                        int K) {
  dispatch_gemv_w8a8_dp4a<__half>(d_x,
                                  d_w_q,
                                  d_w_scales,
                                  reinterpret_cast<__half*>(d_y),
                                  d_x_q_scratch,
                                  d_x_scale_scratch,
                                  N,
                                  K);
}

void gemv_w8a8_dp4a_f16_to_f32(const std::uint16_t* d_x,
                               const std::int8_t* d_w_q,
                               const float* d_w_scales,
                               float* d_y,
                               std::int8_t* d_x_q_scratch,
                               float* d_x_scale_scratch,
                               int N,
                               int K) {
  dispatch_gemv_w8a8_dp4a<float>(
      d_x, d_w_q, d_w_scales, d_y, d_x_q_scratch, d_x_scale_scratch, N, K);
}

void matmul_w8a16_f16(const std::uint16_t* d_x,
                      const std::int8_t* d_w_q,
                      const float* d_w_scales,
                      std::uint16_t* d_y,
                      int M,
                      int N,
                      int K,
                      bool use_dp4a,
                      std::int8_t* d_x_q_scratch,
                      float* d_x_scale_scratch) {
  dispatch_matmul_w8a16<__half>(d_x,
                                d_w_q,
                                d_w_scales,
                                reinterpret_cast<__half*>(d_y),
                                M,
                                N,
                                K,
                                use_dp4a,
                                d_x_q_scratch,
                                d_x_scale_scratch);
}

void matmul_w8a16_f16_to_f32(const std::uint16_t* d_x,
                             const std::int8_t* d_w_q,
                             const float* d_w_scales,
                             float* d_y,
                             int M,
                             int N,
                             int K,
                             bool use_dp4a,
                             std::int8_t* d_x_q_scratch,
                             float* d_x_scale_scratch) {
  dispatch_matmul_w8a16<float>(d_x,
                               d_w_q,
                               d_w_scales,
                               d_y,
                               M,
                               N,
                               K,
                               use_dp4a,
                               d_x_q_scratch,
                               d_x_scale_scratch);
}

}  // namespace llm::ops::cuda
