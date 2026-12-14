#include "ops/cuda/cuda_utils.cuh"
#include "ops/cuda/ops.cuh"

#include <stdexcept>

namespace llm::ops::cuda {

namespace {

__global__ void embedding_lookup_kernel(const std::int32_t* __restrict__ token_ids,
                                        const float* __restrict__ embed_table,
                                        float* __restrict__ out,
                                        int seq_len,
                                        int vocab_size,
                                        int hidden_size) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total =
      static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(hidden_size);
  if (idx >= total) {
    return;
  }

  const int t = static_cast<int>(idx / static_cast<std::size_t>(hidden_size));
  const int d = static_cast<int>(idx % static_cast<std::size_t>(hidden_size));
  const std::int32_t tok = token_ids[t];
  if (tok >= 0 && tok < vocab_size) {
    out[idx] = embed_table[static_cast<std::size_t>(tok) *
                               static_cast<std::size_t>(hidden_size) +
                           static_cast<std::size_t>(d)];
  } else {
    out[idx] = 0.0f;
  }
}

}  // namespace

void embedding_lookup(const std::int32_t* d_token_ids,
                      const float* d_embed_table,
                      float* d_out,
                      int seq_len,
                      int vocab_size,
                      int hidden_size) {
  if (seq_len < 0 || vocab_size <= 0 || hidden_size <= 0) {
    throw std::invalid_argument("cuda::embedding_lookup: invalid dimensions");
  }
  if (seq_len == 0) {
    return;
  }

  constexpr int kThreads = 256;
  const std::size_t total =
      static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(hidden_size);
  const unsigned int blocks =
      static_cast<unsigned int>(ceil_div_size(total, kThreads));
  embedding_lookup_kernel<<<blocks, kThreads>>>(
      d_token_ids, d_embed_table, d_out, seq_len, vocab_size, hidden_size);
  CUDA_CHECK_LAST();
}

}  // namespace llm::ops::cuda
