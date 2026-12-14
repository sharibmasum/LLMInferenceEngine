#include "ops/cpu/ops.hpp"

#include <cstring>
#include <stdexcept>
#include <string>

namespace llm::ops::cpu {

void embedding_lookup(const std::int32_t* token_ids,
                      const float* embed_table,
                      float* out,
                      int seq_len,
                      int vocab_size,
                      int hidden_size) {
  if (seq_len < 0 || vocab_size <= 0 || hidden_size <= 0) {
    throw std::invalid_argument("embedding_lookup: invalid dimensions");
  }
  const std::size_t row_bytes =
      static_cast<std::size_t>(hidden_size) * sizeof(float);
  for (int t = 0; t < seq_len; ++t) {
    const std::int32_t id = token_ids[t];
    if (id < 0 || id >= vocab_size) {
      throw std::out_of_range("embedding_lookup: token ID " + std::to_string(id) +
                              " out of range [0, " + std::to_string(vocab_size) + ")");
    }
    const float* src_row =
        embed_table + static_cast<std::size_t>(id) * static_cast<std::size_t>(hidden_size);
    float* dst_row =
        out + static_cast<std::size_t>(t) * static_cast<std::size_t>(hidden_size);
    std::memcpy(dst_row, src_row, row_bytes);
  }
}

}  // namespace llm::ops::cpu
