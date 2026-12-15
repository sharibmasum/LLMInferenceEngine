#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace llm {

// Standalone C++17 SentencePiece-style BPE tokenizer & detokenizer parsing
// HuggingFace tokenizer.json (matching AutoTokenizer / LlamaTokenizerFast).
class BpeTokenizer {
 public:
  static BpeTokenizer from_file(const std::string& path);
  static BpeTokenizer from_json_string(const std::string& json_text);

  // Encodes UTF-8 text into token IDs (prepending BOS when add_bos is true).
  std::vector<std::int32_t> encode(std::string_view text,
                                   bool add_bos = true) const;

  // Decodes a sequence of token IDs back into a UTF-8 string.
  std::string decode(const std::vector<std::int32_t>& ids,
                     bool skip_special_tokens = true) const;

  // Returns the raw vocabulary piece for a token ID.
  const std::string& id_to_piece(std::int32_t id) const;

  int vocab_size() const { return static_cast<int>(id_to_token_.size()); }
  std::int32_t bos_id() const { return bos_id_; }
  std::int32_t eos_id() const { return eos_id_; }
  std::int32_t unk_id() const { return unk_id_; }
  bool is_special(std::int32_t id) const;

  // Incremental UTF-8 safe streaming detokenizer (buffers partial multi-byte
  // <0xXX> byte-fallback sequences and applies leading-space stripping).
  class StreamDecoder {
   public:
    explicit StreamDecoder(const BpeTokenizer& tokenizer,
                           bool skip_special_tokens = true);

    std::string push(std::int32_t token_id);
    std::string flush();
    void reset();

   private:
    const BpeTokenizer* tokenizer_;
    bool skip_special_tokens_;
    bool stripped_leading_space_ = false;
    bool seen_any_byte_ = false;
    std::string pending_bytes_;
  };

 private:
  struct AddedToken {
    std::string content;
    std::int32_t id = -1;
    bool special = false;
  };

  void encode_bpe_segment(std::string_view segment,
                          bool is_first_piece,
                          std::vector<std::int32_t>& out) const;
  bool parse_byte_token(std::string_view piece, std::uint8_t& byte_out) const;

  std::vector<std::string> id_to_token_;
  std::unordered_map<std::string, std::int32_t> token_to_id_;
  std::unordered_map<std::string, std::int32_t> merge_ranks_;
  std::vector<AddedToken> added_tokens_;
  std::unordered_set<std::int32_t> special_ids_;

  bool byte_fallback_ = true;
  bool strip_leading_space_ = true;
  std::int32_t byte_token_ids_[256] = {};
  std::int32_t bos_id_ = 1;
  std::int32_t eos_id_ = 2;
  std::int32_t unk_id_ = 0;
};

}  // namespace llm
