#include "core/tokenizer.hpp"

#include "core/json.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <functional>
#include <queue>
#include <sstream>
#include <stdexcept>

namespace llm {

namespace {

constexpr const char* kMetaspace = "\xE2\x96\x81";  // U+2581 LOWER ONE EIGHTH BLOCK
constexpr std::size_t kMetaspaceLen = 3;

std::string make_merge_key(std::string_view a, std::string_view b) {
  std::string key;
  key.reserve(a.size() + 1 + b.size());
  key.append(a.data(), a.size());
  key.push_back('\0');
  key.append(b.data(), b.size());
  return key;
}

int hex_digit_value(char c) {
  if (c >= '0' && c <= '9') {
    return c - '0';
  }
  if (c >= 'A' && c <= 'F') {
    return 10 + (c - 'A');
  }
  if (c >= 'a' && c <= 'f') {
    return 10 + (c - 'a');
  }
  return -1;
}

std::size_t utf8_char_len(unsigned char lead) {
  if ((lead & 0x80u) == 0) {
    return 1;
  }
  if ((lead & 0xE0u) == 0xC0u) {
    return 2;
  }
  if ((lead & 0xF0u) == 0xE0u) {
    return 3;
  }
  if ((lead & 0xF8u) == 0xF0u) {
    return 4;
  }
  return 1;
}

// Returns the length of the longest prefix of `buf` containing only complete
// UTF-8 codepoints (keeping any truncated trailing multi-byte sequence buffered).
std::size_t utf8_complete_prefix_len(std::string_view buf) {
  std::size_t i = 0;
  while (i < buf.size()) {
    const unsigned char lead = static_cast<unsigned char>(buf[i]);
    const std::size_t needed = utf8_char_len(lead);
    if (needed == 1) {
      ++i;
      continue;
    }
    if (i + needed > buf.size()) {
      // Check whether existing trailing bytes are valid continuations.
      bool valid_partial = true;
      for (std::size_t j = 1; i + j < buf.size(); ++j) {
        if ((static_cast<unsigned char>(buf[i + j]) & 0xC0u) != 0x80u) {
          valid_partial = false;
          break;
        }
      }
      if (valid_partial) {
        break;  // Wait for remaining continuation bytes.
      }
      ++i;  // Malformed sequence; don't stall.
      continue;
    }
    bool valid_seq = true;
    for (std::size_t j = 1; j < needed; ++j) {
      if ((static_cast<unsigned char>(buf[i + j]) & 0xC0u) != 0x80u) {
        valid_seq = false;
        break;
      }
    }
    i += valid_seq ? needed : 1;
  }
  return i;
}

std::string replace_metaspace_with_space(std::string_view piece) {
  std::string out;
  out.reserve(piece.size());
  std::size_t i = 0;
  while (i < piece.size()) {
    if (i + kMetaspaceLen <= piece.size() &&
        piece.substr(i, kMetaspaceLen) == kMetaspace) {
      out.push_back(' ');
      i += kMetaspaceLen;
    } else {
      out.push_back(piece[i]);
      ++i;
    }
  }
  return out;
}

}  // namespace

bool BpeTokenizer::parse_byte_token(std::string_view piece,
                                    std::uint8_t& byte_out) const {
  if (piece.size() != 6 || piece[0] != '<' || piece[1] != '0' || piece[2] != 'x' ||
      piece[5] != '>') {
    return false;
  }
  const int hi = hex_digit_value(piece[3]);
  const int lo = hex_digit_value(piece[4]);
  if (hi < 0 || lo < 0) {
    return false;
  }
  byte_out = static_cast<std::uint8_t>((hi << 4) | lo);
  return true;
}

BpeTokenizer BpeTokenizer::from_file(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    throw std::runtime_error("Failed to open tokenizer file: " + path);
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return from_json_string(oss.str());
}

BpeTokenizer BpeTokenizer::from_json_string(const std::string& json_text) {
  const JsonValue root = parse_json(json_text);
  if (!root.is_object()) {
    throw std::runtime_error("tokenizer.json root must be an object");
  }

  BpeTokenizer tok;
  for (int b = 0; b < 256; ++b) {
    tok.byte_token_ids_[b] = -1;
  }

  const JsonValue& model = root.at("model");
  if (!model.is_object()) {
    throw std::runtime_error("tokenizer.json 'model' must be an object");
  }
  if (model.contains("byte_fallback") && model.at("byte_fallback").is_bool()) {
    tok.byte_fallback_ = model.at("byte_fallback").as_bool();
  }

  // 1. Load vocabulary
  const auto& vocab_obj = model.at("vocab").as_object();
  std::int32_t max_id = -1;
  for (const auto& [piece, id_val] : vocab_obj) {
    const std::int32_t id = static_cast<std::int32_t>(id_val.as_int());
    if (id < 0) {
      throw std::runtime_error("Negative token ID in tokenizer vocab for: " + piece);
    }
    if (id > max_id) {
      max_id = id;
    }
  }
  if (max_id < 0) {
    throw std::runtime_error("Tokenizer vocabulary is empty");
  }

  tok.id_to_token_.assign(static_cast<std::size_t>(max_id + 1), "");
  tok.token_to_id_.reserve(vocab_obj.size());
  for (const auto& [piece, id_val] : vocab_obj) {
    const std::int32_t id = static_cast<std::int32_t>(id_val.as_int());
    tok.id_to_token_[static_cast<std::size_t>(id)] = piece;
    tok.token_to_id_[piece] = id;

    std::uint8_t byte_val = 0;
    if (tok.parse_byte_token(piece, byte_val)) {
      tok.byte_token_ids_[byte_val] = id;
    }
  }

  // 2. Load added_tokens (special tokens such as <unk>, <s>, </s>)
  if (root.contains("added_tokens") && root.at("added_tokens").is_array()) {
    for (const JsonValue& item : root.at("added_tokens").as_array()) {
      AddedToken at;
      at.content = item.at("content").as_string();
      at.id = static_cast<std::int32_t>(item.at("id").as_int());
      at.special = item.contains("special") && item.at("special").is_bool() &&
                   item.at("special").as_bool();
      if (at.id >= static_cast<std::int32_t>(tok.id_to_token_.size())) {
        tok.id_to_token_.resize(static_cast<std::size_t>(at.id + 1), "");
      }
      tok.id_to_token_[static_cast<std::size_t>(at.id)] = at.content;
      tok.token_to_id_[at.content] = at.id;
      if (at.special) {
        tok.special_ids_.insert(at.id);
      }
      if (!at.content.empty()) {
        tok.added_tokens_.push_back(std::move(at));
      }
    }
    // Longest-match first when scanning raw input for added tokens.
    std::sort(tok.added_tokens_.begin(),
              tok.added_tokens_.end(),
              [](const AddedToken& a, const AddedToken& b) {
                return a.content.size() > b.content.size();
              });
  }

  // Resolve standard special token IDs
  if (auto it = tok.token_to_id_.find("<s>"); it != tok.token_to_id_.end()) {
    tok.bos_id_ = it->second;
  }
  if (auto it = tok.token_to_id_.find("</s>"); it != tok.token_to_id_.end()) {
    tok.eos_id_ = it->second;
  }
  if (model.contains("unk_token") && model.at("unk_token").is_string()) {
    const std::string& unk_str = model.at("unk_token").as_string();
    if (auto it = tok.token_to_id_.find(unk_str); it != tok.token_to_id_.end()) {
      tok.unk_id_ = it->second;
    }
  } else if (auto it = tok.token_to_id_.find("<unk>"); it != tok.token_to_id_.end()) {
    tok.unk_id_ = it->second;
  }

  // 3. Load BPE merges (supports both "a b" strings and ["a", "b"] pairs)
  const auto& merges_arr = model.at("merges").as_array();
  tok.merge_ranks_.reserve(merges_arr.size());
  for (std::size_t rank = 0; rank < merges_arr.size(); ++rank) {
    const JsonValue& entry = merges_arr[rank];
    std::string key;
    if (entry.is_string()) {
      const std::string& line = entry.as_string();
      const std::size_t sp = line.find(' ');
      if (sp == std::string::npos || sp == 0 || sp + 1 >= line.size()) {
        throw std::runtime_error("Malformed BPE merge string: " + line);
      }
      key = make_merge_key(std::string_view(line).substr(0, sp),
                           std::string_view(line).substr(sp + 1));
    } else if (entry.is_array() && entry.as_array().size() == 2) {
      key = make_merge_key(entry.as_array()[0].as_string(),
                           entry.as_array()[1].as_string());
    } else {
      throw std::runtime_error("Unsupported BPE merge entry format");
    }
    tok.merge_ranks_.emplace(std::move(key), static_cast<std::int32_t>(rank));
  }

  return tok;
}

bool BpeTokenizer::is_special(std::int32_t id) const {
  return special_ids_.find(id) != special_ids_.end();
}

const std::string& BpeTokenizer::id_to_piece(std::int32_t id) const {
  if (id < 0 || id >= vocab_size()) {
    throw std::out_of_range("Token ID out of vocabulary range: " + std::to_string(id));
  }
  return id_to_token_[static_cast<std::size_t>(id)];
}

void BpeTokenizer::encode_bpe_segment(std::string_view segment,
                                      bool is_first_piece,
                                      std::vector<std::int32_t>& out) const {
  if (segment.empty()) {
    return;
  }

  // SentencePiece Metaspace(replacement="▁", prepend_scheme="first", split=False):
  // replace ASCII spaces with "▁", and prepend "▁" only on the very first piece
  // if it does not already start with "▁".
  std::string normalized;
  normalized.reserve(segment.size() + kMetaspaceLen * 4);
  for (char c : segment) {
    if (c == ' ') {
      normalized.append(kMetaspace, kMetaspaceLen);
    } else {
      normalized.push_back(c);
    }
  }
  if (is_first_piece &&
      (normalized.size() < kMetaspaceLen ||
       std::string_view(normalized).substr(0, kMetaspaceLen) != kMetaspace)) {
    normalized.insert(0, kMetaspace, kMetaspaceLen);
  }

  struct SymbolNode {
    std::string text;
    int prev = -1;
    int next = -1;
    int version = 0;
    bool alive = true;
  };

  std::vector<SymbolNode> nodes;
  nodes.reserve(normalized.size());

  auto push_symbol = [&](std::string sym) {
    const int idx = static_cast<int>(nodes.size());
    SymbolNode node;
    node.text = std::move(sym);
    node.prev = idx - 1;
    node.next = -1;
    if (idx > 0) {
      nodes[static_cast<std::size_t>(idx - 1)].next = idx;
    }
    nodes.push_back(std::move(node));
  };

  // Split normalized text into UTF-8 characters; unknown characters fall back to <0xXX>.
  std::size_t pos = 0;
  while (pos < normalized.size()) {
    const unsigned char lead = static_cast<unsigned char>(normalized[pos]);
    std::size_t len = utf8_char_len(lead);
    if (pos + len > normalized.size()) {
      len = 1;
    }
    const std::string_view cp = std::string_view(normalized).substr(pos, len);
    pos += len;

    if (token_to_id_.find(std::string(cp)) != token_to_id_.end()) {
      push_symbol(std::string(cp));
    } else if (byte_fallback_) {
      for (char raw_c : cp) {
        const std::uint8_t b = static_cast<std::uint8_t>(raw_c);
        if (byte_token_ids_[b] >= 0) {
          push_symbol(id_to_token_[static_cast<std::size_t>(byte_token_ids_[b])]);
        } else {
          push_symbol(id_to_token_[static_cast<std::size_t>(unk_id_)]);
        }
      }
    } else {
      push_symbol(id_to_token_[static_cast<std::size_t>(unk_id_)]);
    }
  }

  if (nodes.empty()) {
    return;
  }

  struct MergeCandidate {
    std::int32_t rank;
    int left;
    int right;
    int left_ver;
    int right_ver;

    bool operator>(const MergeCandidate& other) const {
      if (rank != other.rank) {
        return rank > other.rank;
      }
      return left > other.left;
    }
  };

  std::priority_queue<MergeCandidate,
                      std::vector<MergeCandidate>,
                      std::greater<MergeCandidate>>
      pq;

  auto try_push_pair = [&](int left, int right) {
    if (left < 0 || right < 0) {
      return;
    }
    const auto& ln = nodes[static_cast<std::size_t>(left)];
    const auto& rn = nodes[static_cast<std::size_t>(right)];
    if (!ln.alive || !rn.alive) {
      return;
    }
    const auto it = merge_ranks_.find(make_merge_key(ln.text, rn.text));
    if (it != merge_ranks_.end()) {
      pq.push(MergeCandidate{it->second, left, right, ln.version, rn.version});
    }
  };

  for (int i = 0; i + 1 < static_cast<int>(nodes.size()); ++i) {
    try_push_pair(i, i + 1);
  }

  while (!pq.empty()) {
    const MergeCandidate cand = pq.top();
    pq.pop();

    auto& ln = nodes[static_cast<std::size_t>(cand.left)];
    auto& rn = nodes[static_cast<std::size_t>(cand.right)];
    if (!ln.alive || !rn.alive || ln.next != cand.right ||
        ln.version != cand.left_ver || rn.version != cand.right_ver) {
      continue;
    }

    ln.text.append(rn.text);
    ++ln.version;
    rn.alive = false;

    const int after = rn.next;
    ln.next = after;
    if (after >= 0) {
      nodes[static_cast<std::size_t>(after)].prev = cand.left;
    }

    try_push_pair(ln.prev, cand.left);
    try_push_pair(cand.left, ln.next);
  }

  for (int cur = 0; cur >= 0;) {
    const auto& node = nodes[static_cast<std::size_t>(cur)];
    if (node.alive) {
      const auto it = token_to_id_.find(node.text);
      if (it != token_to_id_.end()) {
        out.push_back(it->second);
      } else {
        out.push_back(unk_id_);
      }
    }
    cur = node.next;
  }
}

std::vector<std::int32_t> BpeTokenizer::encode(std::string_view text,
                                               bool add_bos) const {
  std::vector<std::int32_t> ids;
  if (add_bos) {
    ids.push_back(bos_id_);
  }
  if (text.empty()) {
    return ids;
  }

  // Split text on added_tokens (longest match first) so special tokens stay atomic.
  std::size_t cursor = 0;
  std::size_t seg_start = 0;
  bool is_first_piece = true;

  while (cursor < text.size()) {
    const AddedToken* matched = nullptr;
    for (const AddedToken& at : added_tokens_) {
      if (cursor + at.content.size() <= text.size() &&
          text.substr(cursor, at.content.size()) == at.content) {
        matched = &at;
        break;
      }
    }
    if (matched != nullptr) {
      if (cursor > seg_start) {
        encode_bpe_segment(text.substr(seg_start, cursor - seg_start),
                           is_first_piece,
                           ids);
        is_first_piece = false;
      }
      ids.push_back(matched->id);
      is_first_piece = false;
      cursor += matched->content.size();
      seg_start = cursor;
    } else {
      ++cursor;
    }
  }

  if (seg_start < text.size()) {
    encode_bpe_segment(text.substr(seg_start), is_first_piece, ids);
  }
  return ids;
}

std::string BpeTokenizer::decode(const std::vector<std::int32_t>& ids,
                                 bool skip_special_tokens) const {
  StreamDecoder dec(*this, skip_special_tokens);
  std::string out;
  for (std::int32_t id : ids) {
    out.append(dec.push(id));
  }
  out.append(dec.flush());
  return out;
}

// -----------------------------------------------------------------------------
// BpeTokenizer::StreamDecoder
// -----------------------------------------------------------------------------

BpeTokenizer::StreamDecoder::StreamDecoder(const BpeTokenizer& tokenizer,
                                           bool skip_special_tokens)
    : tokenizer_(&tokenizer), skip_special_tokens_(skip_special_tokens) {}

void BpeTokenizer::StreamDecoder::reset() {
  stripped_leading_space_ = false;
  seen_any_byte_ = false;
  pending_bytes_.clear();
}

std::string BpeTokenizer::StreamDecoder::push(std::int32_t token_id) {
  if (skip_special_tokens_ && tokenizer_->is_special(token_id)) {
    return {};
  }
  const std::string& piece = tokenizer_->id_to_piece(token_id);

  std::uint8_t raw_byte = 0;
  if (tokenizer_->parse_byte_token(piece, raw_byte)) {
    pending_bytes_.push_back(static_cast<char>(raw_byte));
  } else {
    pending_bytes_.append(replace_metaspace_with_space(piece));
  }

  // Apply HuggingFace Strip(content=" ", start=1, stop=0) on the very first byte.
  if (!seen_any_byte_ && !pending_bytes_.empty()) {
    seen_any_byte_ = true;
    if (tokenizer_->strip_leading_space_ && !stripped_leading_space_ &&
        pending_bytes_[0] == ' ') {
      pending_bytes_.erase(0, 1);
      stripped_leading_space_ = true;
    }
  }

  const std::size_t ready = utf8_complete_prefix_len(pending_bytes_);
  if (ready == 0) {
    return {};
  }
  std::string emitted = pending_bytes_.substr(0, ready);
  pending_bytes_.erase(0, ready);
  return emitted;
}

std::string BpeTokenizer::StreamDecoder::flush() {
  std::string rest = std::move(pending_bytes_);
  pending_bytes_.clear();
  return rest;
}

}  // namespace llm
