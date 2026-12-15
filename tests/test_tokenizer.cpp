#include <gtest/gtest.h>

#include "core/json.hpp"
#include "core/tokenizer.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace llm {
namespace {

std::vector<std::int32_t> json_to_i32_vec(const JsonValue& arr) {
  std::vector<std::int32_t> out;
  out.reserve(arr.as_array().size());
  for (const JsonValue& v : arr.as_array()) {
    out.push_back(static_cast<std::int32_t>(v.as_int()));
  }
  return out;
}

void verify_corpus(const std::string& tokenizer_json,
                   const std::string& golden_cases_json) {
  const BpeTokenizer tok = BpeTokenizer::from_file(tokenizer_json);
  EXPECT_GT(tok.vocab_size(), 0);
  EXPECT_EQ(tok.bos_id(), 1);
  EXPECT_EQ(tok.eos_id(), 2);
  EXPECT_EQ(tok.unk_id(), 0);
  EXPECT_TRUE(tok.is_special(tok.bos_id()));
  EXPECT_TRUE(tok.is_special(tok.eos_id()));

  std::ifstream ifs(golden_cases_json);
  ASSERT_TRUE(ifs.is_open()) << "Could not open " << golden_cases_json;
  std::ostringstream oss;
  oss << ifs.rdbuf();
  const JsonValue root = parse_json(oss.str());
  const auto& cases = root.at("cases").as_array();
  ASSERT_GE(cases.size(), 50u);

  for (std::size_t i = 0; i < cases.size(); ++i) {
    const JsonValue& c = cases[i];
    const std::string& text = c.at("text").as_string();
    const auto expected_bos = json_to_i32_vec(c.at("ids_with_bos"));
    const auto expected_no_bos = json_to_i32_vec(c.at("ids_no_bos"));
    const std::string& expected_dec = c.at("decoded").as_string();

    const auto actual_bos = tok.encode(text, /*add_bos=*/true);
    const auto actual_no_bos = tok.encode(text, /*add_bos=*/false);
    EXPECT_EQ(actual_bos, expected_bos)
        << "Encode (with BOS) mismatch at case " << i << " text=[" << text << "]";
    EXPECT_EQ(actual_no_bos, expected_no_bos)
        << "Encode (no BOS) mismatch at case " << i << " text=[" << text << "]";

    const std::string actual_dec = tok.decode(actual_bos, /*skip_special_tokens=*/true);
    EXPECT_EQ(actual_dec, expected_dec)
        << "Decode mismatch at case " << i << " text=[" << text << "]";

    // StreamDecoder pushed token-by-token must match batch decode exactly.
    BpeTokenizer::StreamDecoder streamer(tok, /*skip_special_tokens=*/true);
    std::string streamed;
    for (std::int32_t id : actual_bos) {
      streamed.append(streamer.push(id));
    }
    streamed.append(streamer.flush());
    EXPECT_EQ(streamed, expected_dec)
        << "StreamDecoder mismatch at case " << i << " text=[" << text << "]";
  }
}

TEST(TokenizerTest, MatchesHuggingFaceAcross55CasesOnTinyCiFixture) {
  const std::string dir =
      std::string(LLM_SOURCE_DIR) + "/tests/fixtures/tiny_tokenizer";
  verify_corpus(dir + "/tokenizer.json", dir + "/golden_cases.json");
}

TEST(TokenizerTest, StreamDecoderBuffersPartialUtf8EmojiBytes) {
  const std::string dir =
      std::string(LLM_SOURCE_DIR) + "/tests/fixtures/tiny_tokenizer";
  const BpeTokenizer tok = BpeTokenizer::from_file(dir + "/tokenizer.json");

  // "😀" is 4 UTF-8 bytes: F0 9F 98 80 (encoded as BOS + ▁ + 4 byte-fallback tokens)
  const auto ids = tok.encode("😀", /*add_bos=*/true);
  ASSERT_GE(ids.size(), 5u);

  BpeTokenizer::StreamDecoder dec(tok, /*skip_special_tokens=*/true);
  std::vector<std::string> emitted;
  for (std::int32_t id : ids) {
    const std::string piece = dec.push(id);
    if (!piece.empty()) {
      emitted.push_back(piece);
    }
  }
  const std::string tail = dec.flush();
  EXPECT_TRUE(tail.empty());
  ASSERT_EQ(emitted.size(), 1u);
  EXPECT_EQ(emitted[0], "\xF0\x9F\x98\x80");
}

TEST(TokenizerTest, MatchesRealTinyLlamaAutoTokenizerWhenPresent) {
  const std::filesystem::path model_dir =
      std::filesystem::path(LLM_SOURCE_DIR) / "models/tinyllama";
  const auto tok_path = model_dir / "tokenizer.json";
  const auto cases_path = model_dir / "tokenizer_golden_cases.json";
  if (!std::filesystem::exists(tok_path) || !std::filesystem::exists(cases_path)) {
    GTEST_SKIP() << "TinyLlama tokenizer files not present locally; skipping.";
  }
  verify_corpus(tok_path.string(), cases_path.string());
}

TEST(TokenizerTest, RejectsMissingFileAndOutOfRangeId) {
  EXPECT_THROW(BpeTokenizer::from_file("/nonexistent/tokenizer.json"),
               std::runtime_error);
  const std::string dir =
      std::string(LLM_SOURCE_DIR) + "/tests/fixtures/tiny_tokenizer";
  const BpeTokenizer tok = BpeTokenizer::from_file(dir + "/tokenizer.json");
  EXPECT_THROW(tok.id_to_piece(-1), std::out_of_range);
  EXPECT_THROW(tok.id_to_piece(tok.vocab_size()), std::out_of_range);
}

}  // namespace
}  // namespace llm
