#include <gtest/gtest.h>

#include "core/config.hpp"
#include "core/json.hpp"
#include "core/tensor.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace llm {
namespace {

TEST(TensorTest, DTypeHelpersAndParsing) {
  EXPECT_EQ(dtype_size(DType::F32), 4u);
  EXPECT_EQ(dtype_size(DType::F16), 2u);
  EXPECT_EQ(dtype_size(DType::BF16), 2u);
  EXPECT_EQ(dtype_size(DType::I8), 1u);

  EXPECT_STREQ(dtype_name(DType::F32), "F32");
  EXPECT_STREQ(dtype_name(DType::F16), "F16");
  EXPECT_STREQ(dtype_name(DType::BF16), "BF16");
  EXPECT_STREQ(dtype_name(DType::I8), "I8");

  EXPECT_EQ(parse_dtype("F32"), DType::F32);
  EXPECT_EQ(parse_dtype("F16"), DType::F16);
  EXPECT_EQ(parse_dtype("BF16"), DType::BF16);
  EXPECT_EQ(parse_dtype("I8"), DType::I8);
  EXPECT_THROW(parse_dtype("F64"), std::invalid_argument);
}

TEST(TensorTest, TensorAndTensorViewSemantics) {
  Tensor t = Tensor::from_f32({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  EXPECT_EQ(t.ndim(), 2u);
  EXPECT_EQ(t.numel(), 6u);
  EXPECT_EQ(t.nbytes(), 24u);
  EXPECT_EQ(t.strides(), (std::vector<std::int64_t>{3, 1}));
  EXPECT_EQ(t.device(), Device::CPU);

  TensorView mv = t.view();
  EXPECT_FALSE(mv.is_read_only());
  EXPECT_TRUE(mv.is_contiguous());
  EXPECT_FLOAT_EQ(mv.data_as<float>()[4], 5.0f);
  mv.mutable_data_as<float>()[4] = 42.0f;
  EXPECT_FLOAT_EQ(t.data_as<float>()[4], 42.0f);

  TensorView cv = t.const_view();
  EXPECT_TRUE(cv.is_read_only());
  EXPECT_FLOAT_EQ(cv.data_as<float>()[4], 42.0f);
  EXPECT_THROW(cv.mutable_data(), std::logic_error);

  TensorView non_contig(mv.mutable_data(), {2, 3}, {1, 2}, DType::F32, Device::CUDA);
  EXPECT_FALSE(non_contig.is_contiguous());
  EXPECT_EQ(non_contig.device(), Device::CUDA);
  EXPECT_THROW(non_contig.dim(2), std::out_of_range);
}

TEST(JsonParserTest, ParsesPrimitivesLargeIntsStringsAndNestedStructures) {
  const std::string doc = R"json({
    "str": "hello\n\t\"world\"\u0021\uD83D\uDE00",
    "large_offset": 4400000000,
    "neg_int": -127,
    "sci_float": 1e-5,
    "flag": true,
    "empty": null,
    "arr": [1, 2, {"nested": false}]
  })json";

  JsonValue root = parse_json(doc);
  ASSERT_TRUE(root.is_object());
  EXPECT_EQ(root.at("str").as_string(), "hello\n\t\"world\"!\xF0\x9F\x98\x80");
  EXPECT_EQ(root.at("large_offset").as_int(), 4400000000LL);
  EXPECT_EQ(root.at("neg_int").as_int(), -127);
  EXPECT_NEAR(root.at("sci_float").as_double(), 1e-5, 1e-12);
  EXPECT_TRUE(root.at("flag").as_bool());
  EXPECT_TRUE(root.at("empty").is_null());
  ASSERT_EQ(root.at("arr").as_array().size(), 3u);
  EXPECT_FALSE(root.at("arr").as_array()[2].at("nested").as_bool());
}

TEST(JsonParserTest, RejectsMalformedJson) {
  EXPECT_THROW(parse_json(""), std::runtime_error);
  EXPECT_THROW(parse_json("{\"a\": 1} trailing"), std::runtime_error);
  EXPECT_THROW(parse_json("{\"a\": [1, 2,]}"), std::runtime_error);
  EXPECT_THROW(parse_json("{\"unterminated\": \"abc}"), std::runtime_error);
}

TEST(ModelConfigTest, LoadsTinyLlamaFixtureFromFile) {
  const std::string path =
      std::string(LLM_SOURCE_DIR) + "/tests/fixtures/tiny_llama/config.json";
  ModelConfig cfg = ModelConfig::from_file(path);

  EXPECT_EQ(cfg.vocab_size, 256);
  EXPECT_EQ(cfg.hidden_size, 64);
  EXPECT_EQ(cfg.intermediate_size, 128);
  EXPECT_EQ(cfg.num_hidden_layers, 2);
  EXPECT_EQ(cfg.num_attention_heads, 4);
  EXPECT_EQ(cfg.num_key_value_heads, 2);
  EXPECT_EQ(cfg.max_position_embeddings, 64);
  EXPECT_FLOAT_EQ(cfg.rms_norm_eps, 1e-5f);
  EXPECT_FLOAT_EQ(cfg.rope_theta, 10000.0f);
  EXPECT_FALSE(cfg.tie_word_embeddings);

  EXPECT_EQ(cfg.head_dim(), 16);
  EXPECT_EQ(cfg.kv_group_size(), 2);
  EXPECT_EQ(cfg.kv_dim(), 32);
}

TEST(ModelConfigTest, ParsesTinyLlama1BConfig) {
  const std::string tinyllama_json = R"json({
    "architectures": ["LlamaForCausalLM"],
    "hidden_act": "silu",
    "hidden_size": 2048,
    "intermediate_size": 5632,
    "max_position_embeddings": 2048,
    "model_type": "llama",
    "num_attention_heads": 32,
    "num_hidden_layers": 22,
    "num_key_value_heads": 4,
    "rms_norm_eps": 1e-05,
    "rope_theta": 10000.0,
    "tie_word_embeddings": false,
    "vocab_size": 32000
  })json";

  ModelConfig cfg = ModelConfig::from_json_string(tinyllama_json);
  EXPECT_EQ(cfg.vocab_size, 32000);
  EXPECT_EQ(cfg.hidden_size, 2048);
  EXPECT_EQ(cfg.intermediate_size, 5632);
  EXPECT_EQ(cfg.num_hidden_layers, 22);
  EXPECT_EQ(cfg.num_attention_heads, 32);
  EXPECT_EQ(cfg.num_key_value_heads, 4);
  EXPECT_EQ(cfg.max_position_embeddings, 2048);
  EXPECT_EQ(cfg.head_dim(), 64);
  EXPECT_EQ(cfg.kv_group_size(), 8);
  EXPECT_EQ(cfg.kv_dim(), 256);
}

TEST(ModelConfigTest, AppliesOptionalDefaultsAndRopeParametersFallback) {
  const std::string minimal_json = R"json({
    "vocab_size": 32000,
    "hidden_size": 512,
    "intermediate_size": 1024,
    "num_hidden_layers": 4,
    "num_attention_heads": 8,
    "max_position_embeddings": 1024
  })json";

  ModelConfig cfg = ModelConfig::from_json_string(minimal_json);
  EXPECT_EQ(cfg.num_key_value_heads, 8);
  EXPECT_FLOAT_EQ(cfg.rms_norm_eps, 1e-5f);
  EXPECT_FLOAT_EQ(cfg.rope_theta, 10000.0f);
  EXPECT_FALSE(cfg.tie_word_embeddings);

  const std::string nested_rope_json = R"json({
    "vocab_size": 128256,
    "hidden_size": 2048,
    "intermediate_size": 8192,
    "num_hidden_layers": 16,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "max_position_embeddings": 131072,
    "rope_parameters": {"rope_theta": 500000.0},
    "tie_word_embeddings": true
  })json";
  ModelConfig llama3 = ModelConfig::from_json_string(nested_rope_json);
  EXPECT_FLOAT_EQ(llama3.rope_theta, 500000.0f);
  EXPECT_TRUE(llama3.tie_word_embeddings);
}

TEST(ModelConfigTest, RejectsMissingAndInvalidFields) {
  EXPECT_THROW(ModelConfig::from_file("/nonexistent/path/config.json"),
               std::runtime_error);

  // Missing required field (vocab_size)
  EXPECT_THROW(ModelConfig::from_json_string(R"json({
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "max_position_embeddings": 64
  })json"),
               std::runtime_error);

  // hidden_size not divisible by num_attention_heads
  EXPECT_THROW(ModelConfig::from_json_string(R"json({
    "vocab_size": 256,
    "hidden_size": 66,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 64
  })json"),
               std::invalid_argument);

  // num_attention_heads not divisible by num_key_value_heads
  EXPECT_THROW(ModelConfig::from_json_string(R"json({
    "vocab_size": 256,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 3,
    "max_position_embeddings": 64
  })json"),
               std::invalid_argument);

  // Odd head_dim (60 / 4 = 15)
  EXPECT_THROW(ModelConfig::from_json_string(R"json({
    "vocab_size": 256,
    "hidden_size": 60,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 64
  })json"),
               std::invalid_argument);

  // Non-positive rms_norm_eps
  EXPECT_THROW(ModelConfig::from_json_string(R"json({
    "vocab_size": 256,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 64,
    "rms_norm_eps": 0.0
  })json"),
               std::invalid_argument);
}

}  // namespace
}  // namespace llm
