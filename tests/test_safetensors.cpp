#include <gtest/gtest.h>

#include "core/config.hpp"
#include "core/safetensors.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace llm {
namespace {

class ScopedTempFile {
 public:
  explicit ScopedTempFile(std::string path) : path_(std::move(path)) {}
  ~ScopedTempFile() { std::remove(path_.c_str()); }

  const std::string& path() const { return path_; }

 private:
  std::string path_;
};

std::string make_temp_path(const std::string& suffix) {
  const auto dir = std::filesystem::temp_directory_path();
  return (dir / ("llm_test_safetensors_" + suffix)).string();
}

void write_raw_file(const std::string& path, const std::vector<std::uint8_t>& bytes) {
  std::ofstream ofs(path, std::ios::binary);
  ASSERT_TRUE(ofs.is_open());
  ofs.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
  ASSERT_TRUE(ofs.good());
}

void write_safetensors_file(const std::string& path,
                            const std::string& header_json,
                            const std::vector<std::uint8_t>& payload) {
  const std::uint64_t header_len = static_cast<std::uint64_t>(header_json.size());
  std::vector<std::uint8_t> bytes(8 + header_json.size() + payload.size());
  for (std::size_t i = 0; i < 8; ++i) {
    bytes[i] = static_cast<std::uint8_t>((header_len >> (8 * i)) & 0xFFu);
  }
  if (!header_json.empty()) {
    std::memcpy(bytes.data() + 8, header_json.data(), header_json.size());
  }
  if (!payload.empty()) {
    std::memcpy(bytes.data() + 8 + header_json.size(), payload.data(), payload.size());
  }
  write_raw_file(path, bytes);
}

template <typename T>
std::vector<T> read_binary_vector(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    throw std::runtime_error("Failed to open binary file: " + path);
  }
  const std::streamsize size = ifs.tellg();
  ifs.seekg(0, std::ios::beg);
  std::vector<T> data(static_cast<std::size_t>(size) / sizeof(T));
  ifs.read(reinterpret_cast<char*>(data.data()), size);
  return data;
}

TEST(SafetensorsTest, LoadsTinyLlamaFixtureAndMatchesGoldenEmbeddings) {
  const std::string base =
      std::string(LLM_SOURCE_DIR) + "/tests/fixtures/tiny_llama";
  const ModelConfig cfg = ModelConfig::from_file(base + "/config.json");
  const SafetensorsFile st = SafetensorsFile::open(base + "/model.safetensors");

  EXPECT_TRUE(st.is_open());
  EXPECT_EQ(st.num_tensors(), 21u);
  EXPECT_GT(st.file_size(), 400000u);

  const LlamaWeightViews w = st.extract_llama_weights(cfg);
  ASSERT_EQ(w.layers.size(), 2u);
  EXPECT_EQ(w.embed_tokens.shape(), (std::vector<std::int64_t>{256, 64}));
  EXPECT_EQ(w.embed_tokens.dtype(), DType::F32);
  EXPECT_TRUE(w.embed_tokens.is_read_only());
  EXPECT_EQ(w.layers[0].k_proj.shape(), (std::vector<std::int64_t>{32, 64}));
  EXPECT_EQ(w.layers[0].gate_proj.shape(), (std::vector<std::int64_t>{128, 64}));
  EXPECT_EQ(w.layers[1].down_proj.shape(), (std::vector<std::int64_t>{64, 128}));
  EXPECT_EQ(w.final_norm.shape(), (std::vector<std::int64_t>{64}));
  EXPECT_EQ(w.lm_head.shape(), (std::vector<std::int64_t>{256, 64}));
  EXPECT_NE(w.lm_head.data(), w.embed_tokens.data());

  // Cross-check mmap-loaded embedding rows bit-for-bit against PyTorch golden embed.bin
  const auto tokens =
      read_binary_vector<std::int32_t>(base + "/golden/prompt_tokens.bin");
  const auto golden_embed =
      read_binary_vector<float>(base + "/golden/layer_dumps/embed.bin");
  ASSERT_EQ(tokens.size(), 8u);
  ASSERT_EQ(golden_embed.size(), tokens.size() * static_cast<std::size_t>(cfg.hidden_size));

  const Tensor embed_f32 = st.load_as_f32("model.embed_tokens.weight");
  const float* table = embed_f32.data_as<float>();
  for (std::size_t t = 0; t < tokens.size(); ++t) {
    const std::size_t row_offset =
        static_cast<std::size_t>(tokens[t]) * static_cast<std::size_t>(cfg.hidden_size);
    for (int d = 0; d < cfg.hidden_size; ++d) {
      const float actual = table[row_offset + static_cast<std::size_t>(d)];
      const float expected =
          golden_embed[t * static_cast<std::size_t>(cfg.hidden_size) +
                       static_cast<std::size_t>(d)];
      EXPECT_FLOAT_EQ(actual, expected);
    }
  }
}

TEST(SafetensorsTest, F16AndBF16ScalarConversions) {
  // FP16 normal, zero, negative zero, subnormals, max, inf, nan
  EXPECT_FLOAT_EQ(f16_to_f32(0x0000), 0.0f);
  EXPECT_TRUE(std::signbit(f16_to_f32(0x8000)));
  EXPECT_FLOAT_EQ(f16_to_f32(0x3C00), 1.0f);
  EXPECT_FLOAT_EQ(f16_to_f32(0xC100), -2.5f);
  EXPECT_FLOAT_EQ(f16_to_f32(0x7BFF), 65504.0f);
  EXPECT_FLOAT_EQ(f16_to_f32(0x0001), std::ldexp(1.0f, -24));       // min subnormal
  EXPECT_FLOAT_EQ(f16_to_f32(0x03FF), 1023.0f * std::ldexp(1.0f, -24));  // max subnormal
  EXPECT_TRUE(std::isinf(f16_to_f32(0x7C00)) && !std::signbit(f16_to_f32(0x7C00)));
  EXPECT_TRUE(std::isinf(f16_to_f32(0xFC00)) && std::signbit(f16_to_f32(0xFC00)));
  EXPECT_TRUE(std::isnan(f16_to_f32(0x7E00)));

  // BF16 exact upper-16-bit conversions
  EXPECT_FLOAT_EQ(bf16_to_f32(0x0000), 0.0f);
  EXPECT_FLOAT_EQ(bf16_to_f32(0x3F80), 1.0f);
  EXPECT_FLOAT_EQ(bf16_to_f32(0xC020), -2.5f);
  EXPECT_FLOAT_EQ(bf16_to_f32(0x4049), 3.140625f);
  EXPECT_TRUE(std::isinf(bf16_to_f32(0x7F80)));
  EXPECT_TRUE(std::isnan(bf16_to_f32(0x7FC0)));

  // F32 -> F16 round-trip for normals, subnormals, signed zero, overflow, Inf/NaN
  EXPECT_EQ(f32_to_f16(0.0f), 0x0000u);
  EXPECT_EQ(f32_to_f16(-0.0f), 0x8000u);
  EXPECT_EQ(f32_to_f16(1.0f), 0x3C00u);
  EXPECT_EQ(f32_to_f16(-2.5f), 0xC100u);
  EXPECT_EQ(f32_to_f16(65504.0f), 0x7BFFu);
  EXPECT_EQ(f32_to_f16(1e5f), 0x7C00u);
  EXPECT_EQ(f32_to_f16(-1e5f), 0xFC00u);
  EXPECT_EQ(f32_to_f16(std::ldexp(1.0f, -24)), 0x0001u);
  EXPECT_EQ(f32_to_f16(1023.0f * std::ldexp(1.0f, -24)), 0x03FFu);
  EXPECT_EQ(f32_to_f16(1e-20f), 0x0000u);
  EXPECT_EQ(f32_to_f16(std::numeric_limits<float>::infinity()), 0x7C00u);
  EXPECT_TRUE(std::isnan(f16_to_f32(f32_to_f16(std::numeric_limits<float>::quiet_NaN()))));
}

TEST(SafetensorsTest, LoadsF16AndBF16TensorsToF32) {
  ScopedTempFile tmp(make_temp_path("dtypes.safetensors"));

  // Payload: f16 [1.0, -2.5, 0.5] (6B) + bf16 [1.0, -2.5] (4B)
  const std::uint16_t f16_vals[3] = {0x3C00, 0xC100, 0x3800};
  const std::uint16_t bf16_vals[2] = {0x3F80, 0xC020};
  std::vector<std::uint8_t> payload(sizeof(f16_vals) + sizeof(bf16_vals));
  std::memcpy(payload.data(), f16_vals, sizeof(f16_vals));
  std::memcpy(payload.data() + sizeof(f16_vals), bf16_vals, sizeof(bf16_vals));

  const std::string header = R"json({
    "__metadata__": {"format": "pt"},
    "w_f16": {"dtype": "F16", "shape": [3], "data_offsets": [0, 6]},
    "w_bf16": {"dtype": "BF16", "shape": [2], "data_offsets": [6, 10]}
  })json";
  write_safetensors_file(tmp.path(), header, payload);

  SafetensorsFile st = SafetensorsFile::open(tmp.path());
  EXPECT_EQ(st.num_tensors(), 2u);
  EXPECT_FALSE(st.contains("__metadata__"));

  Tensor t_f16 = st.load_as_f32("w_f16");
  ASSERT_EQ(t_f16.numel(), 3u);
  EXPECT_FLOAT_EQ(t_f16.data_as<float>()[0], 1.0f);
  EXPECT_FLOAT_EQ(t_f16.data_as<float>()[1], -2.5f);
  EXPECT_FLOAT_EQ(t_f16.data_as<float>()[2], 0.5f);

  float bf16_out[2] = {0.0f, 0.0f};
  st.copy_to_f32("w_bf16", bf16_out, 2);
  EXPECT_FLOAT_EQ(bf16_out[0], 1.0f);
  EXPECT_FLOAT_EQ(bf16_out[1], -2.5f);
  EXPECT_THROW(st.copy_to_f32("w_bf16", bf16_out, 3), std::invalid_argument);
}

TEST(SafetensorsTest, SupportsTiedWordEmbeddingsAndMoveSemantics) {
  ScopedTempFile tmp(make_temp_path("tied.safetensors"));

  // Minimal 1-layer Llama config: vocab=4, H=4, I=8, heads=2, kv_heads=2 (kv_dim=4)
  ModelConfig cfg;
  cfg.vocab_size = 4;
  cfg.hidden_size = 4;
  cfg.intermediate_size = 8;
  cfg.num_hidden_layers = 1;
  cfg.num_attention_heads = 2;
  cfg.num_key_value_heads = 2;
  cfg.max_position_embeddings = 8;
  cfg.tie_word_embeddings = false;

  struct Entry {
    std::string name;
    std::vector<int> shape;
    std::size_t nbytes;
  };
  const std::vector<Entry> entries = {
      {"model.embed_tokens.weight", {4, 4}, 16 * 4},
      {"model.layers.0.input_layernorm.weight", {4}, 4 * 4},
      {"model.layers.0.self_attn.q_proj.weight", {4, 4}, 16 * 4},
      {"model.layers.0.self_attn.k_proj.weight", {4, 4}, 16 * 4},
      {"model.layers.0.self_attn.v_proj.weight", {4, 4}, 16 * 4},
      {"model.layers.0.self_attn.o_proj.weight", {4, 4}, 16 * 4},
      {"model.layers.0.post_attention_layernorm.weight", {4}, 4 * 4},
      {"model.layers.0.mlp.gate_proj.weight", {8, 4}, 32 * 4},
      {"model.layers.0.mlp.up_proj.weight", {8, 4}, 32 * 4},
      {"model.layers.0.mlp.down_proj.weight", {4, 8}, 32 * 4},
      {"model.norm.weight", {4}, 4 * 4},
  };

  std::string header = "{";
  std::size_t offset = 0;
  for (std::size_t i = 0; i < entries.size(); ++i) {
    const auto& e = entries[i];
    if (i > 0) {
      header += ",";
    }
    header += "\"" + e.name + "\":{\"dtype\":\"F32\",\"shape\":[";
    for (std::size_t j = 0; j < e.shape.size(); ++j) {
      if (j > 0) {
        header += ",";
      }
      header += std::to_string(e.shape[j]);
    }
    header += "],\"data_offsets\":[" + std::to_string(offset) + "," +
              std::to_string(offset + e.nbytes) + "]}";
    offset += e.nbytes;
  }
  header += "}";

  std::vector<std::uint8_t> payload(offset, 0);
  write_safetensors_file(tmp.path(), header, payload);

  SafetensorsFile st1 = SafetensorsFile::open(tmp.path());
  SafetensorsFile st2(std::move(st1));
  EXPECT_FALSE(st1.is_open());
  EXPECT_TRUE(st2.is_open());

  EXPECT_THROW(st2.extract_llama_weights(cfg), std::runtime_error);

  cfg.tie_word_embeddings = true;
  const LlamaWeightViews w = st2.extract_llama_weights(cfg);
  EXPECT_EQ(w.lm_head.data(), w.embed_tokens.data());
}

TEST(SafetensorsTest, RejectsCorruptAndMalformedFiles) {
  EXPECT_THROW(SafetensorsFile::open("/nonexistent/model.safetensors"),
               std::runtime_error);

  // Truncated file (< 8 bytes)
  {
    ScopedTempFile tmp(make_temp_path("short.safetensors"));
    write_raw_file(tmp.path(), {1, 2, 3, 4});
    EXPECT_THROW(SafetensorsFile::open(tmp.path()), std::runtime_error);
  }

  // Header length exceeds file size
  {
    ScopedTempFile tmp(make_temp_path("bad_hdr_len.safetensors"));
    write_raw_file(tmp.path(), {0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, '{', '}'});
    EXPECT_THROW(SafetensorsFile::open(tmp.path()), std::runtime_error);
  }

  // data_offsets exceed payload size
  {
    ScopedTempFile tmp(make_temp_path("oob.safetensors"));
    const std::string header =
        R"json({"t": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}})json";
    write_safetensors_file(tmp.path(), header, std::vector<std::uint8_t>(8, 0));
    EXPECT_THROW(SafetensorsFile::open(tmp.path()), std::runtime_error);
  }

  // Byte size mismatch vs shape * dtype
  {
    ScopedTempFile tmp(make_temp_path("size_mismatch.safetensors"));
    const std::string header =
        R"json({"t": {"dtype": "F32", "shape": [4], "data_offsets": [0, 8]}})json";
    write_safetensors_file(tmp.path(), header, std::vector<std::uint8_t>(16, 0));
    EXPECT_THROW(SafetensorsFile::open(tmp.path()), std::runtime_error);
  }

  // Shape mismatch against ModelConfig
  {
    const std::string base =
        std::string(LLM_SOURCE_DIR) + "/tests/fixtures/tiny_llama";
    ModelConfig wrong_cfg = ModelConfig::from_file(base + "/config.json");
    wrong_cfg.hidden_size = 128;
    const SafetensorsFile st = SafetensorsFile::open(base + "/model.safetensors");
    EXPECT_THROW(st.extract_llama_weights(wrong_cfg), std::runtime_error);
  }
}

}  // namespace
}  // namespace llm
