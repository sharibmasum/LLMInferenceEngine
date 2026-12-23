#include <gtest/gtest.h>

#include "core/q8_loader.hpp"
#include "core/safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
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
  ~ScopedTempFile() {
    std::error_code ec;
    std::filesystem::remove(path_, ec);
  }
  const std::string& path() const { return path_; }

 private:
  std::string path_;
};

std::string make_temp_path(const std::string& name) {
  return (std::filesystem::temp_directory_path() / ("llm_q8_test_" + name)).string();
}

void write_raw_q8(const std::string& path,
                  const std::string& magic,
                  std::uint32_t version,
                  const std::string& header_json,
                  const std::vector<std::uint8_t>& payload,
                  bool align_payload = true) {
  std::ofstream ofs(path, std::ios::binary);
  ASSERT_TRUE(ofs.is_open());
  ofs.write(magic.data(), static_cast<std::streamsize>(magic.size()));
  ofs.write(reinterpret_cast<const char*>(&version), sizeof(version));
  const std::uint64_t hlen = static_cast<std::uint64_t>(header_json.size());
  ofs.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
  ofs.write(header_json.data(), static_cast<std::streamsize>(header_json.size()));
  if (align_payload) {
    const std::size_t pos = static_cast<std::size_t>(ofs.tellp());
    const std::size_t padded =
        ((pos + kQ8PayloadAlignment - 1) / kQ8PayloadAlignment) * kQ8PayloadAlignment;
    if (padded > pos) {
      std::vector<char> zeros(padded - pos, 0);
      ofs.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
    }
  }
  if (!payload.empty()) {
    ofs.write(reinterpret_cast<const char*>(payload.data()),
              static_cast<std::streamsize>(payload.size()));
  }
}

TEST(Q8LoaderTest, LoadsQuantizedTinyLlamaFixtureAndMatchesSafetensors) {
  const std::string base =
      std::string(LLM_SOURCE_DIR) + "/tests/fixtures/tiny_llama";
  const Q8File q8 = Q8File::open(base + "/model.q8");
  const SafetensorsFile st = SafetensorsFile::open(base + "/model.safetensors");

  EXPECT_TRUE(q8.is_open());
  EXPECT_EQ(q8.version(), kQ8FormatVersion);
  EXPECT_FALSE(q8.quantized_lm_head());
  EXPECT_EQ(q8.num_tensors(), 21u);
  EXPECT_LT(q8.file_size(), st.file_size() / 2u);

  const ModelConfig& cfg = q8.config();
  EXPECT_EQ(cfg.vocab_size, 256);
  EXPECT_EQ(cfg.hidden_size, 64);
  EXPECT_EQ(cfg.intermediate_size, 128);
  EXPECT_EQ(cfg.num_hidden_layers, 2);
  EXPECT_EQ(cfg.num_attention_heads, 4);
  EXPECT_EQ(cfg.num_key_value_heads, 2);

  const LlamaQ8Weights w = q8.extract_llama_weights();
  ASSERT_EQ(w.layers.size(), 2u);
  EXPECT_EQ(w.embed_tokens.dtype, Q8DType::F16);
  EXPECT_EQ(w.embed_tokens.scales, nullptr);
  EXPECT_EQ(w.final_norm.dtype, Q8DType::F16);
  EXPECT_EQ(w.lm_head.dtype, Q8DType::F16);
  EXPECT_EQ(w.layers[0].q_proj.dtype, Q8DType::Q8_0_ROW);
  EXPECT_NE(w.layers[0].q_proj.scales, nullptr);

  // Verify every single tensor payload and scale vector is 64-byte aligned in virtual memory
  for (const std::string& name : q8.tensor_names()) {
    const Q8TensorView v = q8.tensor_view(name);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(v.data) % kQ8PayloadAlignment, 0u)
        << "data misaligned for " << name;
    if (v.dtype == Q8DType::Q8_0_ROW) {
      ASSERT_NE(v.scales, nullptr) << "null scales for " << name;
      EXPECT_EQ(reinterpret_cast<std::uintptr_t>(v.scales) % kQ8PayloadAlignment, 0u)
          << "scales misaligned for " << name;
    }
  }

  // Verify round-trip dequantization error for every quantized projection matches theoretical
  // symmetric INT8 bound: |W[r,c] - W_hat[r,c]| <= 0.5 * scale[r] + eps
  for (int layer = 0; layer < cfg.num_hidden_layers; ++layer) {
    const std::string prefix = "model.layers." + std::to_string(layer) + ".";
    const std::vector<std::string> proj_names = {
        prefix + "self_attn.q_proj.weight",
        prefix + "self_attn.k_proj.weight",
        prefix + "self_attn.v_proj.weight",
        prefix + "self_attn.o_proj.weight",
        prefix + "mlp.gate_proj.weight",
        prefix + "mlp.up_proj.weight",
        prefix + "mlp.down_proj.weight",
    };

    for (const std::string& pname : proj_names) {
      const Tensor orig = st.load_as_f32(pname);
      const Tensor deq = q8.load_dequantized_f32(pname);
      const Q8TensorView view = q8.tensor_view(pname);
      ASSERT_EQ(orig.numel(), deq.numel());

      const float* ref = orig.data_as<float>();
      const float* hat = deq.data_as<float>();
      const std::size_t rows = static_cast<std::size_t>(view.rows());
      const std::size_t cols = static_cast<std::size_t>(view.cols());
      for (std::size_t r = 0; r < rows; ++r) {
        const float max_row_err = 0.5f * view.scales[r] + 1e-6f;
        for (std::size_t c = 0; c < cols; ++c) {
          const float err = std::fabs(ref[r * cols + c] - hat[r * cols + c]);
          EXPECT_LE(err, max_row_err) << pname << " [" << r << "," << c << "]";
        }
      }
    }
  }
}

TEST(Q8LoaderTest, HandlesZeroRowsCopyToF16AndMoveSemantics) {
  ScopedTempFile tmp(make_temp_path("synthetic.q8"));

  // Two-row Q8 tensor where row 0 is all zeros (scale = 1.0f) and row 1 is [-127, 0, 64, 127]
  // Plus a 4-element F32 norm tensor converted via copy_unquantized_to_f16.
  const std::string cfg_json =
      R"json({"vocab_size":4,"hidden_size":4,"intermediate_size":4,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"max_position_embeddings":16,"rms_norm_eps":1e-5,"rope_theta":10000.0,"tie_word_embeddings":true})json";

  // Build header with known 64-byte offsets after 1024-byte mark (header < 900 bytes)
  const std::size_t q_off = 1024;
  const std::size_t s_off = 1088;
  const std::size_t f_off = 1152;
  const std::string header =
      std::string(R"json({"format":"LLMQ8","version":1,"quant_scheme":"Q8_0_ROW","scale_dtype":"F32","quantized_lm_head":false,"config":)json") +
      cfg_json +
      R"json(,"tensors":{"w_q8":{"dtype":"Q8_0_ROW","shape":[2,4],"data_offset":1024,"data_bytes":8,"scale_offset":1088,"scale_bytes":8},"norm_f32":{"dtype":"F32","shape":[4],"data_offset":1152,"data_bytes":16,"scale_offset":0,"scale_bytes":0}}})json";

  const std::size_t header_end = 20 + header.size();
  ASSERT_LT(header_end, q_off);
  std::vector<std::uint8_t> buf(f_off + 64, 0u);
  const std::string magic("LLMQ8\0\0\0", 8);
  std::memcpy(buf.data(), magic.data(), 8);
  const std::uint32_t ver = 1;
  const std::uint64_t hlen = static_cast<std::uint64_t>(header.size());
  std::memcpy(buf.data() + 8, &ver, 4);
  std::memcpy(buf.data() + 12, &hlen, 8);
  std::memcpy(buf.data() + 20, header.data(), header.size());

  const std::int8_t q_vals[8] = {0, 0, 0, 0, -127, 0, 64, 127};
  const float scales[2] = {1.0f, 0.25f};
  const float norm_vals[4] = {1.0f, -2.5f, 0.5f, 4.0f};
  std::memcpy(buf.data() + q_off, q_vals, sizeof(q_vals));
  std::memcpy(buf.data() + s_off, scales, sizeof(scales));
  std::memcpy(buf.data() + f_off, norm_vals, sizeof(norm_vals));

  {
    std::ofstream ofs(tmp.path(), std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(buf.data()),
              static_cast<std::streamsize>(buf.size()));
  }

  Q8File f1 = Q8File::open(tmp.path());
  Q8File f2(std::move(f1));
  EXPECT_FALSE(f1.is_open());
  EXPECT_TRUE(f2.is_open());

  const Tensor deq = f2.load_dequantized_f32("w_q8");
  const float* d = deq.data_as<float>();
  for (int i = 0; i < 4; ++i) {
    EXPECT_FLOAT_EQ(d[i], 0.0f);
  }
  EXPECT_FLOAT_EQ(d[4], -127.0f * 0.25f);
  EXPECT_FLOAT_EQ(d[5], 0.0f);
  EXPECT_FLOAT_EQ(d[6], 64.0f * 0.25f);
  EXPECT_FLOAT_EQ(d[7], 127.0f * 0.25f);

  std::uint16_t f16_out[4] = {};
  f2.copy_unquantized_to_f16("norm_f32", f16_out, 4);
  EXPECT_FLOAT_EQ(f16_to_f32(f16_out[0]), 1.0f);
  EXPECT_FLOAT_EQ(f16_to_f32(f16_out[1]), -2.5f);
  EXPECT_FLOAT_EQ(f16_to_f32(f16_out[2]), 0.5f);
  EXPECT_FLOAT_EQ(f16_to_f32(f16_out[3]), 4.0f);
  EXPECT_THROW(f2.copy_unquantized_to_f16("w_q8", f16_out, 4), std::invalid_argument);
}

TEST(Q8LoaderTest, RejectsCorruptMisalignedAndTruncatedFiles) {
  // 1. Bad magic
  {
    ScopedTempFile tmp(make_temp_path("bad_magic.q8"));
    write_raw_q8(tmp.path(), std::string("BADMAGIC", 8), 1, "{}", {});
    EXPECT_THROW(Q8File::open(tmp.path()), std::runtime_error);
  }
  // 2. Unsupported version
  {
    ScopedTempFile tmp(make_temp_path("bad_ver.q8"));
    write_raw_q8(tmp.path(), std::string("LLMQ8\0\0\0", 8), 99, "{}", {});
    EXPECT_THROW(Q8File::open(tmp.path()), std::runtime_error);
  }
  // 3. Truncated preamble
  {
    ScopedTempFile tmp(make_temp_path("short.q8"));
    std::ofstream ofs(tmp.path(), std::ios::binary);
    ofs << "LLMQ8";
    ofs.close();
    EXPECT_THROW(Q8File::open(tmp.path()), std::runtime_error);
  }
  // 4. Unaligned data_offset (not multiple of 64)
  {
    ScopedTempFile tmp(make_temp_path("misaligned.q8"));
    const std::string header =
        R"json({"format":"LLMQ8","version":1,"scale_dtype":"F32","config":{"vocab_size":4,"hidden_size":4,"intermediate_size":4,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"max_position_embeddings":16},"tensors":{"t":{"dtype":"F32","shape":[4],"data_offset":516,"data_bytes":16,"scale_offset":0,"scale_bytes":0}}})json";
    std::vector<std::uint8_t> pad(1024, 0u);
    write_raw_q8(tmp.path(), std::string("LLMQ8\0\0\0", 8), 1, header, pad);
    EXPECT_THROW(Q8File::open(tmp.path()), std::runtime_error);
  }
  // 5. Missing file
  EXPECT_THROW(Q8File::open("/nonexistent/path/model.q8"), std::runtime_error);
}

}  // namespace
}  // namespace llm
