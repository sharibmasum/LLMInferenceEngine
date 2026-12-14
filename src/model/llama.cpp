#include "model/llama.hpp"

#include "ops/cpu/ops.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace llm {

namespace {

constexpr std::size_t kAlignFloats = 16;  // 64-byte alignment (16 * sizeof(float))

std::size_t align_up(std::size_t n) {
  return ((n + kAlignFloats - 1) / kAlignFloats) * kAlignFloats;
}

void write_f32_dump(const std::string& dir,
                    const std::string& filename,
                    const float* data,
                    std::size_t count) {
  const std::filesystem::path out_dir(dir);
  std::filesystem::create_directories(out_dir);
  const std::filesystem::path full_path = out_dir / filename;
  std::ofstream ofs(full_path, std::ios::binary);
  if (!ofs.is_open()) {
    throw std::runtime_error("Failed to open layer dump for writing: " +
                             full_path.string());
  }
  ofs.write(reinterpret_cast<const char*>(data),
            static_cast<std::streamsize>(count * sizeof(float)));
  if (!ofs.good()) {
    throw std::runtime_error("Failed while writing layer dump: " +
                             full_path.string());
  }
}

}  // namespace

void CpuActivationArena::allocate(const ModelConfig& cfg, int max_seq) {
  cfg.validate();
  if (max_seq <= 0 || max_seq > cfg.max_position_embeddings) {
    throw std::invalid_argument("CpuActivationArena: invalid max_seq_len");
  }
  max_seq_len = max_seq;

  const std::size_t T = static_cast<std::size_t>(max_seq);
  const std::size_t H = static_cast<std::size_t>(cfg.hidden_size);
  const std::size_t KV = static_cast<std::size_t>(cfg.kv_dim());
  const std::size_t I = static_cast<std::size_t>(cfg.intermediate_size);
  const std::size_t V = static_cast<std::size_t>(cfg.vocab_size);

  const std::size_t off_x = 0;
  const std::size_t off_h = align_up(off_x + T * H);
  const std::size_t off_q = align_up(off_h + T * H);
  const std::size_t off_k = align_up(off_q + T * H);
  const std::size_t off_v = align_up(off_k + T * KV);
  const std::size_t off_attn = align_up(off_v + T * KV);
  const std::size_t off_proj = align_up(off_attn + T * H);
  const std::size_t off_gate = align_up(off_proj + T * H);
  const std::size_t off_up = align_up(off_gate + T * I);
  const std::size_t off_scores = align_up(off_up + T * I);
  const std::size_t off_logits = align_up(off_scores + T);
  const std::size_t total = align_up(off_logits + T * V);

  storage.assign(total, 0.0f);
  float* base = storage.data();

  x = base + off_x;
  h = base + off_h;
  q = base + off_q;
  k = base + off_k;
  v = base + off_v;
  attn_out = base + off_attn;
  proj_out = base + off_proj;
  gate = base + off_gate;
  up = base + off_up;
  scores = base + off_scores;
  logits = base + off_logits;
}

const float* LlamaModel::resolve_f32_weight(const std::string& name) {
  const TensorView view = safetensors_.tensor_view(name);
  const auto addr = reinterpret_cast<std::uintptr_t>(view.data());
  if (view.dtype() == DType::F32 && (addr % alignof(float)) == 0) {
    return view.data_as<float>();
  }
  converted_weights_.push_back(safetensors_.load_as_f32(name));
  return converted_weights_.back().data_as<float>();
}

LlamaModel LlamaModel::load(const std::string& model_dir, int max_seq_len) {
  const std::filesystem::path dir(model_dir);
  const std::filesystem::path config_path = dir / "config.json";
  const std::filesystem::path weights_path = dir / "model.safetensors";

  LlamaModel model;
  model.config_ = ModelConfig::from_file(config_path.string());
  model.safetensors_ = SafetensorsFile::open(weights_path.string());

  // Validate full Llama tensor inventory and shapes upfront.
  (void)model.safetensors_.extract_llama_weights(model.config_);

  const int n_layers = model.config_.num_hidden_layers;
  model.converted_weights_.reserve(static_cast<std::size_t>(3 + 9 * n_layers));

  model.embed_tokens_ = model.resolve_f32_weight("model.embed_tokens.weight");
  model.layers_.resize(static_cast<std::size_t>(n_layers));
  for (int i = 0; i < n_layers; ++i) {
    const std::string prefix = "model.layers." + std::to_string(i) + ".";
    auto& lw = model.layers_[static_cast<std::size_t>(i)];
    lw.input_layernorm = model.resolve_f32_weight(prefix + "input_layernorm.weight");
    lw.q_proj = model.resolve_f32_weight(prefix + "self_attn.q_proj.weight");
    lw.k_proj = model.resolve_f32_weight(prefix + "self_attn.k_proj.weight");
    lw.v_proj = model.resolve_f32_weight(prefix + "self_attn.v_proj.weight");
    lw.o_proj = model.resolve_f32_weight(prefix + "self_attn.o_proj.weight");
    lw.post_attention_layernorm =
        model.resolve_f32_weight(prefix + "post_attention_layernorm.weight");
    lw.gate_proj = model.resolve_f32_weight(prefix + "mlp.gate_proj.weight");
    lw.up_proj = model.resolve_f32_weight(prefix + "mlp.up_proj.weight");
    lw.down_proj = model.resolve_f32_weight(prefix + "mlp.down_proj.weight");
  }
  model.final_norm_ = model.resolve_f32_weight("model.norm.weight");

  if (model.safetensors_.contains("lm_head.weight")) {
    model.lm_head_ = model.resolve_f32_weight("lm_head.weight");
  } else {
    model.lm_head_ = model.embed_tokens_;
  }

  const int effective_max_seq =
      (max_seq_len > 0) ? max_seq_len : model.config_.max_position_embeddings;
  model.arena_.allocate(model.config_, effective_max_seq);

  return model;
}

const float* LlamaModel::forward_cpu(const std::vector<std::int32_t>& tokens,
                                     const ForwardOptions& opts) {
  if (tokens.empty()) {
    throw std::invalid_argument("LlamaModel::forward_cpu: tokens must not be empty");
  }
  const int T = static_cast<int>(tokens.size());
  if (T > arena_.max_seq_len) {
    throw std::invalid_argument("LlamaModel::forward_cpu: sequence length " +
                                std::to_string(T) + " exceeds max_seq_len " +
                                std::to_string(arena_.max_seq_len));
  }

  const int V = config_.vocab_size;
  const int H = config_.hidden_size;
  const int I = config_.intermediate_size;
  const int n_heads = config_.num_attention_heads;
  const int n_kv_heads = config_.num_key_value_heads;
  const int head_dim = config_.head_dim();
  const int kv_dim = config_.kv_dim();
  const std::size_t th = static_cast<std::size_t>(T) * static_cast<std::size_t>(H);
  const std::size_t ti = static_cast<std::size_t>(T) * static_cast<std::size_t>(I);
  const bool dump = !opts.dump_layers_dir.empty();

  // 1. Token embeddings: [T] -> [T, H]
  ops::cpu::embedding_lookup(tokens.data(), embed_tokens_, arena_.x, T, V, H);
  if (dump) {
    write_f32_dump(opts.dump_layers_dir, "embed.bin", arena_.x, th);
  }

  // 2. Transformer blocks
  for (int layer = 0; layer < config_.num_hidden_layers; ++layer) {
    const auto& lw = layers_[static_cast<std::size_t>(layer)];

    // Attention sub-block
    ops::cpu::rmsnorm(arena_.x, lw.input_layernorm, arena_.h, T, H, config_.rms_norm_eps);
    ops::cpu::matmul(arena_.h, lw.q_proj, arena_.q, T, H, H);
    ops::cpu::matmul(arena_.h, lw.k_proj, arena_.k, T, kv_dim, H);
    ops::cpu::matmul(arena_.h, lw.v_proj, arena_.v, T, kv_dim, H);
    ops::cpu::rope(arena_.q,
                   arena_.k,
                   T,
                   n_heads,
                   n_kv_heads,
                   head_dim,
                   /*pos_offset=*/0,
                   config_.rope_theta);
    ops::cpu::causal_gqa_attention(arena_.q,
                                   arena_.k,
                                   arena_.v,
                                   arena_.attn_out,
                                   arena_.scores,
                                   T,
                                   T,
                                   n_heads,
                                   n_kv_heads,
                                   head_dim,
                                   /*pos_offset=*/0);
    ops::cpu::matmul(arena_.attn_out, lw.o_proj, arena_.proj_out, T, H, H);
    ops::cpu::residual_add(arena_.x, arena_.proj_out, arena_.x, th);
    if (dump) {
      write_f32_dump(opts.dump_layers_dir,
                     "layer_" + std::to_string(layer) + "_post_attn.bin",
                     arena_.x,
                     th);
    }

    // SwiGLU FFN sub-block
    ops::cpu::rmsnorm(
        arena_.x, lw.post_attention_layernorm, arena_.h, T, H, config_.rms_norm_eps);
    ops::cpu::matmul(arena_.h, lw.gate_proj, arena_.gate, T, I, H);
    ops::cpu::matmul(arena_.h, lw.up_proj, arena_.up, T, I, H);
    ops::cpu::swiglu(arena_.gate, arena_.up, arena_.gate, ti);
    ops::cpu::matmul(arena_.gate, lw.down_proj, arena_.proj_out, T, H, I);
    ops::cpu::residual_add(arena_.x, arena_.proj_out, arena_.x, th);
    if (dump) {
      write_f32_dump(opts.dump_layers_dir,
                     "layer_" + std::to_string(layer) + "_out.bin",
                     arena_.x,
                     th);
    }
  }

  // 3. Final RMSNorm
  ops::cpu::rmsnorm(arena_.x, final_norm_, arena_.h, T, H, config_.rms_norm_eps);
  if (dump) {
    write_f32_dump(opts.dump_layers_dir, "final_norm.bin", arena_.h, th);
  }

  // 4. LM Head
  if (opts.last_token_only) {
    const float* last_h =
        arena_.h + static_cast<std::size_t>(T - 1) * static_cast<std::size_t>(H);
    ops::cpu::matmul(last_h, lm_head_, arena_.logits, 1, V, H);
  } else {
    ops::cpu::matmul(arena_.h, lm_head_, arena_.logits, T, V, H);
  }
  return arena_.logits;
}

}  // namespace llm
