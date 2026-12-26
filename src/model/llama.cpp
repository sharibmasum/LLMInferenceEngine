#include "model/llama.hpp"

#include "ops/cpu/ops.hpp"

#if LLM_CUDA_ENABLED
#include "ops/cuda/attention_decode.cuh"
#include "ops/cuda/cublas_ablation.cuh"
#include "ops/cuda/fused_ops.cuh"
#include "ops/cuda/gemv_int8.cuh"
#include "ops/cuda/ops.cuh"
#include "ops/cuda/ops_fp16.cuh"
#endif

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

#if LLM_CUDA_ENABLED
void dump_gpu_buffer(const ops::cuda::GpuActivationArena& arena,
                     const std::string& dir,
                     const std::string& filename,
                     const float* d_src,
                     std::size_t count) {
  std::vector<float> host_buf(count);
  arena.copy_to_host(d_src, host_buf.data(), count);
  write_f32_dump(dir, filename, host_buf.data(), count);
}

void dump_gpu_buffer_f16(const ops::cuda::GpuActivationArenaF16& arena,
                         const std::string& dir,
                         const std::string& filename,
                         const std::uint16_t* d_src,
                         std::size_t count) {
  std::vector<std::uint16_t> raw_buf(count);
  arena.copy_f16_to_host(d_src, raw_buf.data(), count);
  std::vector<float> host_buf(count);
  for (std::size_t i = 0; i < count; ++i) {
    host_buf[i] = f16_to_f32(raw_buf[i]);
  }
  write_f32_dump(dir, filename, host_buf.data(), count);
}
#endif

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

int LlamaModel::max_seq_len() const {
#if LLM_CUDA_ENABLED
  if (backend_ == Backend::CUDA) {
    return (precision_ == Precision::FP32) ? gpu_arena_.max_seq_len()
                                           : gpu_arena_f16_.max_seq_len();
  }
#endif
  return arena_.max_seq_len;
}

std::size_t LlamaModel::arena_bytes() const {
#if LLM_CUDA_ENABLED
  if (backend_ == Backend::CUDA) {
    return (precision_ == Precision::FP32) ? gpu_arena_.total_bytes()
                                           : gpu_arena_f16_.total_bytes();
  }
#endif
  return arena_.total_bytes();
}

std::size_t LlamaModel::gpu_weight_bytes() const {
#if LLM_CUDA_ENABLED
  if (backend_ == Backend::CUDA) {
    if (precision_ == Precision::INT8) {
      return gpu_weights_q8_.total_bytes();
    }
    return (precision_ == Precision::FP16) ? gpu_weights_f16_.total_bytes()
                                           : gpu_weights_.total_bytes();
  }
#endif
  return 0;
}

bool LlamaModel::lm_head_quantized() const noexcept {
#if LLM_CUDA_ENABLED
  if (backend_ == Backend::CUDA && precision_ == Precision::INT8) {
    return gpu_weights_q8_.lm_head_quantized();
  }
#endif
  return false;
}

void LlamaModel::set_use_cublas(bool enabled) {
#if LLM_CUDA_ENABLED
  ops::cuda::set_use_cublas_ablation(enabled);
#else
  if (enabled) {
    throw std::runtime_error(
        "--use-cublas requires CUDA backend; rebuild with -DENABLE_CUDA=ON");
  }
#endif
}

bool LlamaModel::use_cublas() noexcept {
#if LLM_CUDA_ENABLED
  return ops::cuda::use_cublas_ablation();
#else
  return false;
#endif
}

void LlamaModel::set_use_naive_matmul(bool enabled) {
#if LLM_CUDA_ENABLED
  ops::cuda::set_use_naive_matmul_ablation(enabled);
#else
  if (enabled) {
    throw std::runtime_error(
        "--naive-matmul requires CUDA backend; rebuild with -DENABLE_CUDA=ON");
  }
#endif
}

bool LlamaModel::use_naive_matmul() noexcept {
#if LLM_CUDA_ENABLED
  return ops::cuda::use_naive_matmul_ablation();
#else
  return false;
#endif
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

LlamaModel LlamaModel::load(const std::string& model_dir,
                            int max_seq_len,
                            Backend backend,
                            Precision precision) {
  if (backend == Backend::CPU && precision != Precision::FP32) {
    throw std::invalid_argument(
        "FP16/INT8 execution requires --backend cuda; CPU backend supports FP32 only");
  }

  LlamaModel model;
  model.backend_ = backend;
  model.precision_ = precision;

  if (precision == Precision::INT8) {
#if LLM_CUDA_ENABLED
    const std::filesystem::path input_path(model_dir);
    const std::filesystem::path q8_path =
        std::filesystem::is_regular_file(input_path) ? input_path
                                                     : (input_path / "model.q8");
    const Q8File q8 = Q8File::open(q8_path.string());
    model.config_ = q8.config();
    const int effective_max_seq =
        (max_seq_len > 0) ? max_seq_len : model.config_.max_position_embeddings;

    model.gpu_weights_q8_ = ops::cuda::GpuLlamaWeightsQ8::upload_from_q8(q8);
    model.gpu_arena_f16_.allocate(model.config_, effective_max_seq);
    model.kv_cache_.allocate(
        model.config_, effective_max_seq, Device::CUDA, DType::F16);
    model.host_logits_.assign(
        static_cast<std::size_t>(effective_max_seq) *
            static_cast<std::size_t>(model.config_.vocab_size),
        0.0f);
    return model;
#else
    throw std::runtime_error(
        "CUDA backend is disabled; rebuild with -DENABLE_CUDA=ON");
#endif
  }

  const std::filesystem::path dir(model_dir);
  const std::filesystem::path config_path = dir / "config.json";
  const std::filesystem::path weights_path = dir / "model.safetensors";

  model.config_ = ModelConfig::from_file(config_path.string());
  model.safetensors_ = SafetensorsFile::open(weights_path.string());

  const int effective_max_seq =
      (max_seq_len > 0) ? max_seq_len : model.config_.max_position_embeddings;

  if (backend == Backend::CUDA) {
#if LLM_CUDA_ENABLED
    if (precision == Precision::FP16) {
      model.gpu_weights_f16_ = ops::cuda::GpuLlamaWeightsF16::upload_from_safetensors(
          model.config_, model.safetensors_);
      model.gpu_arena_f16_.allocate(model.config_, effective_max_seq);
      model.kv_cache_.allocate(
          model.config_, effective_max_seq, Device::CUDA, DType::F16);
    } else {
      model.gpu_weights_ = ops::cuda::GpuLlamaWeights::upload_from_safetensors(
          model.config_, model.safetensors_);
      model.gpu_arena_.allocate(model.config_, effective_max_seq);
      model.kv_cache_.allocate(
          model.config_, effective_max_seq, Device::CUDA, DType::F32);
    }
    model.host_logits_.assign(
        static_cast<std::size_t>(effective_max_seq) *
            static_cast<std::size_t>(model.config_.vocab_size),
        0.0f);
    // Release host mmap once all weights reside on the GPU.
    model.safetensors_ = SafetensorsFile{};
    return model;
#else
    throw std::runtime_error(
        "CUDA backend is disabled; rebuild with -DENABLE_CUDA=ON");
#endif
  }

  // CPU backend path: validate full Llama tensor inventory and resolve FP32 pointers.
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

  model.arena_.allocate(model.config_, effective_max_seq);
  model.kv_cache_.allocate(model.config_, effective_max_seq, Device::CPU);
  return model;
}

const float* LlamaModel::forward(const std::vector<std::int32_t>& tokens,
                                 const ForwardOptions& opts) {
  if (backend_ == Backend::CUDA) {
    return forward_cuda(tokens, opts);
  }
  return forward_cpu(tokens, opts);
}

const float* LlamaModel::prefill(const std::vector<std::int32_t>& tokens) {
  if (tokens.empty()) {
    throw std::invalid_argument("LlamaModel::prefill: tokens must not be empty");
  }
  const int T = static_cast<int>(tokens.size());
  if (T > max_seq_len()) {
    throw std::invalid_argument("LlamaModel::prefill: prompt length " +
                                std::to_string(T) + " exceeds max_seq_len " +
                                std::to_string(max_seq_len()));
  }

  kv_cache_.reset();
  const float* logits =
      (backend_ == Backend::CUDA)
          ? forward_cached_cuda(tokens.data(), T, /*pos=*/0)
          : forward_cached_cpu(tokens.data(), T, /*pos=*/0);
  kv_cache_.advance(T);
  return logits;
}

const float* LlamaModel::decode_step(std::int32_t token_id) {
  const int pos = kv_cache_.pos();
  if (pos >= max_seq_len()) {
    throw std::out_of_range("LlamaModel::decode_step: KV cache full at pos " +
                            std::to_string(pos));
  }
  const float* logits =
      (backend_ == Backend::CUDA)
          ? forward_cached_cuda(&token_id, /*seq_len=*/1, pos)
          : forward_cached_cpu(&token_id, /*seq_len=*/1, pos);
  kv_cache_.advance(1);
  return logits;
}

const float* LlamaModel::forward_cpu(const std::vector<std::int32_t>& tokens,
                                     const ForwardOptions& opts) {
  if (backend_ != Backend::CPU) {
    throw std::logic_error("LlamaModel was loaded for CUDA, not CPU");
  }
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

const float* LlamaModel::forward_cuda(const std::vector<std::int32_t>& tokens,
                                      const ForwardOptions& opts) {
#if LLM_CUDA_ENABLED
  if (backend_ != Backend::CUDA) {
    throw std::logic_error("LlamaModel was loaded for CPU, not CUDA");
  }
  if (precision_ == Precision::FP16) {
    return forward_cuda_f16(tokens, opts);
  }
  if (precision_ == Precision::INT8) {
    return forward_cuda_q8(tokens, opts);
  }
  if (tokens.empty()) {
    throw std::invalid_argument("LlamaModel::forward_cuda: tokens must not be empty");
  }
  const int T = static_cast<int>(tokens.size());
  if (T > gpu_arena_.max_seq_len()) {
    throw std::invalid_argument("LlamaModel::forward_cuda: sequence length " +
                                std::to_string(T) + " exceeds max_seq_len " +
                                std::to_string(gpu_arena_.max_seq_len()));
  }

  const int V = config_.vocab_size;
  for (std::int32_t id : tokens) {
    if (id < 0 || id >= V) {
      throw std::out_of_range("LlamaModel::forward_cuda: token ID " +
                              std::to_string(id) + " out of range [0, " +
                              std::to_string(V) + ")");
    }
  }

  const int H = config_.hidden_size;
  const int I = config_.intermediate_size;
  const int n_heads = config_.num_attention_heads;
  const int n_kv_heads = config_.num_key_value_heads;
  const int head_dim = config_.head_dim();
  const int kv_dim = config_.kv_dim();
  const std::size_t th = static_cast<std::size_t>(T) * static_cast<std::size_t>(H);
  const std::size_t ti = static_cast<std::size_t>(T) * static_cast<std::size_t>(I);
  const bool dump = !opts.dump_layers_dir.empty();

  gpu_arena_.upload_tokens(tokens.data(), T);

  // 1. Token embeddings: [T] -> [T, H]
  ops::cuda::embedding_lookup(
      gpu_arena_.d_tokens, gpu_weights_.embed_tokens, gpu_arena_.x, T, V, H);
  if (dump) {
    dump_gpu_buffer(gpu_arena_, opts.dump_layers_dir, "embed.bin", gpu_arena_.x, th);
  }

  // 2. Transformer blocks
  for (int layer = 0; layer < config_.num_hidden_layers; ++layer) {
    const auto& lw = gpu_weights_.layers[static_cast<std::size_t>(layer)];

    // Attention sub-block
    ops::cuda::rmsnorm(
        gpu_arena_.x, lw.input_layernorm, gpu_arena_.h, T, H, config_.rms_norm_eps);
    ops::cuda::matmul(gpu_arena_.h, lw.q_proj, gpu_arena_.q, T, H, H);
    ops::cuda::matmul(gpu_arena_.h, lw.k_proj, gpu_arena_.k, T, kv_dim, H);
    ops::cuda::matmul(gpu_arena_.h, lw.v_proj, gpu_arena_.v, T, kv_dim, H);
    ops::cuda::rope(gpu_arena_.q,
                    gpu_arena_.k,
                    T,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    /*pos_offset=*/0,
                    config_.rope_theta);
    ops::cuda::causal_gqa_attention(gpu_arena_.q,
                                    gpu_arena_.k,
                                    gpu_arena_.v,
                                    gpu_arena_.attn_out,
                                    gpu_arena_.attn_scores,
                                    T,
                                    T,
                                    gpu_arena_.max_seq_len(),
                                    n_heads,
                                    n_kv_heads,
                                    head_dim,
                                    /*pos_offset=*/0);
    ops::cuda::matmul(gpu_arena_.attn_out, lw.o_proj, gpu_arena_.proj_out, T, H, H);
    ops::cuda::residual_add(gpu_arena_.x, gpu_arena_.proj_out, gpu_arena_.x, th);
    if (dump) {
      dump_gpu_buffer(gpu_arena_,
                      opts.dump_layers_dir,
                      "layer_" + std::to_string(layer) + "_post_attn.bin",
                      gpu_arena_.x,
                      th);
    }

    // SwiGLU FFN sub-block
    ops::cuda::rmsnorm(gpu_arena_.x,
                       lw.post_attention_layernorm,
                       gpu_arena_.h,
                       T,
                       H,
                       config_.rms_norm_eps);
    ops::cuda::matmul(gpu_arena_.h, lw.gate_proj, gpu_arena_.gate, T, I, H);
    ops::cuda::matmul(gpu_arena_.h, lw.up_proj, gpu_arena_.up, T, I, H);
    ops::cuda::swiglu(gpu_arena_.gate, gpu_arena_.up, gpu_arena_.gate, ti);
    ops::cuda::matmul(gpu_arena_.gate, lw.down_proj, gpu_arena_.proj_out, T, H, I);
    ops::cuda::residual_add(gpu_arena_.x, gpu_arena_.proj_out, gpu_arena_.x, th);
    if (dump) {
      dump_gpu_buffer(gpu_arena_,
                      opts.dump_layers_dir,
                      "layer_" + std::to_string(layer) + "_out.bin",
                      gpu_arena_.x,
                      th);
    }
  }

  // 3. Final RMSNorm
  ops::cuda::rmsnorm(
      gpu_arena_.x, gpu_weights_.final_norm, gpu_arena_.h, T, H, config_.rms_norm_eps);
  if (dump) {
    dump_gpu_buffer(
        gpu_arena_, opts.dump_layers_dir, "final_norm.bin", gpu_arena_.h, th);
  }

  // 4. LM Head
  std::size_t out_count = 0;
  if (opts.last_token_only) {
    const float* last_h =
        gpu_arena_.h + static_cast<std::size_t>(T - 1) * static_cast<std::size_t>(H);
    ops::cuda::matmul(last_h, gpu_weights_.lm_head, gpu_arena_.logits, 1, V, H);
    out_count = static_cast<std::size_t>(V);
  } else {
    ops::cuda::matmul(gpu_arena_.h, gpu_weights_.lm_head, gpu_arena_.logits, T, V, H);
    out_count = static_cast<std::size_t>(T) * static_cast<std::size_t>(V);
  }

  gpu_arena_.copy_to_host(gpu_arena_.logits, host_logits_.data(), out_count);
  return host_logits_.data();
#else
  (void)tokens;
  (void)opts;
  throw std::runtime_error(
      "CUDA backend is disabled; rebuild with -DENABLE_CUDA=ON");
#endif
}

const float* LlamaModel::forward_cached_cpu(const std::int32_t* tokens,
                                            int seq_len,
                                            int pos) {
  const int T = seq_len;
  const int kv_len = pos + T;
  const int V = config_.vocab_size;
  const int H = config_.hidden_size;
  const int I = config_.intermediate_size;
  const int n_heads = config_.num_attention_heads;
  const int n_kv_heads = config_.num_key_value_heads;
  const int head_dim = config_.head_dim();
  const int kv_dim = config_.kv_dim();
  const std::size_t th = static_cast<std::size_t>(T) * static_cast<std::size_t>(H);
  const std::size_t ti = static_cast<std::size_t>(T) * static_cast<std::size_t>(I);

  ops::cpu::embedding_lookup(tokens, embed_tokens_, arena_.x, T, V, H);

  for (int layer = 0; layer < config_.num_hidden_layers; ++layer) {
    const auto& lw = layers_[static_cast<std::size_t>(layer)];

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
                   /*pos_offset=*/pos,
                   config_.rope_theta);

    kv_cache_.append(layer, arena_.k, arena_.v, pos, T);

    ops::cpu::causal_gqa_attention(arena_.q,
                                   kv_cache_.k_layer(layer),
                                   kv_cache_.v_layer(layer),
                                   arena_.attn_out,
                                   arena_.scores,
                                   /*q_len=*/T,
                                   /*kv_len=*/kv_len,
                                   n_heads,
                                   n_kv_heads,
                                   head_dim,
                                   /*pos_offset=*/pos);
    ops::cpu::matmul(arena_.attn_out, lw.o_proj, arena_.proj_out, T, H, H);
    ops::cpu::residual_add(arena_.x, arena_.proj_out, arena_.x, th);

    ops::cpu::rmsnorm(
        arena_.x, lw.post_attention_layernorm, arena_.h, T, H, config_.rms_norm_eps);
    ops::cpu::matmul(arena_.h, lw.gate_proj, arena_.gate, T, I, H);
    ops::cpu::matmul(arena_.h, lw.up_proj, arena_.up, T, I, H);
    ops::cpu::swiglu(arena_.gate, arena_.up, arena_.gate, ti);
    ops::cpu::matmul(arena_.gate, lw.down_proj, arena_.proj_out, T, H, I);
    ops::cpu::residual_add(arena_.x, arena_.proj_out, arena_.x, th);
  }

  ops::cpu::rmsnorm(arena_.x, final_norm_, arena_.h, T, H, config_.rms_norm_eps);
  const float* last_h =
      arena_.h + static_cast<std::size_t>(T - 1) * static_cast<std::size_t>(H);
  ops::cpu::matmul(last_h, lm_head_, arena_.logits, 1, V, H);
  return arena_.logits;
}

const float* LlamaModel::forward_cached_cuda(const std::int32_t* tokens,
                                             int seq_len,
                                             int pos) {
#if LLM_CUDA_ENABLED
  if (precision_ == Precision::FP16) {
    return forward_cached_cuda_f16(tokens, seq_len, pos);
  }
  if (precision_ == Precision::INT8) {
    return forward_cached_cuda_q8(tokens, seq_len, pos);
  }
  const int T = seq_len;
  const int kv_len = pos + T;
  const int V = config_.vocab_size;
  for (int i = 0; i < T; ++i) {
    if (tokens[i] < 0 || tokens[i] >= V) {
      throw std::out_of_range("LlamaModel::forward_cached_cuda: token ID " +
                              std::to_string(tokens[i]) + " out of range [0, " +
                              std::to_string(V) + ")");
    }
  }

  const int H = config_.hidden_size;
  const int I = config_.intermediate_size;
  const int n_heads = config_.num_attention_heads;
  const int n_kv_heads = config_.num_key_value_heads;
  const int head_dim = config_.head_dim();
  const int kv_dim = config_.kv_dim();
  const std::size_t th = static_cast<std::size_t>(T) * static_cast<std::size_t>(H);
  const std::size_t ti = static_cast<std::size_t>(T) * static_cast<std::size_t>(I);

  gpu_arena_.upload_tokens(tokens, T);
  ops::cuda::embedding_lookup(
      gpu_arena_.d_tokens, gpu_weights_.embed_tokens, gpu_arena_.x, T, V, H);

  if (use_fusion_) {
    const int n_layers = config_.num_hidden_layers;
    ops::cuda::rmsnorm(gpu_arena_.x,
                       gpu_weights_.layers[0].input_layernorm,
                       gpu_arena_.h,
                       T,
                       H,
                       config_.rms_norm_eps);

    for (int layer = 0; layer < n_layers; ++layer) {
      const auto& lw = gpu_weights_.layers[static_cast<std::size_t>(layer)];

      ops::cuda::matmul(gpu_arena_.h, lw.q_proj, gpu_arena_.q, T, H, H);
      ops::cuda::matmul(gpu_arena_.h, lw.k_proj, gpu_arena_.k, T, kv_dim, H);
      ops::cuda::matmul(gpu_arena_.h, lw.v_proj, gpu_arena_.v, T, kv_dim, H);
      ops::cuda::fused_rope_kv_append_f32(gpu_arena_.q,
                                          gpu_arena_.k,
                                          gpu_arena_.v,
                                          kv_cache_.k_layer(layer),
                                          kv_cache_.v_layer(layer),
                                          T,
                                          n_heads,
                                          n_kv_heads,
                                          head_dim,
                                          /*pos_offset=*/pos,
                                          config_.rope_theta);

      if (T == 1) {
        ops::cuda::gqa_decode_attention_f32(gpu_arena_.q,
                                            kv_cache_.k_layer(layer),
                                            kv_cache_.v_layer(layer),
                                            gpu_arena_.attn_out,
                                            kv_len,
                                            n_heads,
                                            n_kv_heads,
                                            head_dim);
      } else {
        ops::cuda::causal_gqa_attention(gpu_arena_.q,
                                        kv_cache_.k_layer(layer),
                                        kv_cache_.v_layer(layer),
                                        gpu_arena_.attn_out,
                                        gpu_arena_.attn_scores,
                                        /*q_len=*/T,
                                        /*kv_len=*/kv_len,
                                        /*max_kv_stride=*/gpu_arena_.max_seq_len(),
                                        n_heads,
                                        n_kv_heads,
                                        head_dim,
                                        /*pos_offset=*/pos);
      }

      ops::cuda::matmul(gpu_arena_.attn_out, lw.o_proj, gpu_arena_.proj_out, T, H, H);
      ops::cuda::fused_residual_rmsnorm_f32(gpu_arena_.x,
                                            gpu_arena_.proj_out,
                                            lw.post_attention_layernorm,
                                            gpu_arena_.h,
                                            T,
                                            H,
                                            config_.rms_norm_eps);

      ops::cuda::matmul(gpu_arena_.h, lw.gate_proj, gpu_arena_.gate, T, I, H);
      ops::cuda::matmul(gpu_arena_.h, lw.up_proj, gpu_arena_.up, T, I, H);
      ops::cuda::fused_swiglu_f32(gpu_arena_.gate, gpu_arena_.up, gpu_arena_.gate, ti);
      ops::cuda::matmul(gpu_arena_.gate, lw.down_proj, gpu_arena_.proj_out, T, H, I);

      const float* next_norm =
          (layer + 1 < n_layers)
              ? gpu_weights_.layers[static_cast<std::size_t>(layer + 1)].input_layernorm
              : gpu_weights_.final_norm;
      ops::cuda::fused_residual_rmsnorm_f32(gpu_arena_.x,
                                            gpu_arena_.proj_out,
                                            next_norm,
                                            gpu_arena_.h,
                                            T,
                                            H,
                                            config_.rms_norm_eps);
    }
  } else {
    for (int layer = 0; layer < config_.num_hidden_layers; ++layer) {
      const auto& lw = gpu_weights_.layers[static_cast<std::size_t>(layer)];

      ops::cuda::rmsnorm(
          gpu_arena_.x, lw.input_layernorm, gpu_arena_.h, T, H, config_.rms_norm_eps);
      ops::cuda::matmul(gpu_arena_.h, lw.q_proj, gpu_arena_.q, T, H, H);
      ops::cuda::matmul(gpu_arena_.h, lw.k_proj, gpu_arena_.k, T, kv_dim, H);
      ops::cuda::matmul(gpu_arena_.h, lw.v_proj, gpu_arena_.v, T, kv_dim, H);
      ops::cuda::rope(gpu_arena_.q,
                      gpu_arena_.k,
                      T,
                      n_heads,
                      n_kv_heads,
                      head_dim,
                      /*pos_offset=*/pos,
                      config_.rope_theta);

      kv_cache_.append(layer, gpu_arena_.k, gpu_arena_.v, pos, T);

      ops::cuda::causal_gqa_attention(gpu_arena_.q,
                                      kv_cache_.k_layer(layer),
                                      kv_cache_.v_layer(layer),
                                      gpu_arena_.attn_out,
                                      gpu_arena_.attn_scores,
                                      /*q_len=*/T,
                                      /*kv_len=*/kv_len,
                                      /*max_kv_stride=*/gpu_arena_.max_seq_len(),
                                      n_heads,
                                      n_kv_heads,
                                      head_dim,
                                      /*pos_offset=*/pos);
      ops::cuda::matmul(gpu_arena_.attn_out, lw.o_proj, gpu_arena_.proj_out, T, H, H);
      ops::cuda::residual_add(gpu_arena_.x, gpu_arena_.proj_out, gpu_arena_.x, th);

      ops::cuda::rmsnorm(gpu_arena_.x,
                         lw.post_attention_layernorm,
                         gpu_arena_.h,
                         T,
                         H,
                         config_.rms_norm_eps);
      ops::cuda::matmul(gpu_arena_.h, lw.gate_proj, gpu_arena_.gate, T, I, H);
      ops::cuda::matmul(gpu_arena_.h, lw.up_proj, gpu_arena_.up, T, I, H);
      ops::cuda::swiglu(gpu_arena_.gate, gpu_arena_.up, gpu_arena_.gate, ti);
      ops::cuda::matmul(gpu_arena_.gate, lw.down_proj, gpu_arena_.proj_out, T, H, I);
      ops::cuda::residual_add(gpu_arena_.x, gpu_arena_.proj_out, gpu_arena_.x, th);
    }

    ops::cuda::rmsnorm(
        gpu_arena_.x, gpu_weights_.final_norm, gpu_arena_.h, T, H, config_.rms_norm_eps);
  }
  const float* last_h =
      gpu_arena_.h + static_cast<std::size_t>(T - 1) * static_cast<std::size_t>(H);
  ops::cuda::matmul(last_h, gpu_weights_.lm_head, gpu_arena_.logits, 1, V, H);

  gpu_arena_.copy_to_host(
      gpu_arena_.logits, host_logits_.data(), static_cast<std::size_t>(V));
  return host_logits_.data();
#else
  (void)tokens;
  (void)seq_len;
  (void)pos;
  throw std::runtime_error(
      "CUDA backend is disabled; rebuild with -DENABLE_CUDA=ON");
#endif
}

const float* LlamaModel::forward_cuda_f16(const std::vector<std::int32_t>& tokens,
                                          const ForwardOptions& opts) {
#if LLM_CUDA_ENABLED
  if (tokens.empty()) {
    throw std::invalid_argument("LlamaModel::forward_cuda_f16: tokens must not be empty");
  }
  const int T = static_cast<int>(tokens.size());
  if (T > gpu_arena_f16_.max_seq_len()) {
    throw std::invalid_argument("LlamaModel::forward_cuda_f16: sequence length " +
                                std::to_string(T) + " exceeds max_seq_len " +
                                std::to_string(gpu_arena_f16_.max_seq_len()));
  }

  const int V = config_.vocab_size;
  for (std::int32_t id : tokens) {
    if (id < 0 || id >= V) {
      throw std::out_of_range("LlamaModel::forward_cuda_f16: token ID " +
                              std::to_string(id) + " out of range [0, " +
                              std::to_string(V) + ")");
    }
  }

  const int H = config_.hidden_size;
  const int I = config_.intermediate_size;
  const int n_heads = config_.num_attention_heads;
  const int n_kv_heads = config_.num_key_value_heads;
  const int head_dim = config_.head_dim();
  const int kv_dim = config_.kv_dim();
  const std::size_t th = static_cast<std::size_t>(T) * static_cast<std::size_t>(H);
  const std::size_t ti = static_cast<std::size_t>(T) * static_cast<std::size_t>(I);
  const bool dump = !opts.dump_layers_dir.empty();

  gpu_arena_f16_.upload_tokens(tokens.data(), T);

  ops::cuda::embedding_lookup_f16(gpu_arena_f16_.d_tokens,
                                  gpu_weights_f16_.embed_tokens,
                                  gpu_arena_f16_.x,
                                  T,
                                  V,
                                  H);
  if (dump) {
    dump_gpu_buffer_f16(
        gpu_arena_f16_, opts.dump_layers_dir, "embed.bin", gpu_arena_f16_.x, th);
  }

  for (int layer = 0; layer < config_.num_hidden_layers; ++layer) {
    const auto& lw = gpu_weights_f16_.layers[static_cast<std::size_t>(layer)];

    ops::cuda::rmsnorm_f16(gpu_arena_f16_.x,
                           lw.input_layernorm,
                           gpu_arena_f16_.h,
                           T,
                           H,
                           config_.rms_norm_eps);
    ops::cuda::matmul_f16(gpu_arena_f16_.h, lw.q_proj, gpu_arena_f16_.q, T, H, H);
    ops::cuda::matmul_f16(gpu_arena_f16_.h, lw.k_proj, gpu_arena_f16_.k, T, kv_dim, H);
    ops::cuda::matmul_f16(gpu_arena_f16_.h, lw.v_proj, gpu_arena_f16_.v, T, kv_dim, H);
    ops::cuda::rope_f16(gpu_arena_f16_.q,
                        gpu_arena_f16_.k,
                        T,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        /*pos_offset=*/0,
                        config_.rope_theta);
    ops::cuda::causal_gqa_attention_f16(gpu_arena_f16_.q,
                                        gpu_arena_f16_.k,
                                        gpu_arena_f16_.v,
                                        gpu_arena_f16_.attn_out,
                                        gpu_arena_f16_.attn_scores,
                                        T,
                                        T,
                                        gpu_arena_f16_.max_seq_len(),
                                        n_heads,
                                        n_kv_heads,
                                        head_dim,
                                        /*pos_offset=*/0);
    ops::cuda::matmul_f16(
        gpu_arena_f16_.attn_out, lw.o_proj, gpu_arena_f16_.proj_out, T, H, H);
    ops::cuda::residual_add_f16(
        gpu_arena_f16_.x, gpu_arena_f16_.proj_out, gpu_arena_f16_.x, th);
    if (dump) {
      dump_gpu_buffer_f16(gpu_arena_f16_,
                          opts.dump_layers_dir,
                          "layer_" + std::to_string(layer) + "_post_attn.bin",
                          gpu_arena_f16_.x,
                          th);
    }

    ops::cuda::rmsnorm_f16(gpu_arena_f16_.x,
                           lw.post_attention_layernorm,
                           gpu_arena_f16_.h,
                           T,
                           H,
                           config_.rms_norm_eps);
    ops::cuda::matmul_f16(gpu_arena_f16_.h, lw.gate_proj, gpu_arena_f16_.gate, T, I, H);
    ops::cuda::matmul_f16(gpu_arena_f16_.h, lw.up_proj, gpu_arena_f16_.up, T, I, H);
    ops::cuda::swiglu_f16(gpu_arena_f16_.gate, gpu_arena_f16_.up, gpu_arena_f16_.gate, ti);
    ops::cuda::matmul_f16(
        gpu_arena_f16_.gate, lw.down_proj, gpu_arena_f16_.proj_out, T, H, I);
    ops::cuda::residual_add_f16(
        gpu_arena_f16_.x, gpu_arena_f16_.proj_out, gpu_arena_f16_.x, th);
    if (dump) {
      dump_gpu_buffer_f16(gpu_arena_f16_,
                          opts.dump_layers_dir,
                          "layer_" + std::to_string(layer) + "_out.bin",
                          gpu_arena_f16_.x,
                          th);
    }
  }

  ops::cuda::rmsnorm_f16(gpu_arena_f16_.x,
                         gpu_weights_f16_.final_norm,
                         gpu_arena_f16_.h,
                         T,
                         H,
                         config_.rms_norm_eps);
  if (dump) {
    dump_gpu_buffer_f16(
        gpu_arena_f16_, opts.dump_layers_dir, "final_norm.bin", gpu_arena_f16_.h, th);
  }

  std::size_t out_count = 0;
  if (opts.last_token_only) {
    const std::uint16_t* last_h =
        gpu_arena_f16_.h + static_cast<std::size_t>(T - 1) * static_cast<std::size_t>(H);
    ops::cuda::matmul_f16_to_f32(
        last_h, gpu_weights_f16_.lm_head, gpu_arena_f16_.logits, 1, V, H);
    out_count = static_cast<std::size_t>(V);
  } else {
    ops::cuda::matmul_f16_to_f32(
        gpu_arena_f16_.h, gpu_weights_f16_.lm_head, gpu_arena_f16_.logits, T, V, H);
    out_count = static_cast<std::size_t>(T) * static_cast<std::size_t>(V);
  }

  gpu_arena_f16_.copy_to_host(gpu_arena_f16_.logits, host_logits_.data(), out_count);
  return host_logits_.data();
#else
  (void)tokens;
  (void)opts;
  throw std::runtime_error(
      "CUDA backend is disabled; rebuild with -DENABLE_CUDA=ON");
#endif
}

const float* LlamaModel::forward_cached_cuda_f16(const std::int32_t* tokens,
                                                 int seq_len,
                                                 int pos) {
#if LLM_CUDA_ENABLED
  const int T = seq_len;
  const int kv_len = pos + T;
  const int V = config_.vocab_size;
  for (int i = 0; i < T; ++i) {
    if (tokens[i] < 0 || tokens[i] >= V) {
      throw std::out_of_range("LlamaModel::forward_cached_cuda_f16: token ID " +
                              std::to_string(tokens[i]) + " out of range [0, " +
                              std::to_string(V) + ")");
    }
  }

  const int H = config_.hidden_size;
  const int I = config_.intermediate_size;
  const int n_heads = config_.num_attention_heads;
  const int n_kv_heads = config_.num_key_value_heads;
  const int head_dim = config_.head_dim();
  const int kv_dim = config_.kv_dim();
  const std::size_t th = static_cast<std::size_t>(T) * static_cast<std::size_t>(H);
  const std::size_t ti = static_cast<std::size_t>(T) * static_cast<std::size_t>(I);

  gpu_arena_f16_.upload_tokens(tokens, T);
  ops::cuda::embedding_lookup_f16(gpu_arena_f16_.d_tokens,
                                  gpu_weights_f16_.embed_tokens,
                                  gpu_arena_f16_.x,
                                  T,
                                  V,
                                  H);

  if (use_fusion_) {
    const int n_layers = config_.num_hidden_layers;
    ops::cuda::rmsnorm_f16(gpu_arena_f16_.x,
                           gpu_weights_f16_.layers[0].input_layernorm,
                           gpu_arena_f16_.h,
                           T,
                           H,
                           config_.rms_norm_eps);

    for (int layer = 0; layer < n_layers; ++layer) {
      const auto& lw = gpu_weights_f16_.layers[static_cast<std::size_t>(layer)];

      ops::cuda::matmul_f16(gpu_arena_f16_.h, lw.q_proj, gpu_arena_f16_.q, T, H, H);
      ops::cuda::matmul_f16(gpu_arena_f16_.h, lw.k_proj, gpu_arena_f16_.k, T, kv_dim, H);
      ops::cuda::matmul_f16(gpu_arena_f16_.h, lw.v_proj, gpu_arena_f16_.v, T, kv_dim, H);
      ops::cuda::fused_rope_kv_append_f16(gpu_arena_f16_.q,
                                          gpu_arena_f16_.k,
                                          gpu_arena_f16_.v,
                                          kv_cache_.k_layer_f16(layer),
                                          kv_cache_.v_layer_f16(layer),
                                          T,
                                          n_heads,
                                          n_kv_heads,
                                          head_dim,
                                          /*pos_offset=*/pos,
                                          config_.rope_theta);

      if (T == 1) {
        ops::cuda::gqa_decode_attention_f16(gpu_arena_f16_.q,
                                            kv_cache_.k_layer_f16(layer),
                                            kv_cache_.v_layer_f16(layer),
                                            gpu_arena_f16_.attn_out,
                                            kv_len,
                                            n_heads,
                                            n_kv_heads,
                                            head_dim);
      } else {
        ops::cuda::causal_gqa_attention_f16(gpu_arena_f16_.q,
                                            kv_cache_.k_layer_f16(layer),
                                            kv_cache_.v_layer_f16(layer),
                                            gpu_arena_f16_.attn_out,
                                            gpu_arena_f16_.attn_scores,
                                            /*q_len=*/T,
                                            /*kv_len=*/kv_len,
                                            /*max_kv_stride=*/gpu_arena_f16_.max_seq_len(),
                                            n_heads,
                                            n_kv_heads,
                                            head_dim,
                                            /*pos_offset=*/pos);
      }

      ops::cuda::matmul_f16(
          gpu_arena_f16_.attn_out, lw.o_proj, gpu_arena_f16_.proj_out, T, H, H);
      ops::cuda::fused_residual_rmsnorm_f16(gpu_arena_f16_.x,
                                            gpu_arena_f16_.proj_out,
                                            lw.post_attention_layernorm,
                                            gpu_arena_f16_.h,
                                            T,
                                            H,
                                            config_.rms_norm_eps);

      ops::cuda::matmul_f16(gpu_arena_f16_.h, lw.gate_proj, gpu_arena_f16_.gate, T, I, H);
      ops::cuda::matmul_f16(gpu_arena_f16_.h, lw.up_proj, gpu_arena_f16_.up, T, I, H);
      ops::cuda::fused_swiglu_f16(
          gpu_arena_f16_.gate, gpu_arena_f16_.up, gpu_arena_f16_.gate, ti);
      ops::cuda::matmul_f16(
          gpu_arena_f16_.gate, lw.down_proj, gpu_arena_f16_.proj_out, T, H, I);

      const std::uint16_t* next_norm =
          (layer + 1 < n_layers)
              ? gpu_weights_f16_.layers[static_cast<std::size_t>(layer + 1)]
                    .input_layernorm
              : gpu_weights_f16_.final_norm;
      ops::cuda::fused_residual_rmsnorm_f16(gpu_arena_f16_.x,
                                            gpu_arena_f16_.proj_out,
                                            next_norm,
                                            gpu_arena_f16_.h,
                                            T,
                                            H,
                                            config_.rms_norm_eps);
    }
  } else {
    for (int layer = 0; layer < config_.num_hidden_layers; ++layer) {
      const auto& lw = gpu_weights_f16_.layers[static_cast<std::size_t>(layer)];

      ops::cuda::rmsnorm_f16(gpu_arena_f16_.x,
                             lw.input_layernorm,
                             gpu_arena_f16_.h,
                             T,
                             H,
                             config_.rms_norm_eps);
      ops::cuda::matmul_f16(gpu_arena_f16_.h, lw.q_proj, gpu_arena_f16_.q, T, H, H);
      ops::cuda::matmul_f16(gpu_arena_f16_.h, lw.k_proj, gpu_arena_f16_.k, T, kv_dim, H);
      ops::cuda::matmul_f16(gpu_arena_f16_.h, lw.v_proj, gpu_arena_f16_.v, T, kv_dim, H);
      ops::cuda::rope_f16(gpu_arena_f16_.q,
                          gpu_arena_f16_.k,
                          T,
                          n_heads,
                          n_kv_heads,
                          head_dim,
                          /*pos_offset=*/pos,
                          config_.rope_theta);

      kv_cache_.append_f16(layer, gpu_arena_f16_.k, gpu_arena_f16_.v, pos, T);

      ops::cuda::causal_gqa_attention_f16(gpu_arena_f16_.q,
                                          kv_cache_.k_layer_f16(layer),
                                          kv_cache_.v_layer_f16(layer),
                                          gpu_arena_f16_.attn_out,
                                          gpu_arena_f16_.attn_scores,
                                          /*q_len=*/T,
                                          /*kv_len=*/kv_len,
                                          /*max_kv_stride=*/gpu_arena_f16_.max_seq_len(),
                                          n_heads,
                                          n_kv_heads,
                                          head_dim,
                                          /*pos_offset=*/pos);
      ops::cuda::matmul_f16(
          gpu_arena_f16_.attn_out, lw.o_proj, gpu_arena_f16_.proj_out, T, H, H);
      ops::cuda::residual_add_f16(
          gpu_arena_f16_.x, gpu_arena_f16_.proj_out, gpu_arena_f16_.x, th);

      ops::cuda::rmsnorm_f16(gpu_arena_f16_.x,
                             lw.post_attention_layernorm,
                             gpu_arena_f16_.h,
                             T,
                             H,
                             config_.rms_norm_eps);
      ops::cuda::matmul_f16(gpu_arena_f16_.h, lw.gate_proj, gpu_arena_f16_.gate, T, I, H);
      ops::cuda::matmul_f16(gpu_arena_f16_.h, lw.up_proj, gpu_arena_f16_.up, T, I, H);
      ops::cuda::swiglu_f16(
          gpu_arena_f16_.gate, gpu_arena_f16_.up, gpu_arena_f16_.gate, ti);
      ops::cuda::matmul_f16(
          gpu_arena_f16_.gate, lw.down_proj, gpu_arena_f16_.proj_out, T, H, I);
      ops::cuda::residual_add_f16(
          gpu_arena_f16_.x, gpu_arena_f16_.proj_out, gpu_arena_f16_.x, th);
    }

    ops::cuda::rmsnorm_f16(gpu_arena_f16_.x,
                           gpu_weights_f16_.final_norm,
                           gpu_arena_f16_.h,
                           T,
                           H,
                           config_.rms_norm_eps);
  }
  const std::uint16_t* last_h =
      gpu_arena_f16_.h + static_cast<std::size_t>(T - 1) * static_cast<std::size_t>(H);
  ops::cuda::matmul_f16_to_f32(
      last_h, gpu_weights_f16_.lm_head, gpu_arena_f16_.logits, 1, V, H);

  gpu_arena_f16_.copy_to_host(
      gpu_arena_f16_.logits, host_logits_.data(), static_cast<std::size_t>(V));
  return host_logits_.data();
#else
  (void)tokens;
  (void)seq_len;
  (void)pos;
  throw std::runtime_error(
      "CUDA backend is disabled; rebuild with -DENABLE_CUDA=ON");
#endif
}

const float* LlamaModel::forward_cuda_q8(const std::vector<std::int32_t>& tokens,
                                         const ForwardOptions& opts) {
#if LLM_CUDA_ENABLED
  if (tokens.empty()) {
    throw std::invalid_argument("LlamaModel::forward_cuda_q8: tokens must not be empty");
  }
  const int T = static_cast<int>(tokens.size());
  if (T > gpu_arena_f16_.max_seq_len()) {
    throw std::invalid_argument("LlamaModel::forward_cuda_q8: sequence length " +
                                std::to_string(T) + " exceeds max_seq_len " +
                                std::to_string(gpu_arena_f16_.max_seq_len()));
  }

  const int V = config_.vocab_size;
  for (std::int32_t id : tokens) {
    if (id < 0 || id >= V) {
      throw std::out_of_range("LlamaModel::forward_cuda_q8: token ID " +
                              std::to_string(id) + " out of range [0, " +
                              std::to_string(V) + ")");
    }
  }

  const int H = config_.hidden_size;
  const int I = config_.intermediate_size;
  const int n_heads = config_.num_attention_heads;
  const int n_kv_heads = config_.num_key_value_heads;
  const int head_dim = config_.head_dim();
  const int kv_dim = config_.kv_dim();
  const std::size_t th = static_cast<std::size_t>(T) * static_cast<std::size_t>(H);
  const std::size_t ti = static_cast<std::size_t>(T) * static_cast<std::size_t>(I);
  const bool dump = !opts.dump_layers_dir.empty();

  auto linear_q8 = [&](const std::uint16_t* x_in,
                       const ops::cuda::GpuQ8LinearWeight& w,
                       std::uint16_t* y_out,
                       int M,
                       int N,
                       int K) {
    ops::cuda::matmul_w8a16_f16(x_in,
                                w.data,
                                w.scales,
                                y_out,
                                M,
                                N,
                                K,
                                use_dp4a_,
                                gpu_arena_f16_.x_q,
                                gpu_arena_f16_.x_scale);
  };

  gpu_arena_f16_.upload_tokens(tokens.data(), T);

  ops::cuda::embedding_lookup_f16(gpu_arena_f16_.d_tokens,
                                  gpu_weights_q8_.embed_tokens,
                                  gpu_arena_f16_.x,
                                  T,
                                  V,
                                  H);
  if (dump) {
    dump_gpu_buffer_f16(
        gpu_arena_f16_, opts.dump_layers_dir, "embed.bin", gpu_arena_f16_.x, th);
  }

  for (int layer = 0; layer < config_.num_hidden_layers; ++layer) {
    const auto& lw = gpu_weights_q8_.layers[static_cast<std::size_t>(layer)];

    ops::cuda::rmsnorm_f16(gpu_arena_f16_.x,
                           lw.input_layernorm,
                           gpu_arena_f16_.h,
                           T,
                           H,
                           config_.rms_norm_eps);
    linear_q8(gpu_arena_f16_.h, lw.q_proj, gpu_arena_f16_.q, T, H, H);
    linear_q8(gpu_arena_f16_.h, lw.k_proj, gpu_arena_f16_.k, T, kv_dim, H);
    linear_q8(gpu_arena_f16_.h, lw.v_proj, gpu_arena_f16_.v, T, kv_dim, H);
    ops::cuda::rope_f16(gpu_arena_f16_.q,
                        gpu_arena_f16_.k,
                        T,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        /*pos_offset=*/0,
                        config_.rope_theta);
    ops::cuda::causal_gqa_attention_f16(gpu_arena_f16_.q,
                                        gpu_arena_f16_.k,
                                        gpu_arena_f16_.v,
                                        gpu_arena_f16_.attn_out,
                                        gpu_arena_f16_.attn_scores,
                                        T,
                                        T,
                                        gpu_arena_f16_.max_seq_len(),
                                        n_heads,
                                        n_kv_heads,
                                        head_dim,
                                        /*pos_offset=*/0);
    linear_q8(gpu_arena_f16_.attn_out, lw.o_proj, gpu_arena_f16_.proj_out, T, H, H);
    ops::cuda::residual_add_f16(
        gpu_arena_f16_.x, gpu_arena_f16_.proj_out, gpu_arena_f16_.x, th);
    if (dump) {
      dump_gpu_buffer_f16(gpu_arena_f16_,
                          opts.dump_layers_dir,
                          "layer_" + std::to_string(layer) + "_post_attn.bin",
                          gpu_arena_f16_.x,
                          th);
    }

    ops::cuda::rmsnorm_f16(gpu_arena_f16_.x,
                           lw.post_attention_layernorm,
                           gpu_arena_f16_.h,
                           T,
                           H,
                           config_.rms_norm_eps);
    linear_q8(gpu_arena_f16_.h, lw.gate_proj, gpu_arena_f16_.gate, T, I, H);
    linear_q8(gpu_arena_f16_.h, lw.up_proj, gpu_arena_f16_.up, T, I, H);
    ops::cuda::swiglu_f16(gpu_arena_f16_.gate, gpu_arena_f16_.up, gpu_arena_f16_.gate, ti);
    linear_q8(gpu_arena_f16_.gate, lw.down_proj, gpu_arena_f16_.proj_out, T, H, I);
    ops::cuda::residual_add_f16(
        gpu_arena_f16_.x, gpu_arena_f16_.proj_out, gpu_arena_f16_.x, th);
    if (dump) {
      dump_gpu_buffer_f16(gpu_arena_f16_,
                          opts.dump_layers_dir,
                          "layer_" + std::to_string(layer) + "_out.bin",
                          gpu_arena_f16_.x,
                          th);
    }
  }

  ops::cuda::rmsnorm_f16(gpu_arena_f16_.x,
                         gpu_weights_q8_.final_norm,
                         gpu_arena_f16_.h,
                         T,
                         H,
                         config_.rms_norm_eps);
  if (dump) {
    dump_gpu_buffer_f16(
        gpu_arena_f16_, opts.dump_layers_dir, "final_norm.bin", gpu_arena_f16_.h, th);
  }

  const int lm_rows = opts.last_token_only ? 1 : T;
  const std::uint16_t* lm_in =
      opts.last_token_only
          ? (gpu_arena_f16_.h + static_cast<std::size_t>(T - 1) * static_cast<std::size_t>(H))
          : gpu_arena_f16_.h;
  if (gpu_weights_q8_.lm_head_quantized()) {
    ops::cuda::matmul_w8a16_f16_to_f32(lm_in,
                                       gpu_weights_q8_.lm_head_q8.data,
                                       gpu_weights_q8_.lm_head_q8.scales,
                                       gpu_arena_f16_.logits,
                                       lm_rows,
                                       V,
                                       H,
                                       use_dp4a_,
                                       gpu_arena_f16_.x_q,
                                       gpu_arena_f16_.x_scale);
  } else {
    ops::cuda::matmul_f16_to_f32(
        lm_in, gpu_weights_q8_.lm_head_f16, gpu_arena_f16_.logits, lm_rows, V, H);
  }

  const std::size_t out_count =
      static_cast<std::size_t>(lm_rows) * static_cast<std::size_t>(V);
  gpu_arena_f16_.copy_to_host(gpu_arena_f16_.logits, host_logits_.data(), out_count);
  return host_logits_.data();
#else
  (void)tokens;
  (void)opts;
  throw std::runtime_error(
      "CUDA backend is disabled; rebuild with -DENABLE_CUDA=ON");
#endif
}

const float* LlamaModel::forward_cached_cuda_q8(const std::int32_t* tokens,
                                                int seq_len,
                                                int pos) {
#if LLM_CUDA_ENABLED
  const int T = seq_len;
  const int kv_len = pos + T;
  const int V = config_.vocab_size;
  for (int i = 0; i < T; ++i) {
    if (tokens[i] < 0 || tokens[i] >= V) {
      throw std::out_of_range("LlamaModel::forward_cached_cuda_q8: token ID " +
                              std::to_string(tokens[i]) + " out of range [0, " +
                              std::to_string(V) + ")");
    }
  }

  const int H = config_.hidden_size;
  const int I = config_.intermediate_size;
  const int n_heads = config_.num_attention_heads;
  const int n_kv_heads = config_.num_key_value_heads;
  const int head_dim = config_.head_dim();
  const int kv_dim = config_.kv_dim();
  const std::size_t th = static_cast<std::size_t>(T) * static_cast<std::size_t>(H);
  const std::size_t ti = static_cast<std::size_t>(T) * static_cast<std::size_t>(I);

  auto linear_q8 = [&](const std::uint16_t* x_in,
                       const ops::cuda::GpuQ8LinearWeight& w,
                       std::uint16_t* y_out,
                       int M,
                       int N,
                       int K) {
    ops::cuda::matmul_w8a16_f16(x_in,
                                w.data,
                                w.scales,
                                y_out,
                                M,
                                N,
                                K,
                                use_dp4a_,
                                gpu_arena_f16_.x_q,
                                gpu_arena_f16_.x_scale);
  };

  gpu_arena_f16_.upload_tokens(tokens, T);
  ops::cuda::embedding_lookup_f16(gpu_arena_f16_.d_tokens,
                                  gpu_weights_q8_.embed_tokens,
                                  gpu_arena_f16_.x,
                                  T,
                                  V,
                                  H);

  if (use_fusion_) {
    const int n_layers = config_.num_hidden_layers;
    ops::cuda::rmsnorm_f16(gpu_arena_f16_.x,
                           gpu_weights_q8_.layers[0].input_layernorm,
                           gpu_arena_f16_.h,
                           T,
                           H,
                           config_.rms_norm_eps);

    for (int layer = 0; layer < n_layers; ++layer) {
      const auto& lw = gpu_weights_q8_.layers[static_cast<std::size_t>(layer)];

      linear_q8(gpu_arena_f16_.h, lw.q_proj, gpu_arena_f16_.q, T, H, H);
      linear_q8(gpu_arena_f16_.h, lw.k_proj, gpu_arena_f16_.k, T, kv_dim, H);
      linear_q8(gpu_arena_f16_.h, lw.v_proj, gpu_arena_f16_.v, T, kv_dim, H);
      ops::cuda::fused_rope_kv_append_f16(gpu_arena_f16_.q,
                                          gpu_arena_f16_.k,
                                          gpu_arena_f16_.v,
                                          kv_cache_.k_layer_f16(layer),
                                          kv_cache_.v_layer_f16(layer),
                                          T,
                                          n_heads,
                                          n_kv_heads,
                                          head_dim,
                                          /*pos_offset=*/pos,
                                          config_.rope_theta);

      if (T == 1) {
        ops::cuda::gqa_decode_attention_f16(gpu_arena_f16_.q,
                                            kv_cache_.k_layer_f16(layer),
                                            kv_cache_.v_layer_f16(layer),
                                            gpu_arena_f16_.attn_out,
                                            kv_len,
                                            n_heads,
                                            n_kv_heads,
                                            head_dim);
      } else {
        ops::cuda::causal_gqa_attention_f16(gpu_arena_f16_.q,
                                            kv_cache_.k_layer_f16(layer),
                                            kv_cache_.v_layer_f16(layer),
                                            gpu_arena_f16_.attn_out,
                                            gpu_arena_f16_.attn_scores,
                                            /*q_len=*/T,
                                            /*kv_len=*/kv_len,
                                            /*max_kv_stride=*/gpu_arena_f16_.max_seq_len(),
                                            n_heads,
                                            n_kv_heads,
                                            head_dim,
                                            /*pos_offset=*/pos);
      }

      linear_q8(gpu_arena_f16_.attn_out, lw.o_proj, gpu_arena_f16_.proj_out, T, H, H);
      ops::cuda::fused_residual_rmsnorm_f16(gpu_arena_f16_.x,
                                            gpu_arena_f16_.proj_out,
                                            lw.post_attention_layernorm,
                                            gpu_arena_f16_.h,
                                            T,
                                            H,
                                            config_.rms_norm_eps);

      linear_q8(gpu_arena_f16_.h, lw.gate_proj, gpu_arena_f16_.gate, T, I, H);
      linear_q8(gpu_arena_f16_.h, lw.up_proj, gpu_arena_f16_.up, T, I, H);
      ops::cuda::fused_swiglu_f16(
          gpu_arena_f16_.gate, gpu_arena_f16_.up, gpu_arena_f16_.gate, ti);
      linear_q8(gpu_arena_f16_.gate, lw.down_proj, gpu_arena_f16_.proj_out, T, H, I);

      const std::uint16_t* next_norm =
          (layer + 1 < n_layers)
              ? gpu_weights_q8_.layers[static_cast<std::size_t>(layer + 1)]
                    .input_layernorm
              : gpu_weights_q8_.final_norm;
      ops::cuda::fused_residual_rmsnorm_f16(gpu_arena_f16_.x,
                                            gpu_arena_f16_.proj_out,
                                            next_norm,
                                            gpu_arena_f16_.h,
                                            T,
                                            H,
                                            config_.rms_norm_eps);
    }
  } else {
    for (int layer = 0; layer < config_.num_hidden_layers; ++layer) {
      const auto& lw = gpu_weights_q8_.layers[static_cast<std::size_t>(layer)];

      ops::cuda::rmsnorm_f16(gpu_arena_f16_.x,
                             lw.input_layernorm,
                             gpu_arena_f16_.h,
                             T,
                             H,
                             config_.rms_norm_eps);
      linear_q8(gpu_arena_f16_.h, lw.q_proj, gpu_arena_f16_.q, T, H, H);
      linear_q8(gpu_arena_f16_.h, lw.k_proj, gpu_arena_f16_.k, T, kv_dim, H);
      linear_q8(gpu_arena_f16_.h, lw.v_proj, gpu_arena_f16_.v, T, kv_dim, H);
      ops::cuda::rope_f16(gpu_arena_f16_.q,
                          gpu_arena_f16_.k,
                          T,
                          n_heads,
                          n_kv_heads,
                          head_dim,
                          /*pos_offset=*/pos,
                          config_.rope_theta);

      kv_cache_.append_f16(layer, gpu_arena_f16_.k, gpu_arena_f16_.v, pos, T);

      ops::cuda::causal_gqa_attention_f16(gpu_arena_f16_.q,
                                          kv_cache_.k_layer_f16(layer),
                                          kv_cache_.v_layer_f16(layer),
                                          gpu_arena_f16_.attn_out,
                                          gpu_arena_f16_.attn_scores,
                                          /*q_len=*/T,
                                          /*kv_len=*/kv_len,
                                          /*max_kv_stride=*/gpu_arena_f16_.max_seq_len(),
                                          n_heads,
                                          n_kv_heads,
                                          head_dim,
                                          /*pos_offset=*/pos);
      linear_q8(gpu_arena_f16_.attn_out, lw.o_proj, gpu_arena_f16_.proj_out, T, H, H);
      ops::cuda::residual_add_f16(
          gpu_arena_f16_.x, gpu_arena_f16_.proj_out, gpu_arena_f16_.x, th);

      ops::cuda::rmsnorm_f16(gpu_arena_f16_.x,
                             lw.post_attention_layernorm,
                             gpu_arena_f16_.h,
                             T,
                             H,
                             config_.rms_norm_eps);
      linear_q8(gpu_arena_f16_.h, lw.gate_proj, gpu_arena_f16_.gate, T, I, H);
      linear_q8(gpu_arena_f16_.h, lw.up_proj, gpu_arena_f16_.up, T, I, H);
      ops::cuda::swiglu_f16(
          gpu_arena_f16_.gate, gpu_arena_f16_.up, gpu_arena_f16_.gate, ti);
      linear_q8(gpu_arena_f16_.gate, lw.down_proj, gpu_arena_f16_.proj_out, T, H, I);
      ops::cuda::residual_add_f16(
          gpu_arena_f16_.x, gpu_arena_f16_.proj_out, gpu_arena_f16_.x, th);
    }

    ops::cuda::rmsnorm_f16(gpu_arena_f16_.x,
                           gpu_weights_q8_.final_norm,
                           gpu_arena_f16_.h,
                           T,
                           H,
                           config_.rms_norm_eps);
  }

  const std::uint16_t* last_h =
      gpu_arena_f16_.h + static_cast<std::size_t>(T - 1) * static_cast<std::size_t>(H);
  if (gpu_weights_q8_.lm_head_quantized()) {
    ops::cuda::matmul_w8a16_f16_to_f32(last_h,
                                       gpu_weights_q8_.lm_head_q8.data,
                                       gpu_weights_q8_.lm_head_q8.scales,
                                       gpu_arena_f16_.logits,
                                       1,
                                       V,
                                       H,
                                       use_dp4a_,
                                       gpu_arena_f16_.x_q,
                                       gpu_arena_f16_.x_scale);
  } else {
    ops::cuda::matmul_f16_to_f32(
        last_h, gpu_weights_q8_.lm_head_f16, gpu_arena_f16_.logits, 1, V, H);
  }

  gpu_arena_f16_.copy_to_host(
      gpu_arena_f16_.logits, host_logits_.data(), static_cast<std::size_t>(V));
  return host_logits_.data();
#else
  (void)tokens;
  (void)seq_len;
  (void)pos;
  throw std::runtime_error(
      "CUDA backend is disabled; rebuild with -DENABLE_CUDA=ON");
#endif
}

}  // namespace llm
