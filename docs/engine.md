# Engine Architecture & Implementation Notes

This is my living engineering reference for the inference engine. I update it in the same commit as every completed phase so the tensor layouts, numeric tolerances, and bugs I hit stay documented alongside the code.

---

## 1. Locked Architectural Decisions (Pre-Phase 0)

- **Target Model:** `TinyLlama-1.1B-Chat-v1.0` (`22` layers, `d=2048`, `32` Q heads, `4` KV heads, `head_dim=64`, `d_ff=5632`, `vocab=32000`, `max_seq_len=2048`).
- **CI Fixture:** Synthetic 2-layer Llama model (`d=64`, `4` Q heads, `2` KV heads, `d_ff=128`, `vocab=256`, `~150 KB`) for fast CPU-only tests in GitHub Actions.
- **RoPE Convention:** **HuggingFace half-split** pairing `(x[i], x[i + head_dim / 2])` matching `transformers.models.llama.modeling_llama.apply_rotary_pos_emb` (distinct from `llama.cpp`'s interleaved `(x[2i], x[2i + 1])` convention).
- **Attention Layout:** Native GQA (`kv_head = q_head / (n_heads / n_kv_heads)`) from Day 1.
- **KV Cache Layout:** Single pre-allocated contiguous GPU buffer of shape `[n_layers, 2, max_seq_len, n_kv_heads, head_dim]` to avoid per-token allocations and keep decode attention reads coalesced.

---

## 2. Numeric Verification Gates

| Stage | Reference | Max Abs Error Gate | Status |
| :--- | :--- | :---: | :---: |
| Individual CPU FP32 ops | PyTorch FP32 | `<= 1e-5` | Verified (`ENG-06`) |
| Full CPU FP32 forward pass | PyTorch FP32 | `<= 1e-4` | Verified on tiny fixture (`7.15e-7`, `ENG-07`) |
| Full GPU FP32 forward pass | PyTorch FP32 | `<= 1e-3` | Verified on T4 (`TinyLlama-1.1B`: `3.71e-5`, cos `1.00000000`, `ENG-10`) |
| KV-cached greedy decode (128 tok) | Phase 1 uncached | 100% token-identical | Verified on CPU (`<= 1e-5`) & T4 GPU (`TinyLlama-1.1B`: 128/128 identical, `ENG-12`) |
| GPU FP16 forward pass | Engine FP32 | `<= 5e-3` (tiny) / cos `~1.0` (22L) | Verified on T4 (tiny `< 5e-3`; `TinyLlama-1.1B`: mean err `2.52e-3`, cos `0.99999981`, 5/5 top-5, 64/64 KV parity, `ENG-16`) |
| GPU INT8 (`.q8`) GEMV | Exact dequant FP32 | `<= 1e-4` + WikiText-2 PPL | Pending (`ENG-21`/`22`) |

---

## 3. Tensor Shapes, Memory Layouts & Arena Design

- **Core abstractions (`ENG-04`):** `TensorView` provides a non-owning view (`data`, `shape`, `strides`, `DType`, `Device`, `read_only`) over either `mmap` host weights or mutable activation arenas; `Tensor` owns contiguous CPU byte buffers. A zero-dependency RFC 8259 recursive-descent JSON parser (`src/core/json.hpp/.cpp`) preserves exact `int64_t` offsets for multi-GB checkpoints.
- **Weight loader (`ENG-05`):** `SafetensorsFile` (`src/core/safetensors.hpp/.cpp`) memory-maps `.safetensors` files read-only via POSIX `mmap` (closing the FD immediately after mapping), validates header lengths and tensor byte ranges against `numel(shape) * dtype_size(dtype)`, exposes zero-copy read-only `TensorView`s for all Llama weights (`LlamaWeightViews`, handling `tie_word_embeddings`), and converts `F16`/`BF16` tensors to contiguous `F32` on load using `std::memcpy`-safe unaligned reads.
- **CPU activation arena (`ENG-07`):** `CpuActivationArena` (`src/model/llama.hpp/.cpp`) allocates a single flat `std::vector<float>` partitioned into 64-byte-aligned (`16`-float) slices: `x [T, H]`, `h [T, H]`, `q [T, H]`, `k [T, KV]`, `v [T, KV]`, `attn_out [T, H]`, `proj_out [T, H]`, `gate [T, I]`, `up [T, I]`, `scores [T]`, and `logits [T, V]`. Zero dynamic allocations occur during `LlamaModel::forward_cpu()`. Aligned `F32` weights alias directly into the `mmap` region; `F16`/`BF16` or unaligned weights materialize once into FP32 during `LlamaModel::load()`.
- **GPU weight slab & activation arena (`ENG-08`–`ENG-10`):**
  - `GpuLlamaWeights::upload_from_safetensors` packs all FP32 Llama weights into a single 256-byte-aligned `cudaMalloc` slab (converting F16/BF16 weights per tensor through a single host staging buffer, releasing host `mmap` after upload, and aliasing tied `lm_head`).
  - `GpuActivationArena` pre-allocates one 256-byte-aligned contiguous device buffer holding `d_tokens [T]`, `x [T, H]`, `h [T, H]`, `q [T, H]`, `k [T, KV]`, `v [T, KV]`, `attn_scores [T, n_heads, T]`, `attn_out [T, H]`, `proj_out [T, H]`, `gate [T, I]`, `up [T, I]`, and `logits [T, V]`—zero `cudaMalloc` calls during `forward_cuda()`.
  - **Naive Phase 1b kernel launches:** `embedding_lookup` (1D, `256` threads/block), `rmsnorm` (`seq_len` blocks × `256` threads, FP64 shared reduction), `matmul` (`16×16` 2D blocks), `rope` (1D over `T × heads × head_dim/2`, `256` threads/block, FP64 `inv_freq`), `causal_gqa_attention` (`dim3(n_heads, q_len)` × `128` threads, FP64 softmax sum reduction), `swiglu` & `residual_add` (1D, `256` threads/block).
  - **Verified on NVIDIA Tesla T4 (driver `580.82.07`, `sm_75`):** `38/38` CTest cases pass; `compute-sanitizer` reports `0` leaks, `0` errors, and `0` racecheck hazards across `test_cuda_arena`, `test_cuda_ops`, and `test_forward_cuda`. Full 22-layer `TinyLlama-1.1B-Chat-v1.0` (`"The capital of France is"`, `seq_len=6`) achieves `max_abs_err = 3.71e-5`, `mean_abs_err = 6.50e-6`, `RMSE = 8.18e-6`, cosine similarity `1.00000000`, exact top-5 logit match (`[3681, 5982, 29901, 278, 29973]`), `4196.35 MiB` GPU weights, `4.59 MiB` GPU arena, `264.41 ms` naive FP32 forward pass, and coherent 16-token greedy generation (`" Paris.\n\n2. B. The capital of Germany is Berlin.\n"`).
- **Phase 2 autoregressive runtime (`ENG-11`–`ENG-15`):**
  - `KVCache` (`src/model/kv_cache.hpp/.cpp`, `src/ops/cuda/kv_cache.cu`) allocates one contiguous FP32 slab `[n_layers, 2, max_seq_len, n_kv_heads, head_dim]` (`88 MiB` for `TinyLlama-1.1B` at `max_seq_len=2048`), keeping each layer's `[0..pos]` slice contiguous for direct consumption by `causal_gqa_attention`.
  - `LlamaModel::prefill(tokens)` resets `pos=0`, populates `K/V[0..P-1]`, and emits last-token logits; `LlamaModel::decode_step(token_id)` runs `T=1` with RoPE at `pos`, appends `K/V[pos]` via one CUDA kernel, and attends over `[0..pos]` with zero dynamic allocations.
  - `BpeTokenizer` (`src/core/tokenizer.hpp/.cpp`) implements `O(N log N)` min-heap BPE merges, SentencePiece `Metaspace(replacement="▁", prepend_scheme="first", split=False)` normalization, atomic `added_tokens`, `<0xXX>` byte-fallback UTF-8, and incremental `StreamDecoder` UTF-8 buffering (verified 55/55 exact match against `TinyLlama-1.1B` `AutoTokenizer`).
  - `Sampler` (`src/model/sampler.hpp/.cpp`) reuses a pre-allocated candidate buffer for greedy, temperature, top-k, and top-p (nucleus) sampling with `std::mt19937_64`.
  - `llm_run` (`src/cli/llm_run.cpp`) streams decoded UTF-8 tokens live to `stdout` and measures TTFT / decode `tok/s` / achieved `GB/s` using CUDA events (`GpuEventTimer`).
  - **Verified on NVIDIA Tesla T4 (driver `580.82.07`, `nvcc 13.0`, `sm_75`):** `54/54` CTest cases pass (plus `4/4` `TokenizerTest` including 55/55 exact match on real `TinyLlama-1.1B` `tokenizer.json` in `57 ms`); `compute-sanitizer` reports `0` leaks, `0` errors, and `0` racecheck hazards on `test_kv_cache_cuda`; `TinyLlama-1.1B` GPU KV-cached greedy decode matches Phase 1 uncached `128/128` tokens identically; `llm_run` streams coherent responses at **`15.99 tok/s`** median (`p95 = 16.24 tok/s`, TTFT `255.13 ms`, `66.20 GB/s` = `20.69%` of T4 peak, `4233.04 MiB` VRAM), recorded in `bench/results/t4_phase2_fp32.csv`.
- **Phase 3a FP16 path, vectorized GEMV, tiled GEMM & fused decode ops (`ENG-16`–`ENG-19`):**
  - **FP16 storage + FP32 accumulation (`ENG-16`):** `GpuLlamaWeightsF16`, `GpuActivationArenaF16` (FP16 activations + FP32 attention score scratch & FP32 output logits), and `KVCache(DType::F16)` halve weight and KV-cache VRAM (`~2.1 GB` weights for `TinyLlama-1.1B`) while keeping FP32/FP64 accumulation in RMSNorm, RoPE, Softmax, and GEMM/GEMV.
  - **Vectorized 128-bit decode GEMV (`ENG-17`):** `gemv_f32` (`float4` = `4× fp32`) and `gemv_f16` / `gemv_f16_to_f32` (`float4` = `8× fp16` / `4× half2`) coalesce 512 B/warp transactions along `K` with pure `__shfl_down_sync` FP32 reductions. Adaptive occupancy: `2 rows/warp` (`8 rows/block`, `4 warps/block`) for `N >= 1024` (reusing loaded `x` vectors across 2 output rows) and `4 warps/row` cooperative block reduction for small `N < 1024` (`k_proj`/`v_proj`), with a safe scalar fallback for odd/unaligned `K`.
  - **Tiled prefill GEMM + cuBLAS ablation (`ENG-18`):** `gemm_f32`/`gemm_f16` use a `64×64×16` shared-memory tile (`+1` padded to eliminate bank conflicts) with `4×4` register blocking per thread (`256` threads/block); `--use-cublas` enables `cublasSgemm`/`cublasGemmEx(CUBLAS_COMPUTE_32F)` strictly for ablation benchmarking.
  - **Fused decode kernels & warp-parallel GQA (`ENG-19`):**
    - `fused_residual_rmsnorm`: updates `x += residual` in-place and computes `rmsnorm(x)` in a single launch with warp-shuffle FP64 variance reduction.
    - `fused_rope_kv_append`: rotates `Q` in-place, rotates `K` directly into `K_cache[pos]`, and copies `V` directly into `V_cache[pos]` in 1 launch instead of 3 (`rope(Q)`, `rope(K)`, `kv_cache_append`).
    - `fused_swiglu`: 128-bit `float4` (`4× fp32` / `8× fp16`) vectorized `silu(gate) * up`.
    - `gqa_decode_attention`: 1 CTA (`4` warps) per Q head using online FlashDecoding-style per-warp softmax over `[0, kv_len)` in registers + 4-warp shared-memory merge, eliminating global `attn_scores` traffic completely.
    - **Launch count reduction (22-layer `TinyLlama-1.1B` decode step):** reduced from **`355` launches/token** (`16/layer × 22 + 3`) down to **`267` launches/token** (`12/layer × 22 + 3`) — **88 fewer kernel launches/token (-24.8%)**, toggleable via `--no-fusion` for ablation.
  - **Verified on NVIDIA Tesla T4 (driver `580.82.07`, `nvcc 13.0`, `sm_75`):** `68/68` CTest cases pass; `compute-sanitizer` reports `0` leaks, `0` errors, and `0` racecheck hazards across `test_fp16_parity`, `test_gemv`, `test_gemm`, and `test_fused_ops`; standalone FP16 GEMV sustains `71.9%–87.0%` of T4 peak (`230.0–278.4 GB/s`, `lm_head` `267.13 GB/s` = `83.48%`); `TinyLlama-1.1B` FP16 halves weight VRAM (`2098.18 MiB`), matches FP32 with cosine similarity `0.99999981` (5/5 top-5 match, `64/64` KV parity), and decodes at **`101.39 tok/s`** median (`p95 = 101.79 tok/s`, `209.94 GB/s` = `65.61%` peak, `6.34×` over Phase 2 FP32 and `+10.2%` faster than `--use-cublas` at `91.97 tok/s`), recorded in `bench/results/t4_phase3a_fp16.csv`.

---

## 4. Quantization Format (`.q8`) & Kernels

- **Binary layout (`ENG-20`, `scripts/quantize_int8.py` & `src/core/q8_loader.hpp/.cpp`):**
  - Self-describing little-endian `mmap`-friendly format: 8-byte magic `"LLMQ8\0\0\0"`, `uint32_t` version (`1`), `uint64_t` UTF-8 JSON header length, embedded `ModelConfig` + tensor directory (`dtype`, `shape`, `data_offset`, `data_bytes`, `scale_offset`, `scale_bytes`), zero-padded to **64-byte alignment** for every tensor payload and per-row FP32 scale vector.
  - Quantizes all 7 linear projections per layer (`q, k, v, o, gate, up, down`) using symmetric per-output-row INT8 (`scale[r] = max_c(|W[r,c]|) / 127.0f`, `1.0f` for all-zero rows; `W_q = clamp(round(W / scale), -127, 127)`), while keeping norms, embeddings, and `lm_head` in `F16` by default (with `--quantize-lm-head` and `--non-quant-dtype f32` flags for ablation).
  - Verified on `tests/fixtures/tiny_llama/model.q8` (`419.3 KiB` FP32 → `147.5 KiB` `.q8`, worst max abs err `8.66e-4`, mean RMSE `3.01e-4`, 64-byte virtual-address alignment + exact per-row error bound `<= 0.5 * scale[r]` asserted in `test_q8_loader`).
- **Custom CUDA INT8 GEMV & Prefill GEMM (`ENG-21`, `src/ops/cuda/gemv_int8.cuh/.cu` & `GpuLlamaWeightsQ8`):**
  - **Single-slab `.q8` upload (`GpuLlamaWeightsQ8`):** Packs all FP16 norms/embeddings/default `lm_head` alongside all 7 per-layer `Q8_0_ROW` linear weight matrices (`int8_t`) and their FP32 per-row scales into one 256-byte-aligned `cudaMalloc` slab (`~1.1–1.2 GB` for `TinyLlama-1.1B`), guaranteeing 16-byte alignment for vectorized `int4` loads and supporting optional quantized `lm_head` transparently.
  - **W8A16 decode GEMV (`gemv_w8a16_f16` / `gemv_w8a16_f16_to_f32`):** Issues 128-bit `int4` (`16× int8`) weight loads paired with two 128-bit `float4` (`16× fp16`) activation loads per thread, unpacks and accumulates in FP32 via `__shfl_down_sync`, and factors the per-row `scales[row]` multiply outside the inner loop to a single multiply before storing. Uses the same adaptive occupancy split as FP16 GEMV (`2 rows/warp` for `N >= 1024`, `4 warps/row` cooperative block reduction for `N < 1024`, plus a scalar fallback for odd/unaligned `K`).
  - **Optional `sm_75` `__dp4a` W8A8 decode GEMV (`--use-dp4a`):** Dynamically quantizes the single-token FP16 activation vector into pre-allocated `x_q` / `x_scale` scratch inside `GpuActivationArenaF16` (zero hot-loop allocations) and executes packed `int4` `__dp4a` integer dot products with `int32` warp reductions and a single `w_scales[row] * x_scale` rescale.
  - **Prefill W8A16 GEMM (`M > 1`):** `64×64×16` shared-memory + `4×4` register-tiled GEMM that widens `int8` weights to FP32 on load into `+1`-padded shared memory and applies `scales[n]` once on store—requiring zero dequantization weight scratchpad.
  - Wired into `LlamaModel`, `llm_forward`, and `llm_run` via `--precision int8` (with optional `--q8-path` and `--use-dp4a`), reusing all Phase 3a fused decode kernels (`fused_residual_rmsnorm_f16`, `fused_rope_kv_append_f16`, `fused_swiglu_f16`, `gqa_decode_attention_f16`). Ready for Tesla T4 `compute-sanitizer` and `ncu` verification via `scripts/verify_phase3b_gpu.sh`.
- **Perplexity & Greedy Token Agreement (`ENG-22`, `scripts/eval_ppl.py` & `llm_forward --batch-jobs`):**
  - `llm_forward` accepts a `--batch-jobs <manifest.tsv>` manifest (`<tokens.bin>\t<logits.bin>\t<last_only>`) so multi-chunk WikiText-2 sequences and multi-prompt batches reuse a single model load and GPU weight upload per precision variant.
  - `scripts/eval_ppl.py` computes exact FP64 log-sum-exp NLL and perplexity (`exp(mean_nll)`) across `pytorch_fp32`, `engine_fp32`, `engine_fp16`, `engine_int8` (`W8A16`), and `engine_int8_dp4a` (`W8A8`), alongside all-position WikiText-2 top-1 agreement and 20-prompt next-token top-1 agreement, top-5 overlap, and cosine similarity vs. Engine FP32 and PyTorch FP32.
  - Supports PRD Section 9 fallback comparisons via `engine_int8_q_lmhead` (quantized `lm_head` vs. default FP16 `lm_head`), `pytorch_int8_rowwise`, and `pytorch_int8_g128` (`group_size=128`), and is verified end-to-end on `tests/fixtures/tiny_llama/` in `tests/test_eval_ppl.py` (`0.0000` PPL delta and `100.00%` top-1 agreement between PyTorch FP32 and Engine FP32).

---

## 5. Engineering Decision Log & Gotchas

- **Phase 2 (`ENG-13`) — HuggingFace `AutoTokenizer` upgrades TinyLlama's `Prepend("▁")` normalizer to `Metaspace(prepend_scheme="first")`:** Raw `tokenizer.json` lists `Sequence([Prepend("▁"), Replace(" ", "▁")])`, which would double-prepend `▁` on leading spaces (`" Hello"` → `"▁▁Hello"`) and prepend `▁` after special tokens (`"<s>Hello"`). HuggingFace `LlamaTokenizerFast` (`AutoTokenizer`) replaces this with `Metaspace(replacement="▁", prepend_scheme="first", split=False)` so `▁` is only prepended at offset `0` when the string doesn't already start with a space. Matching this rule yields 55/55 exact token-ID parity with `AutoTokenizer`.
- **Phase 1b (`ENG-09`) — GPU FMA vs. x86 CPU non-FMA rounding over long dot products:** On Tesla T4 (`sm_75`), `nvcc` contracts `acc += x[k] * w[k]` into hardware FMA (`fma.rn.f32`, single rounding), whereas default x86 `g++` without `-mfma` rounds multiplication and addition separately. Over `K = 2048` random terms, this causes `~2–4e-5` FP32 drift between GPU and CPU `matmul`, so `test_cuda_ops.cu` uses `1e-4` for `K = 2048` while keeping `1e-5` for shorter ops.
- **Phase 0 (`ENG-02`) — Keep RoPE `inv_freq` in FP32 even for FP16/BF16 models:** Calling `model.to(dtype=torch.float16)` on a HuggingFace `LlamaForCausalLM` downcasts the non-persistent `rotary_emb.inv_freq` buffer to FP16, causing a `1 ULP` (`9.77e-4`) logit drift against `AutoModelForCausalLM.from_pretrained(..., dtype=torch.float16)` which keeps `inv_freq` in FP32. In both `scripts/make_tiny_fixture.py` and the upcoming C++/CUDA RoPE kernels, inverse frequencies stay in FP32.
- **Phase 0 (`ENG-02` / `ENG-03`) — Deterministic CI fixture & golden reference:** Checked in `tests/fixtures/tiny_llama/` (seed `42`, FP32, 21 tensors, 106,816 params, 419.3 KiB, `model.safetensors` SHA-256 `24c6f595b94be92a870ceba72ce4c46a78ff9762f7daa8b4655d50d203e752b5`) alongside its 8-token PyTorch eager-attention golden logits and 6 layer dumps under `tests/fixtures/tiny_llama/golden/` (`top-5` last-token IDs: `[11, 71, 148, 149, 166]`). All Phase 1 C++ CI parity tests run directly against these files without needing PyTorch installed in CI.
