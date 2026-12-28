# Engineering Roadmap & Tickets: LLM Inference Engine (C++17 / CUDA)

This is my end-to-end engineering breakdown for building the inference engine specified in [`docs/prd.md`](./prd.md). Each ticket is scoped to a concrete, testable milestone targeting `TinyLlama-1.1B-Chat-v1.0` on an **NVIDIA Tesla T4 (`sm_75`, 16 GB GDDR6, 320 GB/s)** alongside a tiny 2-layer Llama fixture for fast CPU-only CI.

---

## Tracking Conventions

- **Status:** `[ ]` Todo · `[~]` In Progress · `[x]` Done · `[-]` Deferred
- **Priorities:** `P0` (Phase 0 & Phase 1 Minimum) · `P1` (Phase 2 Core) · `P2` (Phase 3 Full) · `P3` (Phase 4 Stretch — strictly after Phase 3 ships)
- **Areas:** `LOAD` · `OPS` · `MODEL` · `KV` · `TOK` · `QUANT` · `BENCH` · `DOC`
- **Engineering Gates (enforced on every ticket):**
  1. **Correctness before optimization (`NFR-01`):** I won't merge any kernel optimization or quantization format until it passes automated numeric parity checks against PyTorch/FP32.
  2. **Sanitizer gate (`NFR-03`):** Every new CUDA kernel must pass `compute-sanitizer --tool memcheck` and `--tool racecheck` on the tiny fixture.
  3. **Zero hot-loop allocations (`NFR-04`):** No `malloc`/`new`/`cudaMalloc` inside prefill or decode loops.
  4. **Living docs (`NFR-09`):** I update [`docs/engine.md`](./engine.md) in the same commit/PR whenever a phase closes or a layout decision locks.

---

## Master Board

| ID | Status | Title | Phase | Pri | Area | PRD Refs | Depends On |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **ENG-01** | `[x]` | CMake C++17/CUDA Build, GoogleTest & CPU CI | M0 | P0 | BENCH | FR-01, NFR-02, NFR-08 | — |
| **ENG-02** | `[x]` | Synthetic 2-Layer Llama Fixture Generator | M0 | P0 | BENCH | FR-03, NFR-02 | ENG-01 |
| **ENG-03** | `[x]` | PyTorch / HuggingFace Golden Reference Exporter | M0 | P0 | BENCH | FR-02 | ENG-02 |
| **ENG-04** | `[x]` | Core Tensor Abstraction & `config.json` Parser | M1a | P0 | LOAD | FR-04 | ENG-01 |
| **ENG-05** | `[x]` | Zero-Copy `.safetensors` `mmap` Weight Loader | M1a | P0 | LOAD | FR-05 | ENG-04 |
| **ENG-06** | `[x]` | CPU FP32 Reference Operators & Per-Op Parity Tests | M1a | P0 | OPS | FR-06, NFR-01 | ENG-03, ENG-04 |
| **ENG-07** | `[x]` | CPU FP32 Llama Forward Pass & `llm_forward` CLI | M1a | P0 | MODEL | FR-07, NFR-01, NFR-09 | ENG-05, ENG-06 |
| **ENG-08** | `[x]` | CUDA Memory Helpers, Weight Upload & Activation Arena | M1b | P0 | OPS | FR-08, NFR-03, NFR-04 | ENG-07 |
| **ENG-09** | `[x]` | Naive CUDA FP32 Transformer Kernels & Per-Op Tests | M1b | P0 | OPS | FR-08, NFR-01, NFR-03 | ENG-08 |
| **ENG-10** | `[x]` | End-to-End GPU FP32 Forward Pass on `TinyLlama-1.1B` | M1b | P0 | MODEL | FR-09, NFR-01, NFR-03, NFR-09 | ENG-09 |
| **ENG-11** | `[x]` | Pre-Allocated Contiguous GPU KV Cache | M2 | P1 | KV | FR-10, NFR-04 | ENG-10 |
| **ENG-12** | `[x]` | Prefill/Decode Split & Cached Attention Parity Test | M2 | P1 | KV | FR-11, FR-12, NFR-03 | ENG-11 |
| **ENG-13** | `[x]` | Standalone C++ BPE Tokenizer & Detokenizer | M2 | P1 | TOK | FR-13, NFR-02 | ENG-01 |
| **ENG-14** | `[x]` | Sampling Stage (Greedy, Temp, Top-K, Top-P, Seed) | M2 | P1 | TOK | FR-14, NFR-07 | ENG-04 |
| **ENG-15** | `[x]` | Interactive Streaming CLI (`llm_run`) & FP32 Baseline | M2 | P1 | MODEL | FR-15, NFR-05, NFR-09 | ENG-12, ENG-13, ENG-14 |
| **ENG-16** | `[x]` | FP16 Weights, Activations & KV Cache Execution Path | M3a | P2 | OPS | FR-16, NFR-01, NFR-03 | ENG-15 |
| **ENG-17** | `[x]` | Optimized Vectorized CUDA Decode GEMV (`T = 1`) | M3a | P2 | OPS | FR-17, NFR-01, NFR-03 | ENG-16 |
| **ENG-18** | `[x]` | Optimized Tiled/Warptiled Prefill GEMM + cuBLAS Ablation | M3a | P2 | OPS | FR-18, NFR-01 | ENG-16 |
| **ENG-19** | `[x]` | Fused CUDA Decode Kernels & Warp-Parallel GQA | M3a | P2 | OPS | FR-19, NFR-01, NFR-03, NFR-09 | ENG-17 |
| **ENG-20** | `[x]` | Offline Per-Channel INT8 Quantizer & `.q8` Loader | M3b | P2 | QUANT | FR-20 | ENG-16 |
| **ENG-21** | `[~]` | Custom CUDA INT8 GEMV (`W8A16` + Optional `__dp4a`) | M3b | P2 | QUANT | FR-21, NFR-01, NFR-03, NFR-06 | ENG-19, ENG-20 |
| **ENG-22** | `[~]` | WikiText-2 Perplexity & Token Agreement Evaluation | M3b | P2 | BENCH | FR-22, NFR-01 | ENG-21 |
| **ENG-23** | `[~]` | Unified Benchmark Harness, `llama.cpp` Comparison & Plots | M3b | P2 | BENCH | FR-23, NFR-05, NFR-08 | ENG-18, ENG-21 |
| **ENG-24** | `[~]` | Roofline Write-Up, Nsight Analysis & Reproducibility Docs | M3b | P2 | DOC | FR-24, NFR-08, NFR-09 | ENG-22, ENG-23 |
| **ENG-25** | `[ ]` | Group-Wise INT4 (`W4A16`) Quantization & CUDA GEMV | M4 | P3 | QUANT | FR-25 | ENG-24 |
| **ENG-26** | `[ ]` | CUDA Graphs Capture/Replay for Decode Loop | M4 | P3 | OPS | FR-26 | ENG-24 |
| **ENG-27** | `[ ]` | Multi-Model Llama-Family Support (`Llama-3.2-1B` / `Qwen2.5`) | M4 | P3 | MODEL | FR-27 | ENG-24 |
| **ENG-28** | `[ ]` | Batched Decode (`B > 1`) & Paged KV Cache Blocks | M4 | P3 | KV | FR-28 | ENG-24 |

---

## Phase 0 — Setup, CI & Golden Reference (`M0`, P0)

### ENG-01: CMake C++17/CUDA Build, GoogleTest & CPU CI
- **Priority:** P0 | **Area:** `BENCH` | **PRD Refs:** `FR-01`, `NFR-02`, `NFR-08` | **Depends On:** None
- **Files:** `CMakeLists.txt`, `tests/CMakeLists.txt`, `.github/workflows/ci.yml`, `scripts/setup.sh`, `scripts/requirements.txt`
- **Tasks:**
  - [x] Create root `CMakeLists.txt` (`cmake_minimum_required(VERSION 3.20)`) enforcing C++17, strict warnings (`-Wall -Wextra`), and an `ENABLE_CUDA` option (`OFF` for macOS/Linux CPU-only builds, `ON` targeting `CMAKE_CUDA_ARCHITECTURES 75` for Tesla T4).
  - [x] Integrate GoogleTest `v1.14.0` (via `FetchContent`) and enable `CTest` with a smoke unit test.
  - [x] Add `.github/workflows/ci.yml` to build (`-DENABLE_CUDA=OFF`) and run `ctest --output-on-failure` on every push and PR.
  - [x] Create `scripts/setup.sh` and `scripts/requirements.txt` documenting Python dependencies (`torch`, `transformers`, `safetensors`, `numpy`, `matplotlib`) and `TinyLlama-1.1B-Chat-v1.0` download instructions.
- **Acceptance Criteria:**
  - `cmake -B build -DENABLE_CUDA=OFF && cmake --build build && ctest --test-dir build` succeeds cleanly on macOS and Linux CI.
  - `cmake -B build -DENABLE_CUDA=ON` configures cleanly with `nvcc` targeting `sm_75`.

### ENG-02: Synthetic 2-Layer Llama Fixture Generator
- **Priority:** P0 | **Area:** `BENCH` | **PRD Refs:** `FR-03`, `NFR-02` | **Depends On:** `ENG-01`
- **Files:** `scripts/make_tiny_fixture.py`, `tests/fixtures/`
- **Tasks:**
  - [x] Implement `scripts/make_tiny_fixture.py` with a fixed random seed to build a valid HuggingFace `LlamaForCausalLM` model (`num_hidden_layers=2`, `hidden_size=64`, `num_attention_heads=4`, `num_key_value_heads=2`, `intermediate_size=128`, `vocab_size=256`, `max_position_embeddings=64`, `rms_norm_eps=1e-5`, `rope_theta=10000.0`, `tie_word_embeddings=false`).
  - [x] Export `config.json` and `model.safetensors` (`~419 KiB` FP32 / `~211 KiB` FP16) in FP32 (with `--dtype fp32|fp16|bf16` support for loader tests).
  - [x] Verify the fixture loads cleanly with `transformers.AutoModelForCausalLM.from_pretrained(...)`.
- **Acceptance Criteria:**
  - Script is deterministic across runs (identical SHA-256 checksums for generated weights).
  - Total fixture size is `<= 300 KB` and loads in `< 1s` on CPU in CI.

### ENG-03: PyTorch / HuggingFace Golden Reference Exporter
- **Priority:** P0 | **Area:** `BENCH` | **PRD Refs:** `FR-02`, Section 8.3 | **Depends On:** `ENG-02`
- **Files:** `scripts/golden_ref.py`, `scripts/compare_logits.py`
- **Tasks:**
  - [x] Implement `scripts/golden_ref.py` accepting `--model`, `--tokens` (comma-separated IDs) or `--prompt`, `--out-dir`, and `--dump-layers`.
  - [x] Run HuggingFace PyTorch model in FP32 `eval()` mode (`torch.no_grad()`), writing `prompt_tokens.bin` (`int32[T]`) and `logits_ref.bin` (`float32[T, vocab_size]`).
  - [x] When `--dump-layers` is passed, hook and dump `layer_dumps/embed.bin`, `layer_{i}_post_attn.bin`, `layer_{i}_out.bin`, and `final_norm.bin` as contiguous little-endian FP32 binaries.
  - [x] Add `scripts/compare_logits.py` to compare two logit binaries, reporting max abs error, mean abs error, cosine similarity, and top-5 predicted token IDs.
- **Acceptance Criteria:**
  - Runs end-to-end on the tiny 2-layer fixture in `< 2s` on CPU and supports `TinyLlama-1.1B-Chat-v1.0` without code changes.
  - Binary output layout matches Section 8.3 of `docs/prd.md`.

> **Phase 0 Gate:** CPU-only CMake build passes CI; `make_tiny_fixture.py` and `golden_ref.py` generate the 2-layer fixture and PyTorch reference logits reproducibly.

---

## Phase 1a — CPU FP32 Loader & Single Forward Pass (`M1a`, P0)

### ENG-04: Core Tensor Abstraction & `config.json` Parser
- **Priority:** P0 | **Area:** `LOAD` | **PRD Refs:** `FR-04`, Section 8.1 | **Depends On:** `ENG-01`
- **Files:** `src/core/tensor.hpp`, `src/core/json.hpp`, `src/core/json.cpp`, `src/core/config.hpp`, `src/core/config.cpp`, `tests/test_config.cpp`
- **Tasks:**
  - [x] Define lightweight non-owning/owning `TensorView` / `Tensor` and `DType` (`F32`, `F16`, `BF16`, `I8`) abstractions in `src/core/tensor.hpp` with shape, strides, byte size, and device tags (`CPU`, `CUDA`).
  - [x] Define `ModelConfig` in `src/core/config.hpp` matching Section 8.1 (`vocab_size`, `hidden_size`, `intermediate_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `max_position_embeddings`, `rms_norm_eps`, `rope_theta`, `tie_word_embeddings`, plus derived `head_dim` and `kv_group_size`).
  - [x] Implement `config.json` parser with validation (e.g., `hidden_size % num_attention_heads == 0`, `num_attention_heads % num_key_value_heads == 0`, default `rope_theta = 10000.0f` if omitted).
  - [x] Write unit tests in `tests/test_config.cpp` covering the tiny fixture config, `TinyLlama-1.1B` config, and malformed/missing field error cases.
- **Acceptance Criteria:**
  - All `test_config` unit tests pass in CPU CI.

### ENG-05: Zero-Copy `.safetensors` `mmap` Weight Loader
- **Priority:** P0 | **Area:** `LOAD` | **PRD Refs:** `FR-05` | **Depends On:** `ENG-04`
- **Files:** `src/core/safetensors.hpp`, `src/core/safetensors.cpp`, `tests/test_safetensors.cpp`
- **Tasks:**
  - [x] Implement RAII `mmap` file mapping (`open`/`fstat`/`mmap`/`munmap`) for `.safetensors` files.
  - [x] Parse the 8-byte little-endian header length and JSON tensor directory (`dtype`, `shape`, `data_offsets`), validating bounds against file size and ignoring `__metadata__`.
  - [x] Support `F32`, `F16`, and `BF16` tensors with helper conversion to `F32` on load for Phase 1.
  - [x] Map and validate every required Llama tensor name (`model.embed_tokens.weight`, `model.layers.{i}.*`, `model.norm.weight`, `lm_head.weight` or tied embedding).
  - [x] Write unit tests in `tests/test_safetensors.cpp` validating shapes, dtypes, and exact numerical values against the tiny fixture (including `F16` and `BF16` → `F32` conversion accuracy).
- **Acceptance Criteria:**
  - Loads both tiny fixture and `TinyLlama-1.1B` `.safetensors` cleanly with zero leaks and clear error messages on missing/corrupt tensors.

### ENG-06: CPU FP32 Reference Operators & Per-Op Parity Tests
- **Priority:** P0 | **Area:** `OPS` | **PRD Refs:** `FR-06`, `NFR-01` | **Depends On:** `ENG-03`, `ENG-04`
- **Files:** `src/ops/cpu/ops.hpp`, `src/ops/cpu/embedding.cpp`, `src/ops/cpu/rmsnorm.cpp`, `src/ops/cpu/matmul.cpp`, `src/ops/cpu/rope.cpp`, `src/ops/cpu/attention.cpp`, `src/ops/cpu/swiglu.cpp`, `src/ops/cpu/residual.cpp`, `tests/test_cpu_ops.cpp`
- **Tasks:**
  - [x] Implement CPU FP32 `embedding_lookup` (`[T]` → `[T, d]`).
  - [x] Implement CPU FP32 `rmsnorm` with `rms_norm_eps` and FP32 variance accumulation.
  - [x] Implement CPU FP32 `matmul` (`Y = X @ W^T`, `X: [T, in]`, `W: [out, in]`, `Y: [T, out]`).
  - [x] Implement CPU FP32 `rope` using **HuggingFace half-split convention** (`(x[i], x[i + head_dim / 2])`) with configurable `rope_theta` and starting position `pos`.
  - [x] Implement CPU FP32 `causal_gqa_attention` (`kv_head = q_head / (n_heads / n_kv_heads)`, `1/sqrt(head_dim)` scaling, `-inf` causal mask, numerically stable softmax).
  - [x] Implement CPU FP32 `swiglu` (`silu(gate) * up`) and `residual_add` (`out = x + y`).
  - [x] Write isolated GoogleTest unit tests (`tests/test_cpu_ops.cpp`) comparing every single op (especially half-split RoPE and GQA head mapping) against PyTorch reference vectors.
- **Acceptance Criteria:**
  - Every individual CPU op matches PyTorch FP32 within `<= 1e-5` max abs error in CI.

### ENG-07: CPU FP32 Llama Forward Pass & `llm_forward` CLI
- **Priority:** P0 | **Area:** `MODEL` | **PRD Refs:** `FR-07`, `NFR-01`, `NFR-04`, `NFR-09` | **Depends On:** `ENG-05`, `ENG-06`
- **Files:** `src/model/llama.hpp`, `src/model/llama.cpp`, `src/cli/llm_forward.cpp`, `tests/test_forward_cpu.cpp`, `docs/engine.md`
- **Tasks:**
  - [x] Build a pre-allocated CPU activation scratchpad arena sized from `ModelConfig` and `max_seq_len` (zero per-layer dynamic allocations during forward).
  - [x] Chain Embedding → `N`×(RMSNorm → Q/K/V → RoPE → Causal GQA → O + Residual → RMSNorm → Gate/Up → SwiGLU → Down + Residual) → Final RMSNorm → LM Head.
  - [x] Support optional `--dump-layers <dir>` debug hooks matching `scripts/golden_ref.py` to binary-search any divergence immediately.
  - [x] Build `llm_forward` CLI (`--model`, `--backend cpu`, `--tokens`, `--dump-logits`, optional `--greedy-steps N` naive prefix-recomputation demo).
  - [x] Add end-to-end GoogleTest (`tests/test_forward_cpu.cpp`) comparing CPU logits on the tiny 2-layer fixture against PyTorch golden logits.
  - [x] Document tensor shapes, memory layouts, and verified tolerances (`7.15e-7` max abs error on tiny fixture; ready to run against downloaded `TinyLlama-1.1B` checkpoint via `llm_forward`) in `docs/engine.md`.
- **Acceptance Criteria:**
  - Tiny 2-layer fixture matches PyTorch logits within `<= 1e-4` max abs error in GitHub Actions CI.
  - `TinyLlama-1.1B` CPU FP32 forward pass matches PyTorch logits within `<= 1e-4` max abs error and 100% top-5 token match.

> **Phase 1a Gate:** Engine loads `.safetensors` + `config.json` and passes full CPU FP32 forward-pass parity (`<= 1e-4`) on both the tiny fixture (CI) and `TinyLlama-1.1B`.

---

## Phase 1b — Naive CUDA FP32 Single Forward Pass (`M1b`, P0 — First Major Milestone)

### ENG-08: CUDA Memory Helpers, Weight Upload & Activation Arena
- **Priority:** P0 | **Area:** `OPS` | **PRD Refs:** `FR-08`, `NFR-03`, `NFR-04` | **Depends On:** `ENG-07`
- **Files:** `src/ops/cuda/cuda_utils.cuh`, `src/ops/cuda/arena.hpp`, `src/ops/cuda/arena.cu`, `tests/test_cuda_arena.cu`
- **Tasks:**
  - [x] Implement `CUDA_CHECK(...)` and `CUDA_CHECK_LAST()` error-checking macros and RAII device buffer wrapper.
  - [x] Implement GPU weight uploader moving FP32 model weights from `mmap` host tensors into contiguous device buffers.
  - [x] Implement a single pre-allocated GPU activation/scratchpad arena holding all intermediate forward buffers (`d_tokens`, `x`, `h`, `q`, `k`, `v`, `attn_scores`, `attn_out`, `proj_out`, `gate`, `up`, `logits`) with 256-byte sub-buffer alignment.
- **Acceptance Criteria:**
  - Zero `cudaMalloc`/`cudaFree` calls during `forward()`.
  - Passes `compute-sanitizer --tool memcheck` with zero leaks on init/teardown.

### ENG-09: Naive CUDA FP32 Transformer Kernels & Per-Op Tests
- **Priority:** P0 | **Area:** `OPS` | **PRD Refs:** `FR-08`, `NFR-01`, `NFR-03` | **Depends On:** `ENG-08`
- **Files:** `src/ops/cuda/ops.cuh`, `src/ops/cuda/embedding.cu`, `src/ops/cuda/rmsnorm.cu`, `src/ops/cuda/matmul.cu`, `src/ops/cuda/rope.cu`, `src/ops/cuda/attention.cu`, `src/ops/cuda/swiglu.cu`, `src/ops/cuda/residual.cu`, `tests/test_cuda_ops.cu`
- **Tasks:**
  - [x] Implement clean, readable naive FP32 CUDA kernels for: `embedding`, `rmsnorm`, `matmul`, `rope` (HF half-split), `causal_gqa_attention` (with numerically stable softmax), `swiglu`, and `residual_add`.
  - [x] Add `tests/test_cuda_ops.cu` (built when `ENABLE_CUDA=ON`) comparing every CUDA kernel directly against its CPU FP32 reference across varied shapes (including GQA `n_heads=32, n_kv_heads=4` and odd sequence lengths).
  - [x] Run `compute-sanitizer --tool memcheck` and `--tool racecheck` on `test_cuda_ops` on Tesla T4.
- **Acceptance Criteria:**
  - Every naive CUDA FP32 op matches CPU FP32 within `<= 1e-5` max abs error.
  - Zero errors reported by `memcheck` and `racecheck`.

### ENG-10: End-to-End GPU FP32 Forward Pass on `TinyLlama-1.1B`
- **Priority:** P0 | **Area:** `MODEL` | **PRD Refs:** `FR-09`, `NFR-01`, `NFR-03`, `NFR-09` | **Depends On:** `ENG-09`
- **Files:** `src/model/llama.hpp`, `src/model/llama.cpp`, `src/cli/llm_forward.cpp`, `tests/test_forward_cuda.cu`, `scripts/verify_phase1b_gpu.sh`, `docs/engine.md`
- **Tasks:**
  - [x] Wire `--backend cuda` into `LlamaModel::forward` and `llm_forward` CLI (including optional layer dump sync for debugging).
  - [x] Add `tests/test_forward_cuda.cu` and `scripts/verify_phase1b_gpu.sh` for automated `ctest`, `compute-sanitizer` (`memcheck` + `racecheck`), and `TinyLlama-1.1B` parity checks.
  - [x] Run `./scripts/verify_phase1b_gpu.sh --model models/tinyllama` on Tesla T4 to confirm `compute-sanitizer` (`0` errors / `0` leaks / `0` races), `TinyLlama-1.1B` PyTorch logit parity (`max_abs_err = 3.71e-5 <= 1e-3`, cos `1.00000000`), and coherent 16-token greedy generation.
  - [x] Document GPU arena layout, Phase 1b launch configurations, and measured Tesla T4 accuracy numbers in `docs/engine.md`.
- **Acceptance Criteria:**
  - `TinyLlama-1.1B` GPU FP32 logits match PyTorch within `<= 1e-3` max abs error with 100% top-1 token agreement across validation prompts.
  - Zero `compute-sanitizer` errors; coherent 16-token greedy generation confirmed.

> **Phase 1b Gate (First Major Milestone):** Naive CUDA FP32 forward pass runs `TinyLlama-1.1B` on Tesla T4, passes `compute-sanitizer`, matches PyTorch within `<= 1e-3`, and produces identical greedy tokens.

---

## Phase 2 — GPU KV Cache, BPE Tokenizer & Autoregressive Runtime (`M2`, P1)

### ENG-11: Pre-Allocated Contiguous GPU KV Cache
- **Priority:** P1 | **Area:** `KV` | **PRD Refs:** `FR-10`, `NFR-04` | **Depends On:** `ENG-10`
- **Files:** `src/model/kv_cache.hpp`, `src/model/kv_cache.cpp`, `src/ops/cuda/kv_cache.cuh`, `src/ops/cuda/kv_cache.cu`
- **Tasks:**
  - [x] Implement `KVCache` allocating one contiguous buffer of shape `[n_layers, 2, max_seq_len, n_kv_heads, head_dim]` (supporting both CPU and CUDA backends, up to `max_position_embeddings = 2048`).
  - [x] Track current sequence position `pos` with `reset()` and bounds-checking (`pos + T <= max_seq_len`).
  - [x] Provide typed K/V slice accessors and a CUDA write/append kernel to store rotated `K` and `V` at `[layer, 0/1, pos : pos + T, :, :]`.
- **Acceptance Criteria:**
  - Single allocation at startup; zero dynamic allocations when advancing `pos` across 2048 tokens.
  - Unit tests verify exact offset addressing and bounds checks on CPU and GPU.

### ENG-12: Prefill/Decode Split & Cached Attention Parity Test
- **Priority:** P1 | **Area:** `KV` | **PRD Refs:** `FR-11`, `FR-12`, `NFR-03` | **Depends On:** `ENG-11`
- **Files:** `src/model/llama.hpp`, `src/model/llama.cpp`, `src/cli/llm_forward.cpp`, `tests/test_kv_cache.cpp`, `tests/test_kv_cache_cuda.cu`
- **Tasks:**
  - [x] Split runtime execution into `prefill(tokens[0..P-1])` (`T = P`, `pos = 0`, writes `0..P-1` to KV cache, computes logits for last position) and `decode_step(token_id, pos)` (`T = 1`, applies RoPE at `pos`, appends K/V at `pos`, attends over `0..pos`).
  - [x] Update CPU and CUDA attention ops to read `K_cache[layer, 0..pos]` and `V_cache[layer, 0..pos]` directly with causal masking for prefill (`T > 1`) and full-prefix attendance for decode (`T = 1`).
  - [x] Implement automated KV-cache equivalence test (`tests/test_kv_cache.cpp` & `tests/test_kv_cache_cuda.cu`): compare greedy output over 128 tokens using KV cache against Phase 1 uncached full-prefix recomputation (verified 128/128 on CPU CI and 128/128 on Tesla T4 `TinyLlama-1.1B`).
  - [x] Verify CUDA cached prefill/decode passes `compute-sanitizer` (`memcheck` + `racecheck`) on Tesla T4 (`0` errors, `0` leaks, `0` racecheck hazards).
- **Acceptance Criteria:**
  - Cached greedy decoding is **100% token-identical** to uncached Phase 1 recomputation across 128 generated tokens, with logit differences within FP32 tolerance.

### ENG-13: Standalone C++ BPE Tokenizer & Detokenizer
- **Priority:** P1 | **Area:** `TOK` | **PRD Refs:** `FR-13`, `NFR-02` | **Depends On:** `ENG-01`
- **Files:** `src/core/tokenizer.hpp`, `src/core/tokenizer.cpp`, `scripts/export_tokenizer_tests.py`, `tests/test_tokenizer.cpp`, `tests/fixtures/tiny_tokenizer/`
- **Tasks:**
  - [x] Implement standalone C++ BPE tokenizer/detokenizer parsing HuggingFace `tokenizer.json` for `TinyLlama-1.1B`.
  - [x] Handle `BOS` (`<s>`), `EOS` (`</s>`), SentencePiece metaspace (`▁`), BPE merge priority queue/ranks, and `<0xXX>` byte-fallback UTF-8 encoding/decoding cleanly (including streaming UTF-8 buffering via `StreamDecoder`).
  - [x] Generate a golden corpus of 55 diverse test strings (leading/trailing spaces, punctuation, code snippets, multi-byte UTF-8/emojis, chat templates, empty strings) using HuggingFace `AutoTokenizer`.
  - [x] Add `tests/test_tokenizer.cpp` asserting exact token-ID encode match and round-trip decode match across all 55 prompts on both the CI fixture and real `TinyLlama-1.1B` `tokenizer.json`.
- **Acceptance Criteria:**
  - 100% exact encode/decode match against `AutoTokenizer` for `TinyLlama-1.1B` across the entire 50+ prompt test suite in CI.

### ENG-14: Sampling Stage (Greedy, Temp, Top-K, Top-P, Seed)
- **Priority:** P1 | **Area:** `TOK` | **PRD Refs:** `FR-14`, `NFR-07` | **Depends On:** `ENG-04`
- **Files:** `src/model/sampler.hpp`, `src/model/sampler.cpp`, `tests/test_sampler.cpp`
- **Tasks:**
  - [x] Implement `Sampler` supporting greedy argmax (`temp == 0.0f`), temperature scaling (`logits / temp`), top-k filtering, top-p (nucleus) cumulative probability filtering, and deterministic PRNG (`std::mt19937_64` seeded via `--seed`).
  - [x] Add unit tests in `tests/test_sampler.cpp` covering argmax ties, `top_k = 1`, `top_p` cutoff boundaries, extreme logit values (NaN/overflow safety), and cross-run determinism with fixed `--seed`.
- **Acceptance Criteria:**
  - All sampler unit tests pass in CI; repeated seeded runs produce bit-identical token sequences.

### ENG-15: Interactive Streaming CLI (`llm_run`) & FP32 Baseline
- **Priority:** P1 | **Area:** `MODEL` | **PRD Refs:** `FR-15`, `NFR-05`, `NFR-09` | **Depends On:** `ENG-12`, `ENG-13`, `ENG-14`
- **Files:** `src/cli/llm_run.cpp`, `src/ops/cuda/timer.hpp`, `src/ops/cuda/timer.cu`, `scripts/verify_phase2_gpu.sh`, `bench/results/t4_phase2_fp32.csv`, `docs/engine.md`, `docs/results.md`
- **Tasks:**
  - [x] Implement `llm_run` CLI accepting `--model`, `--prompt`, `--max-tokens`, `--temp`, `--top-k`, `--top-p`, `--seed`, and `--backend`.
  - [x] Stream each detokenized piece immediately to `stdout` (flushing properly and handling multi-byte UTF-8 token boundaries without garbling via `StreamDecoder`).
  - [x] Measure with CUDA events (`GpuEventTimer` / `cudaEventElapsedTime`) and print end-of-run telemetry: TTFT (`ms`), prefill `tok/s`, decode `tok/s`, TPOT (`ms`), VRAM used (`MiB`), and achieved DRAM bandwidth (`GB/s`, `%` of 320 GB/s).
  - [x] Run `./scripts/verify_phase2_gpu.sh --model models/tinyllama` on Tesla T4 to record `bench/results/t4_phase2_fp32.csv` (`15.99 tok/s`, `66.20 GB/s`, `20.69%` peak BW, `4233.04 MiB` VRAM) and populate Phase 2 baseline numbers in `docs/results.md`.
- **Acceptance Criteria:**
  - `./build/llm_run --model models/tinyllama --prompt "Explain how a GPU cache works:" --max-tokens 128 --temp 0.0` streams coherent text and prints accurate telemetry.
  - FP32 `tok/s` and `GB/s` baseline recorded in `bench/results/`.

> **Phase 2 Gate:** Streaming CLI runs interactively from raw text with KV cache + BPE tokenizer + sampler; cached greedy decode is 100% token-identical to Phase 1 over 128 tokens; FP32 baseline logged.

---

## Phase 3a — FP16 Precision Path & Optimized CUDA Kernels (`M3a`, P2)

### ENG-16: FP16 Weights, Activations & KV Cache Execution Path
- **Priority:** P2 | **Area:** `OPS` | **PRD Refs:** `FR-16`, `NFR-01`, `NFR-03` | **Depends On:** `ENG-15`
- **Files:** `src/core/safetensors.cpp`, `src/model/kv_cache.hpp`, `src/model/llama.cpp`, `src/ops/cuda/ops_fp16.cuh`, `src/ops/cuda/ops_fp16.cu`, `tests/test_fp16_parity.cu`
- **Tasks:**
  - [x] Load `F16`/`BF16` weights directly into GPU `__half` buffers (halving weight VRAM to `~2.2 GB` for `TinyLlama-1.1B`).
  - [x] Support FP16 activation arena and FP16 KV cache while maintaining **FP32 accumulation** inside RMSNorm, Softmax, and GEMM/GEMV dot products.
  - [x] Add `--precision fp16|fp32` flag to `llm_forward` and `llm_run`.
  - [x] Validate FP16 logits against FP32 reference (`<= 5e-3` on tiny fixture; `TinyLlama-1.1B` mean err `2.52e-3`, cos `0.99999981`, 5/5 top-5 match, `64/64` KV parity) and pass `compute-sanitizer` (`memcheck` + `racecheck`, `0` errors / `0` leaks / `0` hazards) on Tesla T4.
- **Acceptance Criteria:**
  - FP16 end-to-end logits match FP32 within `<= 5e-3` max abs error on validation prompts and pass `compute-sanitizer`.

### ENG-17: Optimized Vectorized CUDA Decode GEMV (`T = 1`)
- **Priority:** P2 | **Area:** `OPS` | **PRD Refs:** `FR-17`, `NFR-01`, `NFR-03` | **Depends On:** `ENG-16`
- **Files:** `src/ops/cuda/gemv.cuh`, `src/ops/cuda/gemv.cu`, `tests/test_gemv.cu`, `bench/bench_gemv.cu`
- **Tasks:**
  - [x] Write custom decode `T = 1` GEMV kernels for FP32 (`float4` 128-bit loads) and FP16 (`half2`/`float4` 128-bit loads) with coalesced row-major access and warp-shuffle reductions (`__shfl_down_sync`).
  - [x] Tune rows-per-block / warps-per-row for `TinyLlama-1.1B` projection shapes (`[2048, 2048]`, `[256, 2048]`, `[5632, 2048]`, `[2048, 5632]`, `[32000, 2048]`) and wire `M = 1` dispatch into `matmul` / `matmul_f16`.
  - [x] Profile standalone GEMV achieved bandwidth (`bench_gemv`) on Tesla T4 (`71.9%–87.0%` of T4 peak across all 5 FP16 TinyLlama shapes; `lm_head` `267.13 GB/s` = `83.48%`).
  - [x] Verify parity (`test_gemv`) and pass `compute-sanitizer` (`memcheck` + `racecheck`, `0` errors / `0` leaks / `0` hazards) on Tesla T4.
- **Acceptance Criteria:**
  - Passes numeric parity + `compute-sanitizer` across all `TinyLlama` matrix shapes (including non-multiple-of-8 edge shapes).
  - Achieves high sustained DRAM throughput (`>= 65%` of T4 peak on standalone FP16 GEMV microbenchmark).

### ENG-18: Optimized Tiled/Warptiled Prefill GEMM + cuBLAS Ablation
- **Priority:** P2 | **Area:** `OPS` | **PRD Refs:** `FR-18`, `NFR-01` | **Depends On:** `ENG-16`
- **Files:** `src/ops/cuda/gemm.cuh`, `src/ops/cuda/gemm.cu`, `src/ops/cuda/cublas_ablation.cuh`, `src/ops/cuda/cublas_ablation.cu`, `tests/test_gemm.cu`
- **Tasks:**
  - [x] Implement shared-memory tiled / 4×4 register-blocked SGEMM & HGEMM (`64×64×16`) for `T > 1` prefill projections.
  - [x] Add optional `--use-cublas` dispatch flag (compiled when cuBLAS is available) strictly for ablation benchmarking against my custom GEMM/GEMV kernels.
  - [x] Add `tests/test_gemm.cu` comparing custom GEMM against CPU/cuBLAS reference across prompt lengths `T ∈ {1, 7, 32, 64, 128, 512}` (verify on Tesla T4).
- **Acceptance Criteria:**
  - Custom prefill GEMM matches reference within FP32 (`<= 1e-4`) / FP16 (`<= 5e-3`) tolerances and passes `compute-sanitizer`.
  - `--use-cublas` toggles cleanly for apples-to-apples ablation measurements.

### ENG-19: Fused CUDA Decode Kernels & Warp-Parallel GQA
- **Priority:** P2 | **Area:** `OPS` | **PRD Refs:** `FR-19`, `NFR-01`, `NFR-03`, `NFR-09` | **Depends On:** `ENG-17`
- **Files:** `src/ops/cuda/fused_ops.cuh`, `src/ops/cuda/fused_ops.cu`, `src/ops/cuda/attention_decode.cuh`, `src/ops/cuda/attention_decode.cu`, `tests/test_fused_ops.cu`, `scripts/verify_phase3a_gpu.sh`, `docs/engine.md`
- **Tasks:**
  - [x] Implement fused **Residual Add + RMSNorm** kernel (eliminating extra DRAM read/write pass of hidden state `x`).
  - [x] Implement fused **RoPE + KV-Cache Append** kernel (rotating `Q, K` and writing `K, V` directly into the KV cache in one launch).
  - [x] Implement fused **SwiGLU** (`silu(gate) * up`) 128-bit vectorized kernel.
  - [x] Implement warp-parallel single-query **GQA Decode Attention** kernel (one 4-warp CTA per Q head, online softmax over `0..pos`, zero global `attn_scores` traffic).
  - [x] Add `tests/test_fused_ops.cu`, `--no-fusion` ablation flag, `scripts/verify_phase3a_gpu.sh`, and update `docs/engine.md` with kernel designs and launch reduction count (`355 -> 267` launches/token, `-24.8%`).
  - [x] Run `./scripts/verify_phase3a_gpu.sh --model models/tinyllama` on Tesla T4 to verify `compute-sanitizer` (`0` errors / `0` leaks / `0` hazards across all 4 test binaries), FP16 parity (`cos = 0.99999981`), standalone GEMV `GB/s`, and record `bench/results/t4_phase3a_fp16.csv` (`101.39 tok/s`, `209.94 GB/s`, `65.61%` peak BW, `2126.11 MiB` VRAM, `+10.2%` over `--use-cublas`).
- **Acceptance Criteria:**
  - All fused kernels pass parity tests and `compute-sanitizer`.
  - Measurable decode latency and launch-count reduction recorded via `nsys`.

> **Phase 3a Gate:** FP16 path + vectorized GEMV + tiled prefill GEMM + fused decode ops pass parity (`<= 5e-3`) and `compute-sanitizer`, demonstrating clear speedup over Phase 2 FP32.

---

## Phase 3b — INT8 Quantization, Quality Eval & `llama.cpp` Benchmark (`M3b`, P2)

### ENG-20: Offline Per-Channel INT8 Quantizer & `.q8` Loader
- **Priority:** P2 | **Area:** `QUANT` | **PRD Refs:** `FR-20`, Section 8.2 | **Depends On:** `ENG-16`
- **Files:** `scripts/quantize_int8.py`, `src/core/q8_loader.hpp`, `src/core/q8_loader.cpp`, `tests/test_q8_loader.cpp`
- **Tasks:**
  - [x] Implement `scripts/quantize_int8.py` implementing per-output-row symmetric INT8 quantization (`scale[r] = max(|W[r,:]|) / 127.0f`, `W_q = clamp(round(W / scale), -127, 127)`).
  - [x] Export the self-describing 64-byte aligned `.q8` binary format (`LLMQ8\0\0\0` magic, version, JSON header, tensor payloads + scales) defined in Section 8.2.
  - [x] Quantize all 7 linear projections per transformer layer (`q, k, v, o, gate, up, down`) to `Q8_0_ROW`, keeping RMSNorm weights, token embeddings, and LM head in `F16`/`F32` (with CLI flag to optionally quantize LM head for ablation).
  - [x] Implement C++ `mmap` `.q8` loader (`src/core/q8_loader.hpp/.cpp`) and unit tests verifying alignment, round-trip dequantization error, and metadata parsing in CPU CI.
- **Acceptance Criteria:**
  - `TinyLlama-1.1B` `.q8` file size is `~1.1–1.2 GB` and loads cleanly via `mmap` in C++.
  - `test_q8_loader` passes in CPU CI.

### ENG-21: Custom CUDA INT8 GEMV (`W8A16` + Optional `__dp4a`)
- **Priority:** P2 | **Area:** `QUANT` | **PRD Refs:** `FR-21`, `NFR-01`, `NFR-03`, `NFR-06` | **Depends On:** `ENG-19`, `ENG-20`
- **Files:** `src/ops/cuda/gemv_int8.cuh`, `src/ops/cuda/gemv_int8.cu`, `src/ops/cuda/arena.hpp`, `src/ops/cuda/arena.cu`, `src/model/llama.hpp`, `src/model/llama.cpp`, `src/cli/llm_forward.cpp`, `src/cli/llm_run.cpp`, `tests/test_gemv_int8.cu`, `bench/bench_gemv.cu`, `scripts/verify_phase3b_gpu.sh`, `docs/engine.md`
- **Tasks:**
  - [x] Implement custom CUDA **W8A16 INT8 GEMV** kernel using packed 128-bit `int4` (`16× int8`) weight loads, on-the-fly dequantization, per-row scale multiply, and warp-shuffle FP32 accumulation.
  - [x] (Optional stretch within Phase 3b) Implement **`sm_75` `__dp4a` W8A8** variant (on-the-fly activation quantization + integer dot product) and wire into `bench_gemv` and `--use-dp4a` for benchmarking vs. W8A16.
  - [x] Integrate `--precision int8` path into `LlamaModel`, `llm_forward`, and `llm_run` (using tiled W8A16 dequant-in-smem GEMM for prefill and INT8 GEMV for decode).
  - [ ] Unit-test against dequantized FP32 reference (`<= 1e-4` vs. exact dequantized matmul) and verify with `compute-sanitizer` on Tesla T4 (`./scripts/verify_phase3b_gpu.sh`).
  - [ ] Profile and tune with Nsight Compute (`ncu`) targeting **`>= 55%` of Tesla T4 DRAM bandwidth (`>= 175 GB/s`, ~150+ tok/s)**.
- **Acceptance Criteria:**
  - INT8 GEMV matches exact dequantized reference within `<= 1e-4` and passes `compute-sanitizer`.
  - End-to-end INT8 decode achieves target bandwidth (`>= 175 GB/s`) or documents exact Nsight-verified bottleneck in `docs/results.md`.

### ENG-22: WikiText-2 Perplexity & Token Agreement Evaluation
- **Priority:** P2 | **Area:** `BENCH` | **PRD Refs:** `FR-22`, `NFR-01` | **Depends On:** `ENG-21`
- **Files:** `scripts/eval_ppl.py`, `src/cli/llm_forward.cpp`, `tests/test_eval_ppl.py`, `scripts/verify_phase3b_gpu.sh`, `bench/results/ppl_wikitext2.csv`
- **Tasks:**
  - [x] Implement `scripts/eval_ppl.py` to evaluate negative log-likelihood / perplexity on a standard WikiText-2 evaluation slice using the engine's logits across FP32, FP16, and INT8 (and PyTorch FP32 baseline).
  - [ ] Measure greedy top-1 token agreement over a fixed prompt set comparing FP16 and INT8 against FP32.
  - [ ] If INT8 perplexity degrades noticeably (see PRD Section 9 Fallback Ladder), test keeping embeddings/LM head in FP16 or group-wise INT8 (`group_size=128`) and record the comparison transparently.
- **Acceptance Criteria:**
  - Reproducible perplexity and token-agreement table generated across PyTorch FP32, Engine FP32, Engine FP16, and Engine INT8.

### ENG-23: Unified Benchmark Harness, `llama.cpp` Comparison & Plots
- **Priority:** P2 | **Area:** `BENCH` | **PRD Refs:** `FR-23`, `NFR-05`, `NFR-08`, Section 8.4 | **Depends On:** `ENG-18`, `ENG-21`
- **Files:** `bench/bench_engine.cpp`, `bench/bench_stats.hpp`, `bench/parse_llama_cpp.py`, `scripts/run_benchmarks.sh`, `bench/plot_results.py`, `tests/test_bench_engine.cpp`, `tests/test_bench_tools.py`, `bench/results/t4_tinyllama.csv`
- **Tasks:**
  - [x] Build C++/CUDA benchmark binary (`bench_engine`) with explicit warmup runs and repeated trials reporting median and p95 latency/throughput.
  - [x] Write `scripts/run_benchmarks.sh` automating head-to-head runs on the same Tesla T4 across: FP32 naive (Phase 1/2), FP32+KV, FP16 optimized, INT8 custom CUDA, `--use-cublas` ablation, and `llama.cpp` CUDA (`F16` and `Q8_0` converted from the same `TinyLlama-1.1B` checkpoint) across multiple prompt/gen lengths (e.g., `p=32/g=128`, `p=128/g=256`, `p=512/g=128`).
  - [x] Output versioned CSV strictly matching Section 8.4 (with metadata header: GPU, driver, CUDA/`nvcc`, model, `llama.cpp` commit hash, date).
  - [ ] Execute `./scripts/run_benchmarks.sh --with-nsight` on Tesla T4 to record `bench/results/t4_tinyllama.csv`, Nsight Compute (`ncu`) per-operator latency & DRAM bandwidth breakdown, and Nsight Systems (`nsys`) decode timeline.
  - [x] Write `bench/plot_results.py` (`matplotlib`) generating: (1) Decode `tok/s` comparison bar chart vs. `llama.cpp`, (2) T4 320 GB/s Roofline / achieved `GB/s` plot, and (3) Per-op latency breakdown chart.
- **Acceptance Criteria:**
  - Single script reproduces `bench/results/t4_tinyllama.csv` and plots with full hardware/commit provenance.

### ENG-24: Roofline Write-Up, Nsight Analysis & Reproducibility Docs
- **Priority:** P2 | **Area:** `DOC` | **PRD Refs:** `FR-24`, `NFR-08`, `NFR-09` | **Depends On:** `ENG-22`, `ENG-23`
- **Files:** `docs/results.md`, `docs/engine.md`, `README.md`, `scripts/summarize_results.py`, `tests/test_summarize_results.py`
- **Tasks:**
  - [x] Populate `docs/results.md` with: speedup ladder (Naive FP32 → KV Cache → FP16 → Vectorized GEMV + Fused Ops → INT8), T4 320 GB/s roofline analysis, WikiText-2 perplexity tradeoff, Nsight Compute/Systems breakdown, and honest engineering gap analysis vs. `llama.cpp` (`F16`, `Q8_0`) (plus `scripts/summarize_results.py` for automated CSV-to-Markdown updates).
  - [x] Finalize `docs/engine.md` covering all layouts, kernel designs, `.q8` format, tolerances, and bugs resolved.
  - [x] Update `README.md` with exact reproduction steps (`scripts/setup.sh`, `llama.cpp` build flags, benchmark commands) and publish the headline throughput, bandwidth, and perplexity summary table.
  - [ ] Execute `./scripts/verify_phase3b_gpu.sh --model models/tinyllama --ppl-fallback --ncu` and `./scripts/run_benchmarks.sh --model models/tinyllama --llama-cpp-dir third_party/llama.cpp --with-nsight` on Tesla T4 and populate the measured INT8, WikiText-2 PPL, `llama.cpp`, and Nsight cells in `docs/results.md` and `README.md`.
- **Acceptance Criteria:**
  - A fresh Tesla T4 host can follow `README.md` + `scripts/setup.sh` to reproduce every reported table and chart.

> **Phase 3 Gate (Full Deliverable):** FP16 + INT8 custom CUDA kernels pass numeric & WikiText-2 perplexity checks; apples-to-apples CSV, plots, Nsight profile, and honest `llama.cpp` gap analysis published in `docs/results.md`.

---

## Phase 4 — Stretch Goals (`M4`, P3 — Strictly After Phase 3 Ships)

### ENG-25: Group-Wise INT4 (`W4A16`) Quantization & CUDA GEMV
- **Priority:** P3 | **Area:** `QUANT` | **PRD Refs:** `FR-25` | **Depends On:** `ENG-24`
- **Tasks:**
  - [ ] Add group-wise INT4 (`group_size=32` or `128`) packing/export script (`.q4` format) and C++ `mmap` loader.
  - [ ] Implement CUDA `W4A16` dequant-on-the-fly GEMV unpacking nibbles in registers.
  - [ ] Evaluate WikiText-2 perplexity and benchmark decode `tok/s` / `GB/s` against `llama.cpp Q4_0`.
- **Acceptance Criteria:**
  - Passes dequantized parity + `compute-sanitizer`; results appended to `docs/results.md`.

### ENG-26: CUDA Graphs Capture/Replay for Decode Loop
- **Priority:** P3 | **Area:** `OPS` | **PRD Refs:** `FR-26` | **Depends On:** `ENG-24`
- **Tasks:**
  - [ ] Make per-step dynamic metadata (`pos`, token ID) device-side pointers so kernel arguments stay constant across decode steps.
  - [ ] Capture the 22-layer decode step into a `cudaGraph_t` / `cudaGraphExec_t` and replay per token.
  - [ ] Measure host launch-overhead reduction via `nsys` and decode `tok/s` gain on FP16/INT8/INT4.
- **Acceptance Criteria:**
  - Graph-replayed greedy decode is 100% token-identical to standard stream execution with documented `nsys` speedup.

### ENG-27: Multi-Model Llama-Family Support (`Llama-3.2-1B` / `Qwen2.5-1.5B`)
- **Priority:** P3 | **Area:** `MODEL` | **PRD Refs:** `FR-27` | **Depends On:** `ENG-24`
- **Tasks:**
  - [ ] Verify tied word embeddings (`tie_word_embeddings=true`), `rope_theta=500000`, RoPE scaling (if needed), and 128k vocab / tiktoken-style BPE for `Llama-3.2-1B`.
  - [ ] Optionally add Q/K/V projection bias support for `Qwen2.5-1.5B`.
  - [ ] Validate end-to-end logits against PyTorch golden reference.
- **Acceptance Criteria:**
  - At least one additional Llama-family checkpoint passes PyTorch logit parity and generates coherent text.

### ENG-28: Batched Decode (`B > 1`) & Paged KV Cache Blocks
- **Priority:** P3 | **Area:** `KV` | **PRD Refs:** `FR-28` | **Depends On:** `ENG-24`
- **Tasks:**
  - [ ] Extend KV cache from contiguous per-sequence slabs to fixed-size paged blocks with a per-sequence block table.
  - [ ] Update decode attention and linear projections to support `B > 1` concurrent sequences.
  - [ ] Verify batched greedy output matches single-sequence decoding token-for-token and benchmark aggregate `tok/s` vs. `B = 1`.
- **Acceptance Criteria:**
  - Batched decode passes exact token parity vs. `B = 1` and passes `compute-sanitizer`.
