# PRD: LLM Inference Engine from Scratch (C++ / CUDA)

**Author:** Sharib Masum · **Date:** December 2, 2026  
**Target Hardware:** NVIDIA Tesla T4 (`sm_75`, 16 GB GDDR6, 320 GB/s peak bandwidth)  
**Target Model:** `TinyLlama-1.1B-Chat-v1.0` (Llama-2 architecture with GQA) + tiny synthetic Llama fixture for CPU CI

---

## 1. Product

> **One-liner:** *A standalone C++17/CUDA LLM inference engine I'm building from first principles—starting with one correct forward pass of a Llama-style model, then adding a KV cache, custom CUDA kernels, and INT8 quantization, benchmarked head-to-head against `llama.cpp`.*

Modern LLM serving frameworks (`llama.cpp`, `vLLM`, `TensorRT-LLM`) bundle hundreds of thousands of lines of multi-architecture loaders, graph schedulers, and hardware-specific backends. In this project, I'm stripping inference down to its core runtime mechanics on a single GPU and a single model architecture so every byte moved and every FLOP executed is explainable and measurable.

```text
HuggingFace .safetensors + config.json + tokenizer.json
        │
        ▼
  Zero-Copy Weight Loader (mmap) & Tokenizer
        │
        ▼
  Transformer Forward Pass (Embedding → 22× [RMSNorm → QKV → RoPE → KV Cache → GQA → O → SwiGLU] → LM Head)
        │
        ▼
  Custom CUDA Kernels (FP32 → FP16 → INT8 W8A16/dp4a GEMV + Fused Ops)
        │
        ▼
  Validation (vs. PyTorch FP32 Logits) & Benchmark Harness (tok/s & GB/s vs. llama.cpp)
```

**Headline measurable goals:**
1. **Correctness:** Layer-by-layer activations and final logits match PyTorch/HuggingFace FP32 within tolerance; KV-cached decoding matches uncached full-prefix recomputation token-for-token.
2. **Decode throughput & memory bandwidth:** Tokens/sec (`tok/s`) and achieved DRAM bandwidth (`GB/s`, % of Tesla T4's 320 GB/s peak) across FP32, FP16, and INT8 compared apples-to-apples against `llama.cpp` on the same GPU and model.
3. **Quantization quality:** Measured accuracy/perplexity delta between FP32, FP16, and INT8 weights.

**My build-from-one-forward-pass philosophy:**
In Phase 1, I'm intentionally avoiding KV caching, quantization, tokenizers, and kernel optimization. Its sole job is to load one real model and produce **one numerically verified forward pass** (token IDs → logits). Every later phase builds directly on that verified baseline—I won't add an optimization without verifying it against the previous phase's outputs.

**What "done" looks like, per phase** (each phase is a complete, demoable milestone on its own):

- **Phase 1 (Minimum — One Model, One Forward Pass):** Load `TinyLlama-1.1B` `.safetensors` weights and run one FP32 forward pass on CPU and on GPU (naive CUDA kernels). Final logits match PyTorch within tolerance, and greedy decoding via naive prefix recomputation generates coherent text.
- **Phase 2 (Core — Real Autoregressive Engine):** Add BPE tokenization/detokenization, a pre-allocated GPU KV cache separating prefill and decode, and sampling (greedy, temperature, top-k, top-p). Cached decode matches Phase 1 token-for-token and establishes my FP32 `tok/s` baseline.
- **Phase 3 (Full — Fast CUDA Kernels, INT8 Quantization & `llama.cpp` Benchmark):** Add FP16 activations/KV cache, per-channel INT8 weight quantization, warp-reduced vectorized CUDA GEMV + fused elementwise kernels, perplexity validation, and an apples-to-apples `tok/s` + bandwidth benchmark against `llama.cpp`.
- **Phase 4 (Stretch — Post-Benchmark):** INT4 (W4A16) group-wise quantization, CUDA Graphs for low-overhead decode, batched decode (`B > 1`), or broader Llama-family checkpoints (`Llama-3.2-1B`, `Qwen2.5-1.5B`).

---

## 2. Scope

Each phase produces a working, testable artifact before the next begins.

| Phase | Tier | Priority | What Exists When Done |
| :--- | :--- | :---: | :--- |
| **Phase 0** | Setup | P0 | CMake C++17/CUDA build, CPU-only CI, tiny 2-layer Llama fixture, PyTorch golden-logits reference script |
| **Phase 1** | **Minimum** | **P0** | **Single-model FP32 forward pass (CPU reference + naive CUDA kernels), `.safetensors` loader, PyTorch logit parity** |
| **Phase 2** | Core | P1 | GPU KV cache (prefill vs. decode), BPE tokenizer, streaming CLI, sampling (greedy/temp/top-k/top-p), FP32 `tok/s` baseline |
| **Phase 3** | Full | P2 | FP16 path, per-channel INT8 quantization, custom CUDA decode GEMV & fused ops, perplexity check, head-to-head `llama.cpp` benchmark + Nsight profile |
| **Phase 4** | Stretch | P3 | INT4 (W4A16) quantization, CUDA Graphs, batched decode / PagedAttention, additional Llama-family models |

### In Scope
- Standalone C++17 / CUDA inference runtime with zero Python runtime dependency at inference time (Python is used only for offline golden-reference generation, quantization export/validation, and plotting).
- Full Llama-2/GQA transformer forward pass from scratch: Token Embedding, RMSNorm, Linear Projections, RoPE (Rotary Position Embeddings), Causal Grouped-Query Attention (GQA) with Softmax, SwiGLU FFN, Residual Adds, LM Head.
- Direct `.safetensors` + `config.json` loading via `mmap` (zero intermediate conversion required for FP32/FP16).
- Contiguous pre-allocated GPU KV cache supporting both prefill (`T > 1`) and single-token decode (`T = 1`).
- Custom CUDA kernels written from scratch (no PyTorch/libtorch, no cuDNN/FlashAttention libraries; cuBLAS permitted only as an optional benchmark/ablation reference).
- Per-channel symmetric INT8 weight quantization with custom CUDA dequant-on-the-fly GEMV (and optional `sm_75` `__dp4a` path).
- Honest benchmark harness comparing prefill `tok/s`, decode `tok/s`, TTFT, TPOT, VRAM footprint, and achieved GB/s against `llama.cpp`.

### Non-Goals
- **Generic multi-architecture ML compiler.** Supporting arbitrary model graphs (TVM/XLA/TensorRT style) is explicitly out of scope; I cover compiler engineering separately in my `mkc` and `nanonpu` projects.
- **Training, autograd, or backward passes.** Inference only.
- **Multi-GPU / tensor parallelism / distributed serving.** Single Tesla T4 GPU only.
- **Production HTTP server / OpenAI API / continuous batching scheduler** (until Phase 4 stretch, if ever). CLI + benchmark binary only.
- **Vision/multimodal models, MoE architectures, or encoder-decoder models.** Decoder-only Llama-style transformers only.
- **Deploying an LLM onto `nanonpu` (FPGA).** My `nanonpu` FPGA project has 64 KiB BRAM and stays scoped to its MNIST classifier; this engine targets discrete CUDA GPUs.

---

## 3. Locked Decisions

I'm locking these defaults before Phase 0 so engineering stays focused. Any revisit gets a written note in [`docs/engine.md`](./engine.md).

| Topic | Decision | Why |
| :--- | :--- | :--- |
| Language & build | C++17 + CUDA + CMake (`>= 3.20`) | Gives me full control over memory layout and kernel scheduling while building cleanly in CPU-only mode on macOS/Linux CI and CUDA mode on a Tesla T4. |
| Primary target model | `TinyLlama-1.1B-Chat-v1.0` (`22` layers, `d=2048`, `32` Q heads, `4` KV heads, `d_ff=5632`, `vocab=32000`) | Real open-weights Llama-2 + GQA architecture; 4.4 GB FP32 / 2.2 GB FP16 / 1.1 GB INT8 all fit easily inside a T4's 16 GB VRAM. |
| CI / debug test model | Synthetic 2-layer Llama fixture (`d=64`, `4` Q heads, `2` KV heads, `d_ff=128`, `vocab=256`, ~150 KB) | Runs full forward-pass and KV-cache tests in `< 1s` on CPU in GitHub Actions without downloading gigabytes. |
| Weight format | Native HuggingFace `.safetensors` + `config.json` (plus compact `.q8` sidecar/binary for Phase 3 INT8) | Simple header + raw contiguous tensors (`~80` lines to parse), zero-copy `mmap`, zero conversion friction for FP32/FP16. |
| Phase 1 execution order | CPU FP32 forward pass first → Naive CUDA FP32 forward pass second | Separates transformer math bugs (RoPE layout, GQA head broadcasting, RMSNorm eps) from CUDA indexing/memory bugs. |
| Attention layout | Explicit GQA support (`n_kv_heads <= n_heads`, group size `n_heads / n_kv_heads`) from Day 1 | Handles both standard MHA (`group = 1`) and modern Llama GQA (`group = 8`) with one code path. |
| KV cache layout | Pre-allocated contiguous GPU tensor `[n_layers, 2, max_seq_len, n_kv_heads, head_dim]` | Zero per-token `cudaMalloc`; contiguous head vectors maximize coalesced reads during decode attention. |
| Quantization scheme (Phase 3) | Per-channel (row-wise) symmetric INT8 weights (`W8A16` dequant-in-kernel first; optional `W8A8` `__dp4a`) | Cuts decode weight traffic 4× vs. FP32 (2× vs. FP16) with minimal perplexity loss and simple scale math (`1` scale per output row). |
| Correctness anchor | PyTorch / HuggingFace `transformers` FP32 reference script dumping per-layer activations + logits | Lets me pinpoint the exact diverging layer/op immediately rather than debugging end-to-end gibberish. |
| Benchmark baseline | `llama.cpp` (CUDA build, same T4 GPU, same model converted to GGUF `F16` and `Q8_0`) | Industry-standard, apples-to-apples baseline for measuring how close my kernels get to a tuned production runtime. |
| Benchmark hardware | NVIDIA Tesla T4 (`sm_75`, 16 GB GDDR6, 320 GB/s peak) | Same GPU I used in my CUDA SGEMM project; supports FP32, FP16, and native INT8 `dp4a`. |

---

## 4. User Flows

These describe what running the engine looks like at each phase. CLI flags are illustrative and lock as each phase ships.

### 4.1 Phase 1 — Single-Model Forward Pass (Minimum)
1. Download `TinyLlama-1.1B` (or generate the tiny synthetic fixture) and run `scripts/golden_ref.py --prompt "The capital of France is"` to save input token IDs, per-layer reference activations, and expected FP32 logits.
2. Run the CPU forward pass:
   ```bash
   ./build/llm_forward --model models/tinyllama --backend cpu --tokens 1,450,7483,310,3444,338 --dump-logits out/cpu_logits.bin
   ```
3. Run the naive GPU forward pass:
   ```bash
   ./build/llm_forward --model models/tinyllama --backend cuda --tokens 1,450,7483,310,3444,338 --dump-logits out/cuda_logits.bin
   ```
4. The verification script compares `cpu_logits.bin` and `cuda_logits.bin` against PyTorch's reference logits, asserting max absolute error within tolerance and identical top-5 predicted token IDs.
5. Optional Phase 1 sanity demo: run a naive greedy loop (recomputing the full sequence each step) for 16 tokens to visually confirm coherent text output before writing any KV-cache code.

### 4.2 Phase 2 — Autoregressive Generation with KV Cache (Core)
1. Run interactive/CLI generation from raw text using my built-in BPE tokenizer and GPU KV cache:
   ```bash
   ./build/llm_run --model models/tinyllama --prompt "Explain how a GPU cache works:" --max-tokens 128 --temp 0.0
   ```
2. The engine tokenizes the prompt, executes a single **prefill** pass populating the KV cache, then streams **decode** tokens one by one to stdout.
3. Run the KV-cache equivalence check: asserts that greedy output over 128 tokens with KV cache is **100% token-identical** to Phase 1's uncached prefix recomputation.
4. Print end-of-run telemetry: prefill `tok/s`, decode `tok/s`, TTFT (`ms`), TPOT (`ms`), and achieved memory bandwidth (`GB/s`).

### 4.3 Phase 3 — INT8 Quantized Engine & `llama.cpp` Benchmark (Full)
1. Quantize the FP32/FP16 checkpoint offline to per-channel INT8:
   ```bash
   python scripts/quantize_int8.py --in models/tinyllama --out models/tinyllama_int8.q8
   ```
2. Run quality verification (perplexity on WikiText-2 slice + top-1 token agreement on fixed prompts) comparing FP32, FP16, and INT8.
3. Run the unified benchmark suite across precision tiers and against `llama.cpp` (`F16` and `Q8_0`):
   ```bash
   ./scripts/run_benchmarks.sh --model models/tinyllama --out bench/results/t4_tinyllama.csv
   ```
4. Generate plots comparing prefill `tok/s`, decode `tok/s`, % of T4 peak memory bandwidth (320 GB/s), and per-operator Nsight Compute latency breakdown.

---

## 5. Functional Requirements

Areas: **LOAD** = weight/config loading, **OPS** = math & CUDA kernels, **MODEL** = transformer graph & forward pass, **KV** = KV cache & prefill/decode runtime, **TOK** = tokenizer & sampling, **QUANT** = quantization, **BENCH** = verification & benchmarking, **DOC** = documentation & write-up.

### Phase 0 — Scaffold & Reference (P0)
| ID | Requirement | Pri | Area |
| :--- | :--- | :---: | :--- |
| FR-01 | CMake project builds in both CPU-only mode (`-DENABLE_CUDA=OFF`, macOS/Linux CI) and CUDA mode (`-DENABLE_CUDA=ON`, `sm_75`) with GoogleTest integrated. | P0 | BENCH |
| FR-02 | Python reference script (`scripts/golden_ref.py`) runs HuggingFace PyTorch FP32 on a given token sequence and exports input IDs, per-layer activation checkpoints (optional debug mode), and final logits as raw binary files. | P0 | BENCH |
| FR-03 | Script generates a deterministic tiny 2-layer Llama `.safetensors` + `config.json` fixture (`~150 KB`) for fast CPU-only unit and end-to-end forward-pass CI tests. | P0 | BENCH |

### Phase 1 — Single-Model Forward Pass (P0 — First Deliverable)
| ID | Requirement | Pri | Area |
| :--- | :--- | :---: | :--- |
| FR-04 | `config.json` parser loads Llama hyperparameters (`vocab_size`, `hidden_size`, `intermediate_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `max_position_embeddings`, `rms_norm_eps`, `rope_theta`, `tie_word_embeddings`). | P0 | LOAD |
| FR-05 | `.safetensors` loader parses the JSON header, validates tensor names/shapes/dtypes (`F32`, `F16`, `BF16` converted to `F32` on load in Phase 1), and memory-maps (`mmap`) weight buffers cleanly. | P0 | LOAD |
| FR-06 | CPU FP32 reference ops implemented and unit-tested individually against PyTorch: Token Embedding, RMSNorm, Matrix Multiply (`Linear`), RoPE (exact HuggingFace half-rotation convention), Causal GQA Attention + Softmax, SwiGLU (`silu(gate) * up`), Residual Add. | P0 | OPS |
| FR-07 | CPU FP32 single forward pass chains all layers + final RMSNorm + LM Head over an input sequence `[T]` and outputs logits `[T, vocab_size]` matching PyTorch within `<= 1e-4` max abs error. | P0 | MODEL |
| FR-08 | Naive CUDA FP32 kernels implement every forward-pass op on GPU (`embedding`, `rmsnorm`, `matmul`, `rope`, `causal_gqa_attention`, `swiglu`, `residual_add`) with clean device memory management (single pre-allocated scratchpad/activation arena, zero leaks). | P0 | OPS |
| FR-09 | GPU FP32 forward pass runs `TinyLlama-1.1B` end-to-end on Tesla T4 and matches PyTorch FP32 logits within `<= 1e-3` max abs error and 100% top-1 token match on validation prompts. | P0 | MODEL |

### Phase 2 — KV Cache, Tokenizer & Autoregressive Runtime (P1)
| ID | Requirement | Pri | Area |
| :--- | :--- | :---: | :--- |
| FR-10 | Pre-allocated contiguous GPU KV cache (`[n_layers, 2, max_seq_len, n_kv_heads, head_dim]`) with position offset tracking (`pos`), supporting context lengths up to `max_position_embeddings` (`2048`). | P1 | KV |
| FR-11 | Runtime cleanly separates **prefill** (`seq_len = prompt_len`, starting at `pos = 0`) and **decode** (`seq_len = 1`, attending over `0..pos` in the KV cache). | P1 | KV |
| FR-12 | KV-cache correctness test verifies that cached greedy decoding matches Phase 1 uncached full-prefix recomputation token-for-token over 128 generated tokens. | P1 | BENCH |
| FR-13 | Standalone C++ BPE tokenizer/detokenizer parses HuggingFace `tokenizer.json` (or SentencePiece `.model`) for `TinyLlama-1.1B`, handling BOS/EOS special tokens and byte-fallback UTF-8 cleanly; unit-tested against HuggingFace `AutoTokenizer`. | P1 | TOK |
| FR-14 | Sampling stage supports greedy (`temp = 0`), temperature scaling, top-k, and top-p (nucleus) sampling with deterministic seed (`--seed`) for reproducible runs. | P1 | TOK |
| FR-15 | CLI binary (`llm_run`) streams generated text to stdout and prints timing/bandwidth summary (TTFT, prefill `tok/s`, decode `tok/s`, VRAM used, achieved GB/s). | P1 | MODEL |

### Phase 3 — Custom Optimized CUDA Kernels, INT8 Quantization & Benchmarking (P2)
| ID | Requirement | Pri | Area |
| :--- | :--- | :---: | :--- |
| FR-16 | FP16 weights, activations, and KV cache execution path (with FP32 accumulation in RMSNorm, Softmax, and dot products) validated against FP32 reference. | P2 | OPS |
| FR-17 | Optimized CUDA **GEMV** kernel for `T = 1` decode projections using 128-bit vectorized loads (`float4`/`half2`), warp-shuffle reductions (`__shfl_down_sync`), and coalesced row-major access. | P2 | OPS |
| FR-18 | Optimized prefill **GEMM** kernel (tiled/warptiled SGEMM/HGEMM reusing techniques from my `sgemm-from-scratch` project) with optional `--use-cublas` flag for ablation benchmarking. | P2 | OPS |
| FR-19 | Fused CUDA decode kernels: fused Residual + RMSNorm, fused RoPE + KV-cache append, fused SwiGLU (`silu(gate) * up`), and warp-parallel single-query attention over the KV cache. | P2 | OPS |
| FR-20 | Offline per-channel symmetric **INT8 quantization** tool (`scripts/quantize_int8.py`) exports linear layer weights to `.q8` (`int8` matrix + `fp16`/`fp32` per-row scales), keeping RMSNorm weights (and optionally embeddings/LM head) in FP16/FP32. | P2 | QUANT |
| FR-21 | Custom CUDA **INT8 GEMV** kernel (W8A16 dequant-on-the-fly with packed `int32`/`int4` loads, plus optional `sm_75` `__dp4a` W8A8 variant) validated against FP32 matmul reference. | P2 | QUANT |
| FR-22 | Quality evaluation script measures perplexity on a standard WikiText-2 evaluation split (and greedy token agreement) across FP32, FP16, and INT8. | P2 | BENCH |
| FR-23 | Standardized benchmark harness compares FP32 naive, FP32+KV, FP16 optimized, INT8 custom CUDA, and `llama.cpp` (`F16`, `Q8_0`) across prompt/generation lengths, writing a versioned CSV and generating plots + Nsight Compute op breakdown. | P2 | BENCH |
| FR-24 | Technical write-up (`docs/results.md`) documents roofline analysis (320 GB/s T4 bandwidth ceiling), per-optimization speedup ladder, quantization accuracy tradeoff, and honest gap analysis vs. `llama.cpp`. | P2 | DOC |

### Phase 4 — Stretch (P3 — Strictly After Phase 3 Ships)
| ID | Requirement | Pri | Area |
| :--- | :--- | :---: | :--- |
| FR-25 | Group-wise INT4 (`W4A16`, group size 32 or 128) weight quantization and CUDA dequant GEMV, benchmarked against `llama.cpp Q4_0`. | P3 | QUANT |
| FR-26 | CUDA Graphs capture/replay for the decode step to eliminate host launch overhead. | P3 | OPS |
| FR-27 | Multi-model Llama-family compatibility tested on `Llama-3.2-1B` (RoPE theta `500000`, tied embeddings, 128k vocab) and/or `Qwen2.5-1.5B` (QKV biases). | P3 | MODEL |
| FR-28 | Batched decode (`B > 1`) with paged KV cache blocks. | P3 | KV |

---

## 6. Non-Functional Requirements

| ID | Requirement |
| :--- | :--- |
| NFR-01 | **Correctness gate before optimization:** No kernel optimization or quantization format is merged until it passes automated numeric tolerance checks against the PyTorch/FP32 reference (`<= 1e-4` CPU FP32, `<= 1e-3` GPU FP32, `<= 5e-3` FP16, documented perplexity delta for INT8). |
| NFR-02 | **CPU-only CI testability:** All weight loading, tokenizer, config parsing, CPU reference ops, and tiny-model forward-pass tests build and pass in GitHub Actions without a GPU. |
| NFR-03 | **Memory safety & zero leaks:** Every new CUDA kernel is checked with `compute-sanitizer --tool memcheck` and `--tool racecheck` on the tiny fixture before running full-model benchmarks. |
| NFR-04 | **Zero dynamic allocation in the hot loop:** After model load and KV cache initialization, the prefill/decode loop performs zero `malloc`/`cudaMalloc` calls. |
| NFR-05 | **Benchmark hygiene:** Every reported benchmark uses explicit warm-up runs, reports median + p95 across repeated trials, and logs GPU model, driver, CUDA/`nvcc` versions, `llama.cpp` commit hash, and exact prompt/gen lengths in the CSV header. |
| NFR-06 | **Roofline-grounded performance targets (revisit after Phase 2):** Phase 3 INT8 decode achieves **>= 55% of T4 theoretical DRAM bandwidth (`>= 175 GB/s`, ~150+ tok/s on `TinyLlama-1.1B`)** and comes within a documented, Nsight-explained margin of `llama.cpp Q8_0`. |
| NFR-07 | **Determinism:** Greedy decoding (`temp = 0`) and seeded sampling (`--seed`) produce reproducible token sequences across runs. |
| NFR-08 | **Reproducibility:** `scripts/setup.sh` and `README.md` document exact model download commands, `llama.cpp` build flags, and toolchain versions so a fresh T4 host reproduces every table and plot. |
| NFR-09 | **Living documentation:** I update `docs/engine.md` in the same PR/commit as each phase, recording tensor layouts, RoPE conventions, quantization math, and gotchas hit. |

---

## 7. Architecture

### 7.1 High-Level System Components

```mermaid
flowchart TD
    A[".safetensors / .q8 Weights + config.json"] --> B["Weight Loader (mmap + GPU Upload)"]
    C["Prompt Text + tokenizer.json"] --> D["BPE Tokenizer"]
    D -->|"Token IDs [T]"| E["Runtime Controller (Prefill / Decode Loop)"]
    B -->|"ModelWeights (GPU)"| F["Transformer Engine"]
    E --> F
    F <-->|"Read/Write K,V at pos"| G["Pre-allocated GPU KV Cache"]
    F -->|"Op Dispatch"| H["Backend Ops (CPU FP32 Ref / CUDA FP32 / CUDA FP16 / CUDA INT8)"]
    F -->|"Logits [vocab_size]"| I["Sampler (Greedy / Temp / Top-K / Top-P)"]
    I -->|"Next Token ID"| E
    I -->|"Detokenized Text"| J["CLI Stream / Benchmark Telemetry"]
```

### 7.2 Single Transformer Layer Forward Pass (Llama-2 / GQA)

For input hidden state `x` of shape `[T, d_model]` (`T = prompt_len` in prefill, `T = 1` in decode) at layer `l`:

```text
1. h       = RMSNorm(x, w_attn_norm)                           # [T, d]
2. Q       = Linear(h, W_q)                                    # [T, n_heads * head_dim]
   K       = Linear(h, W_k)                                    # [T, n_kv_heads * head_dim]
   V       = Linear(h, W_v)                                    # [T, n_kv_heads * head_dim]
3. Q, K    = ApplyRoPE(Q, K, positions = pos .. pos + T - 1)   # HF half-split rotary convention
4. KV_Cache[l].K[pos : pos+T] = K                              # Phase 2+ (Phase 1 uses K, V directly)
   KV_Cache[l].V[pos : pos+T] = V
5. AttnOut = CausalGQA(Q, K_all, V_all)                        # repeat/index kv_head = q_head / (n_heads / n_kv_heads)
6. x       = x + Linear(AttnOut, W_o)                          # Residual connection 1
7. h2      = RMSNorm(x, w_ffn_norm)                            # [T, d]
8. gate    = Linear(h2, W_gate)                                # [T, d_ff]
   up      = Linear(h2, W_up)                                  # [T, d_ff]
   ffn_mid = SiLU(gate) * up                                   # SwiGLU elementwise
9. x       = x + Linear(ffn_mid, W_down)                       # Residual connection 2
```

After `n_layers` blocks:
```text
10. x_norm = RMSNorm(x, w_final_norm)                          # [T, d]
11. logits = Linear(x_norm[last_pos], W_lm_head)               # [vocab_size]
```

> **Critical RoPE Gotcha:** HuggingFace Llama checkpoints use **half-split RoPE** (`(x[i], x[i + head_dim/2])`), whereas `llama.cpp`/original Meta checkpoints use **interleaved RoPE** (`(x[2i], x[2i+1])`). Because I load HuggingFace `.safetensors` directly, I'm locking to **half-split RoPE** and verifying it with an isolated unit test against `transformers.models.llama.modeling_llama.apply_rotary_pos_emb`.

### 7.3 Why Decode Optimization Focuses on Memory Bandwidth (Roofline)

For `TinyLlama-1.1B` (`1.10B` params) on a Tesla T4 (`320 GB/s` DRAM bandwidth, `8.1 TFLOP/s` FP32):

| Precision | Bytes Read per Decode Token (Weights) | Theoretical Bandwidth Ceiling (`320 GB/s`) | Realistic Ceiling (~75–80% BW) | Bottleneck |
| :--- | :---: | :---: | :---: | :--- |
| **FP32** (Phase 1/2) | `~4.40 GB` | `~72 tok/s` | `~55–60 tok/s` | DRAM bandwidth |
| **FP16** (Phase 3a) | `~2.20 GB` | `~145 tok/s` | `~110–120 tok/s` | DRAM bandwidth |
| **INT8** (Phase 3b) | `~1.10 GB` | `~290 tok/s` | `~180–230 tok/s` | DRAM bandwidth + kernel launch overhead |
| **INT4** (Phase 4 stretch) | `~0.55 GB` | `~580 tok/s` | `~300–400 tok/s` | Launch overhead (needs CUDA Graphs) |

At `T = 1`, every weight matrix is multiplied by a single vector (`GEMV`), giving arithmetic intensity `~0.5` FLOP/byte in FP32 and `~2.0` FLOP/byte in INT8—far below the T4's ridge point. Thus, **shrinking weight bytes (INT8) + saturating coalesced 128-bit memory loads + fusing small elementwise ops** dominates decode speedup.

---

## 8. Data Contracts

Formats below lock as their respective phases are implemented; any change updates this section and `docs/engine.md` in the same commit.

### 8.1 Model Config (`ModelConfig`)
Parsed directly from HuggingFace `config.json`:
```cpp
struct ModelConfig {
  int vocab_size;              // 32000 (TinyLlama-1.1B)
  int hidden_size;             // 2048
  int intermediate_size;       // 5632
  int num_hidden_layers;       // 22
  int num_attention_heads;     // 32
  int num_key_value_heads;     // 4  (head_dim = hidden_size / num_attention_heads = 64)
  int max_position_embeddings; // 2048
  float rms_norm_eps;          // 1e-5f
  float rope_theta;            // 10000.0f
  bool tie_word_embeddings;    // false (TinyLlama), true (Llama-3.2-1B)
};
```

### 8.2 Quantized Checkpoint Format (`.q8`, Phase 3)
Simple, self-describing little-endian binary format (`mmap`-friendly, 64-byte aligned tensor payloads):
```text
[Magic: "LLMQ8\0\0\0" (8B)]
[Version: uint32 (4B)] [HeaderJSONLen: uint64 (8B)]
[HeaderJSON: ModelConfig + tensor directory {name, dtype (Q8_0_ROW | F16 | F32), shape, data_offset, scale_offset}]
[Zero-padding to 64B alignment]
[Tensor Payloads: int8 weights [out_dim, in_dim] row-major + fp16/fp32 per-row scales [out_dim]]
```
Quantization formula per output row `r`:
```text
scale[r] = max_c(|W[r, c]|) / 127.0f      (if max == 0, scale[r] = 1.0f)
W_q[r, c] = clamp(round(W[r, c] / scale[r]), -127, 127)   # int8
Dequant:   W_hat[r, c] = float(W_q[r, c]) * scale[r]
```

### 8.3 Golden Reference Dump (Phase 0/1)
Written by `scripts/golden_ref.py`:
- `prompt_tokens.bin`: `int32[T]`
- `logits_ref.bin`: `float32[T, vocab_size]` (or `float32[vocab_size]` for last position)
- Optional debug directory `layer_dumps/`: `embed.bin`, `layer_0_post_attn.bin`, `layer_0_out.bin`, ..., `final_norm.bin` for binary-searching any numerical mismatch in seconds.

### 8.4 Benchmark CSV Output (Phase 2/3)
Metadata comment block at top of file (`# gpu, driver, cuda, nvcc, model, llama_cpp_commit, date`), followed by:
```text
engine,variant,precision,prompt_len,gen_len,ttft_ms_median,prefill_tok_s,decode_tok_s_median,decode_tok_s_p95,eff_bw_gb_s,pct_peak_bw,vram_mb,ppl_wikitext2
```

---

## 9. Risks and Fallback Ladder

| Risk | Plan A | Plan B | Plan C |
| :--- | :--- | :--- | :--- |
| **Phase 1 logits don't match PyTorch** | Compare layer-by-layer dumps (`embed` → `rmsnorm` → `rope` → `attn` → `swiglu`) on the tiny 2-layer fixture to isolate the exact op | Check the 3 classic Llama bugs first: RoPE half-split vs. interleaved, causal mask `-inf` vs. `0`, GQA KV-head index mapping | Validate each op independently in FP64 on CPU to rule out accumulation drift |
| **BPE tokenizer edge cases differ from HuggingFace** | Unit-test 50+ diverse prompts (spaces, punctuation, UTF-8, chat template, BOS/EOS) directly against `AutoTokenizer` | Support exact `TinyLlama` SentencePiece BPE rules only (skip general Tiktoken/GPT-2 quirks) | Allow passing pre-tokenized IDs via CLI while fixing edge-case merge rules |
| **Custom CUDA INT8 GEMV trails `llama.cpp Q8_0`** | Profile with Nsight Compute (`dram__throughput`, warp stall reasons, occupancy); tune vectorized `int4` loads and rows-per-block | Compare custom kernel vs. cuBLAS/cuBLASLt to isolate launch overhead vs. bandwidth efficiency | Publish honest gap analysis (e.g., `llama.cpp` fused QKV / `dp4a` / CUDA Graphs) and document exact bottleneck |
| **Per-channel INT8 hurts perplexity noticeably** | Keep RMSNorms, embeddings, and LM head in FP16; quantize only the 7 transformer linear projections per layer | Switch to group-wise INT8 (e.g., group size 128 or 64) for outlier rows | Report exact perplexity delta transparently alongside FP16 results |
| **Kernel launch overhead dominates 1B decode** | Fuse Residual+RMSNorm, RoPE+KV-write, and SwiGLU; fuse Q/K/V and Gate/Up projections where helpful | Add CUDA Graphs capture for the decode loop (pull forward from Phase 4) | Measure and report kernel launch latency separately via Nsight Systems |
| **Scope creep into a generic compiler or serving stack** | Lock strictly to Llama architecture + CLI/benchmark binary until Phase 3 ships | Cut Phase 4 entirely; ship Phase 1–3 with full benchmarks and write-up | Ship Phase 1–2 + FP16/INT8 GEMV if time-constrained, clearly scoping future work |

**Top 3 Risks I'm Guarding Against:**
1. **Debugging end-to-end without layer checkpoints.** I won't debug a 22-layer transformer from final gibberish—I'll lock Phase 1 with per-op unit tests and per-layer activation diffs on the 2-layer fixture first.
2. **Optimizing before correctness is locked.** I won't write fused or quantized CUDA kernels until my naive FP32 GPU forward pass and KV cache match PyTorch token-for-token.
3. **Unfair `llama.cpp` benchmarks.** I'll enforce identical GPU clocks/warmup, identical prompt/gen lengths, and matching KV cache precision where applicable, reporting `F16 vs F16` and `INT8 vs Q8_0` side-by-side honestly.

---

## 10. Compute and Tooling

| Tool / Resource | Role |
| :--- | :--- |
| **C++17 & CMake (`>= 3.20`)** | Core runtime build (CPU-only and CUDA targets) |
| **CUDA Toolkit & `nvcc` (`>= 12.0`)** | Compiles custom kernels for Tesla T4 (`sm_75`) |
| **NVIDIA Tesla T4 (`16 GB`, `320 GB/s`)** | Primary GPU for bring-up, profiling, and benchmarking |
| **PyTorch + HuggingFace `transformers`** | Offline golden reference (`scripts/golden_ref.py`), tokenizer test oracle, perplexity check |
| **`llama.cpp` (CUDA backend)** | Head-to-head speed and bandwidth baseline (`F16`, `Q8_0`) |
| **GoogleTest (`v1.14.0`)** | CPU-only unit tests (loader, tokenizer, ops, tiny forward pass) + GPU tests |
| **`compute-sanitizer`** | Memory (`memcheck`) and synchronization (`racecheck`) verification |
| **Nsight Compute (`ncu`) & Nsight Systems (`nsys`)** | Achieved DRAM bandwidth, kernel occupancy, and host launch-overhead profiling |
| **GitHub Actions** | Automated CPU-only build + unit/forward-pass tests on every push |
| **Python + `matplotlib`** | Roofline and benchmark comparison plots |

---

## 11. Milestones and Build Order

```mermaid
flowchart LR
    M0["Phase 0 (M0)<br/>Build, CI, Tiny Fixture,<br/>PyTorch Golden Ref"] --> M1A["Phase 1a (M1a)<br/>CPU FP32 Loader &<br/>Single Forward Pass"]
    M1A --> M1B["Phase 1b (M1b)<br/>Naive CUDA FP32<br/>Single Forward Pass"]
    M1B --> M2["Phase 2 (M2)<br/>GPU KV Cache, BPE Tokenizer,<br/>Sampling & FP32 Baseline"]
    M2 --> M3A["Phase 3a (M3a)<br/>FP16 Path & Vectorized<br/>CUDA GEMV / Fused Ops"]
    M3A --> M3B["Phase 3b (M3b)<br/>INT8 Quantization, PPL Check<br/>& llama.cpp Benchmark"]
    M3B -.-> M4["Phase 4 (Stretch)<br/>INT4, CUDA Graphs,<br/>Batching, More Models"]
```

### Gate Checklist

- **Phase 0 Gate (Scaffold):** `cmake -DENABLE_CUDA=OFF` builds and passes CI; `scripts/golden_ref.py` generates the tiny 2-layer Llama fixture and exports PyTorch reference logits.
- **Phase 1a Gate (CPU Forward Pass):** Engine loads `.safetensors` + `config.json` and runs a full CPU FP32 forward pass on both the tiny fixture (in CI) and `TinyLlama-1.1B`, matching PyTorch logits within `<= 1e-4` max abs error.
- **Phase 1b Gate (GPU Forward Pass — First Major Milestone):** Naive CUDA FP32 forward pass runs `TinyLlama-1.1B` on Tesla T4, passes `compute-sanitizer`, matches PyTorch logits within `<= 1e-3` max abs error, and generates identical greedy tokens via uncached prefix recomputation.
- **Phase 2 Gate (Core Autoregressive Engine):** GPU KV cache + BPE tokenizer + sampler stream text interactively from raw prompts; cached greedy decode is 100% token-identical to Phase 1 over 128 tokens; FP32 `tok/s` and `GB/s` baseline recorded.
- **Phase 3 Gate (Full Deliverable):** FP16 + per-channel INT8 custom CUDA kernels pass numeric and WikiText-2 perplexity checks; head-to-head CSV + plots vs. `llama.cpp` (`F16`, `Q8_0`) and Nsight Compute op breakdown published in `docs/results.md`.

---

## 12. Repository Layout and Documentation

I'm organizing this repository with the following layout:

| Path | Contents |
| :--- | :--- |
| `src/core/` | `config.hpp/.cpp` (`config.json`), `safetensors.hpp/.cpp` (`mmap` loader), `tensor.hpp`, `tokenizer.hpp/.cpp` |
| `src/ops/cpu/` | Reference FP32 ops (`rmsnorm`, `matmul`, `rope`, `attention`, `swiglu`, `embedding`) |
| `src/ops/cuda/` | Naive FP32 kernels (Phase 1), FP16 + vectorized GEMV + fused ops + INT8 kernels (Phase 3) |
| `src/model/` | `llama.hpp/.cpp` (layer graph, forward pass, KV cache, activation arena), `sampler.hpp/.cpp` |
| `src/cli/` | `llm_forward.cpp` (Phase 1 forward-pass binary), `llm_run.cpp` (Phase 2+ interactive CLI) |
| `bench/` | C++/CUDA timing harness, `llama.cpp` runner script, plotting script, `results/` CSVs |
| `scripts/` | `golden_ref.py`, `make_tiny_fixture.py`, `quantize_int8.py`, `eval_ppl.py`, `setup.sh` |
| `tests/` | GoogleTest suite (config, safetensors, tokenizer, per-op parity, tiny forward pass, KV cache parity) |
| `docs/` | `prd.md`, `ticket.md`, `engine.md` (architecture, layouts, gotchas), `results.md` (tables, roofline, Nsight analysis) |

**My documentation rule:** I update [`docs/engine.md`](./engine.md) in the same commit as every completed phase—documenting tensor shapes, memory layouts, numeric tolerances, and bugs resolved so anyone reading the repo can understand the engine without digging through every kernel.
