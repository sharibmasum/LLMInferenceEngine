# LLM Inference Engine from Scratch (C++17 / CUDA)

I'm building a standalone **C++17 / CUDA LLM inference engine from first principles**, targeting [`TinyLlama-1.1B-Chat-v1.0`](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) (Llama-2 architecture with Grouped-Query Attention) on an **NVIDIA Tesla T4** (`sm_75`, 16 GB GDDR6, 320 GB/s peak DRAM bandwidth).

Modern serving stacks (`llama.cpp`, `vLLM`, `TensorRT-LLM`) span hundreds of thousands of lines across dozens of architectures and backends. I wanted to strip transformer inference down to its core runtime mechanics on a single GPU and a single architecture so I can reason about, profile, and measure every byte transferred and every FLOP executed—with **zero Python runtime dependencies** at inference time.

---

## Architecture Overview

```text
HuggingFace .safetensors + config.json + tokenizer.json
        │
        ▼
  Zero-Copy Weight Loader (mmap) & Standalone C++ BPE Tokenizer
        │
        ▼
  Llama-2 / GQA Forward Pass
  (Embedding → 22× [RMSNorm → QKV → Half-Split RoPE → KV Cache → GQA → O → SwiGLU] → LM Head)
        │
        ▼
  Custom CUDA Kernels (FP32 → FP16 → Per-Channel INT8 W8A16/dp4a GEMV + Fused Ops)
        │
        ▼
  PyTorch FP32 Logit Verification & Head-to-Head Benchmark vs. llama.cpp
```

### Engineering Principles
1. **One verified forward pass first:** I'm deliberately deferring KV caching, quantization, tokenizers, and kernel optimizations until I have a single FP32 forward pass verified layer-by-layer against PyTorch/HuggingFace (`<= 1e-4` CPU, `<= 1e-3` GPU).
2. **Memory-safety & correctness gates:** Every CUDA kernel is verified against a CPU reference and checked with `compute-sanitizer` (`memcheck` and `racecheck`) before optimization or full-model benchmarking.
3. **Zero dynamic allocation in the hot loop:** After model load and KV cache initialization, prefill and decode run strictly out of pre-allocated contiguous arenas.
4. **Roofline-driven optimization:** Single-token decode (`T = 1`) is overwhelmingly DRAM-bandwidth bound on a Tesla T4, so my optimization plan targets weight footprint reduction (FP16 → INT8), coalesced 128-bit vectorized loads, warp-shuffle reductions, and op fusion:

| Precision | Weight Bytes / Decode Token | T4 Theoretical Ceiling (`320 GB/s`) | Realistic Target (~75–80% BW) | Primary Bottleneck |
| :--- | :---: | :---: | :---: | :--- |
| **FP32** (Phase 1–2) | `~4.40 GB` | `~72 tok/s` | `~55–60 tok/s` | DRAM bandwidth |
| **FP16** (Phase 3a) | `~2.20 GB` | `~145 tok/s` | `~110–120 tok/s` | DRAM bandwidth |
| **INT8** (Phase 3b) | `~1.10 GB` | `~290 tok/s` | `~180–230 tok/s` | DRAM bandwidth + launch overhead |
| **INT4** (Phase 4 stretch) | `~0.55 GB` | `~580 tok/s` | `~300–400 tok/s` | Launch overhead (CUDA Graphs) |

---

## Build Roadmap & Progress

| Phase | Milestone | Scope | Status |
| :--- | :--- | :--- | :---: |
| **Phase 0** | Setup & Reference | CMake C++17/CUDA build, CPU-only GitHub Actions CI, synthetic 2-layer Llama fixture, PyTorch golden-logits exporter | Complete |
| **Phase 1** | One Model, One Forward Pass | `config.json` + zero-copy `mmap` `.safetensors` loader, CPU FP32 ops & forward pass, naive CUDA FP32 kernels, PyTorch logit parity (`3.71e-5` max err on T4 `TinyLlama-1.1B`) | Complete |
| **Phase 2** | Autoregressive Engine | Contiguous GPU KV cache (128/128 token parity on T4), standalone C++ BPE tokenizer (55/55 HF match), sampling (greedy/temp/top-k/top-p), streaming `llm_run` CLI, FP32 baseline (`15.99 tok/s`, `66.20 GB/s`) | Complete |
| **Phase 3a** | FP16 & Custom CUDA Kernels | FP16 weights/KV (`2.08 GB` VRAM), 128-bit vectorized decode GEMV (`71.9%–87.0%` T4 peak), `64×64×16` tiled prefill GEMM, fused decode kernels (`355 → 267` launches/tok), **`101.39 tok/s`** (`6.34×` over Phase 2, **`+10.2%` over cuBLAS on decode**) | Complete |
| **Phase 3b** | INT8, Perplexity & `llama.cpp` | Offline per-row INT8 `.q8` quantizer + `mmap` loader (`ENG-20` done), custom CUDA INT8 GEMV (`W8A16`), WikiText-2 PPL eval, head-to-head `llama.cpp` benchmark + Nsight Compute analysis | In Progress |
| **Phase 4** | Stretch | Group-wise INT4 (`W4A16`), CUDA Graphs decode capture, batched decode / paged KV cache, `Llama-3.2-1B` / `Qwen2.5-1.5B` | Post-Phase 3 |

---

## Documentation

- **[`docs/prd.md`](docs/prd.md)** — Product requirements, locked architectural decisions, data contracts, roofline model, and risk fallbacks.
- **[`docs/ticket.md`](docs/ticket.md)** — Full 28-ticket engineering breakdown (`ENG-01` → `ENG-28`) with dependencies, task checklists, and phase gate criteria.
- **[`docs/engine.md`](docs/engine.md)** — Living technical notes covering tensor shapes, RoPE convention, memory layouts, numeric tolerances, and resolved bugs.
- **[`docs/results.md`](docs/results.md)** — Speedup ladder, T4 roofline plots, WikiText-2 perplexity numbers, Nsight Compute breakdown, and comparison against `llama.cpp`.

---

## Repository Layout

```text
.
├── .github/workflows/   # CPU-only CI pipeline (macOS/Linux builds + unit/parity tests)
├── bench/               # Timing harness, llama.cpp runner, plotting scripts, results/ CSVs
├── docs/                # PRD, engineering tickets, living engine notes, benchmark write-up
├── scripts/             # Golden ref exporter, tiny CI fixture, INT8 quantizer, PPL eval, setup
├── src/
│   ├── cli/             # llm_forward (Phase 1 forward-pass CLI) and llm_run (Phase 2+ streaming CLI)
│   ├── core/            # ModelConfig parser, mmap safetensors/q8 loaders, Tensor, BPE tokenizer
│   ├── model/           # Llama layer graph, KV cache, activation arena, sampler
│   └── ops/
│       ├── cpu/         # FP32 reference operators (RMSNorm, MatMul, RoPE, GQA, SwiGLU, Embedding)
│       └── cuda/        # Naive FP32, FP16, vectorized GEMV, tiled GEMM, fused ops, INT8 kernels
└── tests/               # GoogleTest suite & synthetic 2-layer Llama CI fixtures
```
