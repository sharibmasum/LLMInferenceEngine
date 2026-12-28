# Benchmark Results & Roofline Analysis

Here I track my end-to-end throughput, achieved DRAM bandwidth, WikiText-2 perplexity, and Nsight profiling analysis on an **NVIDIA Tesla T4** across Phases 2 and 3. Raw CSV outputs and generated charts live under [`bench/results/`](../bench/results/).

> **Verification status:** Phase 2 (`t4_phase2_fp32.csv`) and Phase 3a (`t4_phase3a_fp16.csv` + `bench_gemv` + `--use-cublas`/`--no-fusion` ablations) are measured directly on Tesla T4. Phase 3b INT8 (`W8A16` / `__dp4a`), 1.1B WikiText-2 perplexity, `llama.cpp` head-to-head runs, and Nsight Compute/Systems captures are implemented and CI-tested locally, with T4 execution cells marked *Pending T4 run* until executed on Colab T4.

---

## 1. Hardware & Toolchain Environment

- **GPU:** NVIDIA Tesla T4 (`sm_75`, 16 GB GDDR6, `320 GB/s` peak DRAM bandwidth, `8.1 TFLOP/s` FP32, `65 TFLOP/s` FP16 Tensor Core)
- **Model:** `TinyLlama-1.1B-Chat-v1.0` (`22` layers, `hidden_size=2048`, `32` Q heads, `4` KV heads, `head_dim=64`, `intermediate_size=5632`, `vocab_size=32000`; HuggingFace `.safetensors` for FP32/FP16, custom 64B-aligned `.q8` for INT8, GGUF `F16` & `Q8_0` for `llama.cpp`)
- **Driver / CUDA / `nvcc`:** Driver `580.82.07`, CUDA / `nvcc` `release 13.0` (`sm_75`)
- **Timing protocol:**
  - Phase 2 / 3a single-workload baselines (`llm_run`, `p=9, g=128`, `--temp 0.0 --no-eos`): `1` warmup + `3` CUDA-event timed trials (`cudaEventElapsedTime`).
  - Phase 3b multi-workload matrix (`bench_engine` & `llama-bench` via `scripts/run_benchmarks.sh`): `2` warmup runs + `7` timed trials across `p=32/g=128`, `p=128/g=256`, and `p=512/g=128`, reporting median and p95 latency/throughput in PRD Section 8.4 CSV format.
- **`llama.cpp` Commit:** *Logged automatically in `# gpu=..., llama_cpp_commit=<sha>` once `scripts/run_benchmarks.sh` executes on Tesla T4.*

---

## 2. Speedup Ladder (`TinyLlama-1.1B-Chat-v1.0`)

### End-to-End Decode & Prefill Matrix

| Variant | Precision | Prefill (`tok/s`) | Decode Median (`tok/s`) | Decode p95 (`tok/s`) | Achieved BW (`GB/s`) | % of T4 Peak (`320 GB/s`) | VRAM (`MB`) | WikiText-2 PPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| My Engine — Naive CUDA + KV Cache (Phase 2, `t4_phase2_fp32.csv`) | `fp32` | `35.28` | `15.99` | `16.24` | `66.20` | `20.69%` | `4233.04` | *Pending T4 run* |
| My Engine — Vectorized GEMV/GEMM + Fused Decode (Phase 3a ablation) | `fp32` | `95.26` | `58.07` | — | `240.50` | `75.16%` | `4233.04` | *Pending T4 run* |
| My Engine — FP16 + Vectorized GEMV + Fused Ops (Phase 3a, `t4_phase3a_fp16.csv`) | `fp16` | `64.75` | **`101.39`** | **`101.79`** | **`209.94`** | **`65.61%`** | **`2126.11`** | *Pending T4 run* |
| My Engine — FP16 + Unfused Decode (Phase 3a `--no-fusion` ablation) | `fp16` | — | `100.43` | — | — | — | `2126.11` | — |
| My Engine — FP16 + Fused Ops + `--use-cublas` (Phase 3a ablation) | `fp16` | `81.89` | `91.97` | — | `190.43` | `59.51%` | `2126.11` | — |
| My Engine — Custom INT8 `W8A16` + Fused Decode (`phase3b_int8_w8a16_cuda`) | `int8` | *Pending T4 run* | *Pending T4 run* | *Pending T4 run* | *Pending T4 run* | *Pending T4 run* | *Pending T4 run* | *Pending T4 run* |
| My Engine — Custom INT8 `W8A8` `--use-dp4a` (`phase3b_int8_dp4a_cuda`) | `int8` | *Pending T4 run* | *Pending T4 run* | *Pending T4 run* | *Pending T4 run* | *Pending T4 run* | *Pending T4 run* | *Pending T4 run* |
| `llama.cpp` CUDA Baseline (`llama-bench -ngl 99 -fa 0`) | `f16` | *Pending T4 run* | *Pending T4 run* | *Pending T4 run* | *Pending T4 run* | *Pending T4 run* | *Pending T4 run* | *Pending T4 run* |
| `llama.cpp` CUDA Baseline (`llama-bench -ngl 99 -fa 0`) | `q8_0` | *Pending T4 run* | *Pending T4 run* | *Pending T4 run* | *Pending T4 run* | *Pending T4 run* | *Pending T4 run* | *Pending T4 run* |

*Note: Phase 1b uncached naive FP32 forward pass (`"The capital of France is"`, `seq_len=6`) ran in `264.41 ms` (`4196.35 MiB` weights + `4.59 MiB` arena, `max_abs_err = 3.71e-5` vs. PyTorch FP32).*

### Standalone `bench_gemv` Microbenchmark (Tesla T4, `320 GB/s` Peak)

Measured directly on `TinyLlama-1.1B` linear projection shapes (`T = 1` decode):

| Projection | Shape `[N, K]` | FP16 Achieved BW (`GB/s`) | % of T4 Peak (`320 GB/s`) | INT8 `W8A16` / `__dp4a` |
| :--- | :---: | :---: | :---: | :---: |
| `k_proj` / `v_proj` | `[256, 2048]` | `278.37` | `86.99%` | *Pending T4 run* |
| `q_proj` / `o_proj` | `[2048, 2048]` | `230.01` | `71.88%` | *Pending T4 run* |
| `gate_proj` / `up_proj` | `[5632, 2048]` | `260.22` | `81.32%` | *Pending T4 run* |
| `down_proj` | `[2048, 5632]` | `257.99` | `80.62%` | *Pending T4 run* |
| `lm_head` | `[32000, 2048]` | `267.13` | `83.48%` | *Pending T4 run* (kept FP16 by default) |

---

## 3. Roofline Analysis (`320 GB/s` Tesla T4 Ceiling)

On a Tesla T4 (`320 GB/s` DRAM bandwidth, `8.1 TFLOP/s` FP32, `65 TFLOP/s` FP16 Tensor Core), the compute-to-memory **ridge points** are:

$$\text{Ridge}_{\text{FP32}} = \frac{8100\text{ GFLOP/s}}{320\text{ GB/s}} = 25.3\text{ FLOP/Byte}, \qquad \text{Ridge}_{\text{FP16 TC}} = \frac{65000\text{ GFLOP/s}}{320\text{ GB/s}} = 203.1\text{ FLOP/Byte}$$

During single-token autoregressive decode (`T = 1`), every linear projection reduces to a matrix-vector multiply (`GEMV`) with `2` FLOPs per weight parameter (`~2.07 GFLOP` across `TinyLlama-1.1B`), giving low arithmetic intensity well left of the ridge point:

| Precision Tier | Decode Weight Bytes / Token | KV Read Bytes / Token (`avg_ctx = 128`) | Decode Arithmetic Intensity | Theoretical Ceiling (`320 GB/s`) | Measured / Target Regime |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **FP32** | `~4.14 GB` | `~0.045 GB` | `~0.50 FLOP/B` | `~76 tok/s` | Phase 2 naive: `15.99 tok/s` (`20.69%` BW) → Phase 3a opt: `58.07 tok/s` (`75.16%` BW) |
| **FP16** | `~2.07 GB` | `~0.023 GB` | `~1.00 FLOP/B` | `~153 tok/s` | Phase 3a fused: `101.39 tok/s` (`65.61%` BW, `6.34×` over Phase 2) |
| **INT8 (`W8A16`, FP16 `lm_head`)** | `~1.10 GB` | `~0.023 GB` | `~1.88 FLOP/B` | `~285 tok/s` | Target `>= 55%` BW (`>= 175 GB/s`, `~155+ tok/s`) |

### Key Measured Observations

1. **Coalesced 128-bit loads & warp-shuffle reductions unlock 3.63× within FP32:** Replacing the Phase 2 `16×16` 2D matmul (`15.99 tok/s`, `66.20 GB/s`) with `float4` 128-bit loads (`gemv_f32`), 2-row-per-warp input reuse for `N >= 1024`, and 4-warp cooperative reductions for small `N < 1024` (`k_proj`/`v_proj`) raises FP32 decode throughput to **`58.07 tok/s`** (`240.50 GB/s` = `75.16%` of T4 peak).
2. **Halving weight bytes (FP32 → FP16) nearly doubles decode speed:** Moving weights and KV cache to IEEE-754 FP16 cuts VRAM from `4233.04 MiB` (`4196.35 MiB` weights + `5.93 MiB` KV + `30.76 MiB` arena) to `2126.11 MiB` (`2098.18 MiB` weights + `2.96 MiB` KV + `24.97 MiB` arena), reduces TTFT from `255.13 ms` to `139.00 ms`, and pushes decode to **`101.39 tok/s`** (`209.94 GB/s` = `65.61%` peak, `p95 = 101.79 tok/s`).
3. **Why custom `M = 1` GEMV beats cuBLAS on decode (`+10.2%`) while cuBLAS wins prefill:** On single-token FP16 decode (`M = 1`), my custom 128-bit `float4`/half2 GEMV (`101.39 tok/s`, `209.94 GB/s`) beats `--use-cublas` (`91.97 tok/s`, `190.43 GB/s`) by **`+10.2%`** because it avoids cuBLAS dispatch heuristics and uses shape-specialized row/warp mappings for `[256, 2048]` and `[5632, 2048]`. Conversely, at `T = 9` prefill (`M > 1`), cuBLAS Tensor Core GEMM achieves lower TTFT (`109.91 ms` vs. `139.00 ms`) than my scalar-widened `64×64×16` `tiled_gemm_kernel`.
4. **Why fusion matters more as weight bytes shrink:** Fusing Residual+RMSNorm, RoPE+KV-append, vectorized SwiGLU, and warp-parallel GQA decode attention cuts kernel launches from `355` → `267` per token (`-24.8%`). At FP16 (`9.96 ms/tok` unfused → `9.86 ms/tok` fused), weight DRAM reads still dominate; once INT8 halves linear layer weight bytes again (`~2.07 GB` → `~1.10 GB`), fixed launch overhead and small elementwise kernels become a larger fraction of step time.
5. **Context-length sensitivity (`p=32/g=128`, `p=128/g=256`, `p=512/g=128`):** As accounted for in `bench/bench_stats.hpp` (`estimate_decode_step_bytes`), KV-cache reads grow linearly with `avg_ctx = prompt_len + 0.5 * gen_len`. For `TinyLlama-1.1B` in FP16/INT8 (`kv_dim = 256`, `22` layers), KV reads scale from `~3.0 MB/tok` (`avg_ctx = 136`) up to `~12.6 MB/tok` (`avg_ctx = 576`)—small relative to `1.10 GB` of weights, but measurable if decode attention lacks online warp-parallel softmax (`gqa_decode_attention`).

When `scripts/run_benchmarks.sh` executes on T4, `bench/plot_results.py` generates:
- `bench/results/plots/decode_tok_s_comparison.png` — grouped median/p95 decode `tok/s` across workloads vs. `llama.cpp`.
- `bench/results/plots/roofline_t4_bandwidth.png` — log-log T4 roofline (`320 GB/s`, `8.1 TFLOP/s` FP32, `65 TFLOP/s` FP16 TC) alongside achieved `GB/s` bars and the `175 GB/s` (`55%`) INT8 target line.
- `bench/results/plots/per_op_latency_breakdown.png` — Nsight Compute per-operator step duration (`us`) and DRAM throughput (`%`).
