# Benchmark Results & Roofline Analysis

Here I track my end-to-end throughput, achieved DRAM bandwidth, WikiText-2 perplexity, and Nsight profiling numbers on an **NVIDIA Tesla T4** as Phases 2 and 3 ship. All raw CSV runs live under [`bench/results/`](../bench/results/).

---

## 1. Hardware & Toolchain Environment

- **GPU:** NVIDIA Tesla T4 (`sm_75`, 16 GB GDDR6, `320 GB/s` peak DRAM bandwidth, `8.1 TFLOP/s` FP32)
- **Model:** `TinyLlama-1.1B-Chat-v1.0` (HuggingFace `.safetensors` for FP32/FP16; custom `.q8` for INT8; GGUF `F16` & `Q8_0` for `llama.cpp`)
- **Driver / CUDA / `nvcc`:** Driver `580.82.07`, CUDA / `nvcc` `release 13.0` (`sm_75`), measured via `cudaEventElapsedTime` (1 warmup + 3 timed trials, 128 generated tokens, `--temp 0.0 --no-eos`)
- **`llama.cpp` Commit:** *Logged automatically in Phase 3 benchmark CSV headers once `ENG-23` runs.*

---

## 2. Speedup Ladder (Planned Matrix)

| Variant | Precision | Prefill (`tok/s`) | Decode Median (`tok/s`) | Decode p95 (`tok/s`) | Achieved BW (`GB/s`) | % of T4 Peak (`320 GB/s`) | VRAM (`MB`) | WikiText-2 PPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| My Engine — Naive CUDA + KV Cache (Phase 2) | FP32 | `35.28` | `15.99` | `16.24` | `66.20` | `20.69%` | `4233.04` | *Phase 3b* |
| My Engine — FP16 + Vectorized GEMV + Fused Ops (Phase 3a) | FP16 | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| My Engine — Custom INT8 GEMV (Phase 3b) | INT8 (`W8A16`) | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `llama.cpp` CUDA Baseline | `F16` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `llama.cpp` CUDA Baseline | `Q8_0` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |

---

## 3. Roofline Analysis (320 GB/s T4 Ceiling)

At `T = 1` decode, arithmetic intensity is `~0.5` FLOP/byte in FP32 and `~2.0` FLOP/byte in INT8—well inside the memory-bound region of the T4 roofline.

- **Phase 2 Baseline (`t4_phase2_fp32.csv`, naive 2D `16×16` matmul + FP32 KV cache):** Achieves **`15.99 tok/s`** median decode (`62.56 ms/tok`, TTFT `255.13 ms`, `4233.04 MiB` VRAM = `4196.35 MiB` weights + `5.93 MiB` KV + `30.76 MiB` arena), corresponding to **`66.20 GB/s`** (`20.69%` of T4's `320 GB/s` theoretical DRAM ceiling). Because the naive `16×16` GEMM kernel wastes 15 of 16 rows in each tile at `M = 1` and performs unvectorized scalar loads without warp-level K-reductions, Phase 3a (FP16 weights + vectorized `float4`/half2 GEMV + kernel fusion) has ~5× of DRAM-bandwidth headroom to unlock before INT8 quantization.

*I'll add full roofline plots and per-variant bandwidth efficiency comparisons here in `ENG-24`.*

---

## 4. Nsight Compute / Systems Breakdown & Gap Analysis vs. `llama.cpp`

*I'll document per-operator kernel latency, DRAM throughput (`dram__throughput`), host launch overhead (`nsys`), and an honest engineering breakdown of any remaining gap vs. `llama.cpp` once `ENG-23` completes.*
