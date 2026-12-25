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
| My Engine — Optimized GEMV/GEMM + Fused Decode (Phase 3a ablation) | FP32 | `95.26` | `58.07` | — | `240.50` | `75.16%` | `4233.04` | *Phase 3b* |
| My Engine — FP16 + Vectorized GEMV + Fused Ops (Phase 3a) | FP16 | `64.75` | **`101.39`** | **`101.79`** | **`209.94`** | **`65.61%`** | **`2126.11`** | *Phase 3b* |
| My Engine — FP16 + Fused Ops + `--use-cublas` (Ablation) | FP16 | `81.89` | `91.97` | — | `190.43` | `59.51%` | `2126.11` | *Phase 3b* |
| My Engine — Custom INT8 GEMV (Phase 3b) | INT8 (`W8A16`) | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `llama.cpp` CUDA Baseline | `F16` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `llama.cpp` CUDA Baseline | `Q8_0` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |

---

## 3. Roofline Analysis (320 GB/s T4 Ceiling)

At `T = 1` decode, arithmetic intensity is `~0.5` FLOP/byte in FP32 and `~2.0` FLOP/byte in INT8—well inside the memory-bound region of the T4 roofline.

- **Phase 2 Baseline (`t4_phase2_fp32.csv`, naive 2D `16×16` matmul + FP32 KV cache):** Achieves **`15.99 tok/s`** median decode (`62.56 ms/tok`, TTFT `255.13 ms`, `4233.04 MiB` VRAM = `4196.35 MiB` weights + `5.93 MiB` KV + `30.76 MiB` arena), corresponding to **`66.20 GB/s`** (`20.69%` of T4's `320 GB/s` theoretical DRAM ceiling).
- **Phase 3a Optimized FP32 (`58.07 tok/s`, `3.63×` speedup over Phase 2):** Replacing the naive `16×16` kernel with my 128-bit `float4` warp-shuffle decode GEMV + fused decode kernels jumps sustained end-to-end bandwidth from `20.69%` to **`75.16%` (`240.50 GB/s`)** of T4 peak DRAM bandwidth.
- **Phase 3a Custom FP16 Fused (`t4_phase3a_fp16.csv`, `101.39 tok/s` median, `p95 = 101.79 tok/s`, `6.34×` speedup over Phase 2):** Moving weights and KV cache to FP16 halves VRAM (`4233.04 MiB` → `2126.11 MiB` = `2098.18 MiB` weights + `2.96 MiB` KV + `24.97 MiB` arena), cuts TTFT nearly in half (`255.13 ms` → `139.00 ms`), and sustains **`209.94 GB/s` (`65.61%` of T4 peak)**.
  - **Custom GEMV vs. cuBLAS ablation:** On single-token FP16 decode (`M = 1`), my custom 128-bit `float4`/half2 GEMV (`101.39 tok/s`, `209.94 GB/s`) outperforms `--use-cublas` (`91.97 tok/s`, `190.43 GB/s`) by **`+10.2%`**, while cuBLAS Tensor Cores remain faster on `T = 9` prefill (`109.91 ms` vs. `139.00 ms` TTFT).
  - **Fused vs. unfused decode ablation:** Enabling fused Residual+RMSNorm, RoPE+KV-append, vectorized SwiGLU, and warp-parallel decode GQA cuts launches from `355` → `267` per token (`-24.8%`) and trims decode latency from `9.96 ms/tok` (`100.43 tok/s`) to `9.86 ms/tok` (`101.39 tok/s`), with larger relative savings expected in Phase 3b INT8 once weight-read time halves again.
  - **Standalone FP16 GEMV microbenchmark (`bench_gemv`, T4 peak `320 GB/s`):** `k/v_proj [256, 2048]` `278.37 GB/s` (`86.99%`), `q/o_proj [2048, 2048]` `230.01 GB/s` (`71.88%`), `gate/up_proj [5632, 2048]` `260.22 GB/s` (`81.32%`), `down_proj [2048, 5632]` `257.99 GB/s` (`80.62%`), `lm_head [32000, 2048]` `267.13 GB/s` (`83.48%`).

*I'll add full roofline plots, INT8 (`W8A16`) numbers, and head-to-head `llama.cpp` comparisons here in `ENG-23`/`ENG-24`.*

---

## 4. WikiText-2 Perplexity & Greedy Token Agreement

*Perplexity and greedy top-1 agreement across `pytorch_fp32`, `engine_fp32`, `engine_fp16`, `engine_int8`, and `engine_int8_dp4a` will populate `bench/results/ppl_wikitext2.csv` once `scripts/eval_ppl.py` (or `scripts/verify_phase3b_gpu.sh --model models/tinyllama`) runs on Tesla T4.*

---

## 5. Nsight Compute / Systems Breakdown & Gap Analysis vs. `llama.cpp`

*I'll document per-operator kernel latency, DRAM throughput (`dram__throughput`), host launch overhead (`nsys`), and an honest engineering breakdown of any remaining gap vs. `llama.cpp` once `ENG-23` completes.*
