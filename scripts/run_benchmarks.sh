#!/usr/bin/env bash
# Unified Tesla T4 benchmark runner for LLMInferenceEngine vs. llama.cpp (F16 & Q8_0).
# Outputs PRD Section 8.4 CSV (bench/results/t4_tinyllama.csv), optional Nsight
# Compute (ncu) & Nsight Systems (nsys) profiles, and matplotlib charts.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build-cuda"
CUDA_ARCH="${CUDA_ARCH:-75}"
MODEL_DIR="${REPO_ROOT}/models/tinyllama"
Q8_PATH=""
LLAMA_CPP_DIR=""
GGUF_F16=""
GGUF_Q8=""
CASES="32:128,128:256,512:128"
WARMUP=2
TRIALS=7
CSV_OUT="${REPO_ROOT}/bench/results/t4_tinyllama.csv"
PPL_CSV="${REPO_ROOT}/bench/results/ppl_wikitext2.csv"
PROFILE_DIR="${REPO_ROOT}/bench/results/profiles"
PLOT_DIR="${REPO_ROOT}/bench/results/plots"
SUMMARY_MD="${REPO_ROOT}/bench/results/summary_tables.md"
SKIP_BUILD=0
SKIP_LLAMA_CPP=0
WITH_NSIGHT=0
RUN_PLOTS=1

PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="python3"
fi

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --model PATH           TinyLlama-1.1B HuggingFace directory (default: models/tinyllama)
  --q8-path PATH         Explicit .q8 checkpoint path (default: <model>/model.q8)
  --llama-cpp-dir PATH   Path to llama.cpp checkout (auto-checks third_party/llama.cpp, ../llama.cpp, /content/llama.cpp)
  --gguf-f16 PATH        Optional pre-converted TinyLlama F16 GGUF path
  --gguf-q8 PATH         Optional pre-converted TinyLlama Q8_0 GGUF path
  --cases LIST           Comma-separated prompt:gen pairs (default: ${CASES})
  --warmup N             Warmup runs per variant (default: ${WARMUP})
  --trials N             Timed trials per variant (default: ${TRIALS})
  --out PATH             Output Section 8.4 CSV path (default: bench/results/t4_tinyllama.csv)
  --ppl-csv PATH         Optional WikiText-2 PPL CSV to merge into output (default: bench/results/ppl_wikitext2.csv)
  --arch SM              CUDA SM architecture (default: ${CUDA_ARCH} for Tesla T4)
  --skip-build           Reuse existing build-cuda binaries
  --skip-llama-cpp       Skip llama.cpp baseline runs even if llama.cpp is found
  --with-nsight          Capture Nsight Compute (ncu_ops.csv) and Nsight Systems (nsys_decode)
  --no-plots             Skip matplotlib chart generation
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL_DIR="$2"; shift 2 ;;
    --q8-path) Q8_PATH="$2"; shift 2 ;;
    --llama-cpp-dir) LLAMA_CPP_DIR="$2"; shift 2 ;;
    --gguf-f16) GGUF_F16="$2"; shift 2 ;;
    --gguf-q8) GGUF_Q8="$2"; shift 2 ;;
    --cases) CASES="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --trials) TRIALS="$2"; shift 2 ;;
    --out) CSV_OUT="$2"; shift 2 ;;
    --ppl-csv) PPL_CSV="$2"; shift 2 ;;
    --arch) CUDA_ARCH="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --skip-llama-cpp) SKIP_LLAMA_CPP=1; shift ;;
    --with-nsight) WITH_NSIGHT=1; shift ;;
    --no-plots) RUN_PLOTS=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ ! -d "${MODEL_DIR}" ]]; then
  echo "Error: model directory not found: ${MODEL_DIR}" >&2
  exit 1
fi

if [[ -z "${Q8_PATH}" ]]; then
  Q8_PATH="${MODEL_DIR}/model.q8"
fi

if [[ "${SKIP_BUILD}" -eq 0 ]]; then
  echo "==> Building CUDA targets (sm_${CUDA_ARCH})"
  cmake -B "${BUILD_DIR}" -S "${REPO_ROOT}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DENABLE_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
    -DLLM_BUILD_TESTS=ON \
    -DLLM_WARNINGS_AS_ERRORS=ON
  cmake --build "${BUILD_DIR}" --parallel --target bench_engine bench_gemv
fi

BENCH_BIN="${BUILD_DIR}/bench_engine"
if [[ ! -x "${BENCH_BIN}" ]]; then
  echo "Error: missing ${BENCH_BIN}" >&2
  exit 1
fi

if [[ ! -f "${Q8_PATH}" ]]; then
  echo "==> Quantizing ${MODEL_DIR} -> ${Q8_PATH}"
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/quantize_int8.py" \
    --model "${MODEL_DIR}" \
    --out "${Q8_PATH}"
fi

# Auto-detect llama.cpp checkout if not specified
if [[ "${SKIP_LLAMA_CPP}" -eq 0 && -z "${LLAMA_CPP_DIR}" ]]; then
  for cand in "${REPO_ROOT}/third_party/llama.cpp" "${REPO_ROOT}/../llama.cpp" "/content/llama.cpp"; do
    if [[ -d "${cand}" ]]; then
      LLAMA_CPP_DIR="${cand}"
      break
    fi
  done
fi

LLAMA_BENCH_BIN=""
LLAMA_QUANTIZE_BIN=""
LLAMA_CPP_COMMIT="NA"
if [[ "${SKIP_LLAMA_CPP}" -eq 0 && -n "${LLAMA_CPP_DIR}" && -d "${LLAMA_CPP_DIR}" ]]; then
  LLAMA_CPP_COMMIT="$(git -C "${LLAMA_CPP_DIR}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  for bin_dir in "${LLAMA_CPP_DIR}/build/bin" "${LLAMA_CPP_DIR}/build" "${LLAMA_CPP_DIR}"; do
    if [[ -x "${bin_dir}/llama-bench" ]]; then
      LLAMA_BENCH_BIN="${bin_dir}/llama-bench"
    fi
    if [[ -x "${bin_dir}/llama-quantize" ]]; then
      LLAMA_QUANTIZE_BIN="${bin_dir}/llama-quantize"
    fi
  done

  if [[ -z "${LLAMA_BENCH_BIN}" ]]; then
    echo "WARNING: llama-bench binary not found under ${LLAMA_CPP_DIR}/build; skipping llama.cpp runs." >&2
    echo "  Build hint: cmake -B ${LLAMA_CPP_DIR}/build -S ${LLAMA_CPP_DIR} -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH} && cmake --build ${LLAMA_CPP_DIR}/build --parallel" >&2
  else
    GGUF_DIR="${MODEL_DIR}/gguf"
    mkdir -p "${GGUF_DIR}"
    if [[ -z "${GGUF_F16}" ]]; then
      GGUF_F16="${GGUF_DIR}/tinyllama-f16.gguf"
    fi
    if [[ -z "${GGUF_Q8}" ]]; then
      GGUF_Q8="${GGUF_DIR}/tinyllama-q8_0.gguf"
    fi

    CONVERT_PY="${LLAMA_CPP_DIR}/convert_hf_to_gguf.py"
    if [[ ! -f "${GGUF_F16}" ]]; then
      if [[ -f "${CONVERT_PY}" ]]; then
        echo "==> Converting HuggingFace model to GGUF F16 -> ${GGUF_F16}"
        "${PYTHON_BIN}" "${CONVERT_PY}" "${MODEL_DIR}" --outfile "${GGUF_F16}" --outtype f16
      else
        echo "WARNING: ${CONVERT_PY} not found; cannot create ${GGUF_F16}" >&2
      fi
    fi

    if [[ ! -f "${GGUF_Q8}" && -f "${GGUF_F16}" && -n "${LLAMA_QUANTIZE_BIN}" ]]; then
      echo "==> Quantizing GGUF F16 -> Q8_0 (${GGUF_Q8})"
      "${LLAMA_QUANTIZE_BIN}" "${GGUF_F16}" "${GGUF_Q8}" Q8_0
    fi
  fi
elif [[ "${SKIP_LLAMA_CPP}" -eq 0 ]]; then
  echo "INFO: No llama.cpp checkout detected; running our engine variants only (pass --llama-cpp-dir to include llama.cpp)."
fi

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo unknown)"
DRIVER_VER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 || echo unknown)"
CUDA_VER="$(nvidia-smi 2>/dev/null | grep -oE 'CUDA Version: [0-9.]+' | awk '{print $3}' | head -n 1 || echo unknown)"
NVCC_VER="$(nvcc --version 2>/dev/null | grep -oE 'release [0-9.]+' | head -n 1 || echo unknown)"
DATE_ISO="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

mkdir -p "$(dirname "${CSV_OUT}")"
cat > "${CSV_OUT}" <<EOF
# gpu=${GPU_NAME}, driver=${DRIVER_VER}, cuda=${CUDA_VER}, nvcc=${NVCC_VER}, model=${MODEL_DIR}, llama_cpp_commit=${LLAMA_CPP_COMMIT}, date=${DATE_ISO}
engine,variant,precision,prompt_len,gen_len,ttft_ms_median,prefill_tok_s,decode_tok_s_median,decode_tok_s_p95,eff_bw_gb_s,pct_peak_bw,vram_mb,ppl_wikitext2
EOF

IFS=',' read -ra CASE_LIST <<< "${CASES}"
for pair in "${CASE_LIST[@]}"; do
  P_LEN="${pair%%:*}"
  G_LEN="${pair##*:}"
  echo ""
  echo "============================================================"
  echo "Benchmark case: prompt_len=${P_LEN}, gen_len=${G_LEN} (warmup=${WARMUP}, trials=${TRIALS})"
  echo "============================================================"

  # 1. Phase 2 naive FP32 + KV Cache (16x16 matmul, unfused)
  "${BENCH_BIN}" --model "${MODEL_DIR}" --backend cuda --precision fp32 \
    --naive-matmul --no-fusion --variant phase2_fp32_naive_cuda \
    --prompt-len "${P_LEN}" --gen-len "${G_LEN}" --warmup "${WARMUP}" --trials "${TRIALS}" \
    --no-csv-header --csv-out "${CSV_OUT}"

  # 2. Phase 3a optimized FP32 + KV Cache (vectorized GEMV + tiled GEMM + fused ops)
  "${BENCH_BIN}" --model "${MODEL_DIR}" --backend cuda --precision fp32 \
    --variant phase3a_fp32_opt_cuda \
    --prompt-len "${P_LEN}" --gen-len "${G_LEN}" --warmup "${WARMUP}" --trials "${TRIALS}" \
    --no-csv-header --csv-out "${CSV_OUT}"

  # 3. Phase 3a optimized FP16 + fused decode
  "${BENCH_BIN}" --model "${MODEL_DIR}" --backend cuda --precision fp16 \
    --variant phase3a_fp16_fused_cuda \
    --prompt-len "${P_LEN}" --gen-len "${G_LEN}" --warmup "${WARMUP}" --trials "${TRIALS}" \
    --no-csv-header --csv-out "${CSV_OUT}"

  # 4. Phase 3a FP16 + cuBLAS ablation
  "${BENCH_BIN}" --model "${MODEL_DIR}" --backend cuda --precision fp16 \
    --use-cublas --variant phase3a_fp16_cuda_cublas \
    --prompt-len "${P_LEN}" --gen-len "${G_LEN}" --warmup "${WARMUP}" --trials "${TRIALS}" \
    --no-csv-header --csv-out "${CSV_OUT}"

  # 5. Phase 3b custom CUDA INT8 W8A16
  "${BENCH_BIN}" --model "${MODEL_DIR}" --q8-path "${Q8_PATH}" --backend cuda --precision int8 \
    --variant phase3b_int8_w8a16_cuda \
    --prompt-len "${P_LEN}" --gen-len "${G_LEN}" --warmup "${WARMUP}" --trials "${TRIALS}" \
    --no-csv-header --csv-out "${CSV_OUT}"

  # 6. Phase 3b custom CUDA INT8 W8A8 (__dp4a)
  "${BENCH_BIN}" --model "${MODEL_DIR}" --q8-path "${Q8_PATH}" --backend cuda --precision int8 \
    --use-dp4a --variant phase3b_int8_dp4a_cuda \
    --prompt-len "${P_LEN}" --gen-len "${G_LEN}" --warmup "${WARMUP}" --trials "${TRIALS}" \
    --no-csv-header --csv-out "${CSV_OUT}"

  # 7-8. llama.cpp CUDA baselines (F16 and Q8_0)
  if [[ -n "${LLAMA_BENCH_BIN}" ]]; then
    for prec_pair in "f16:${GGUF_F16}" "q8_0:${GGUF_Q8}"; do
      L_PREC="${prec_pair%%:*}"
      L_GGUF="${prec_pair##*:}"
      if [[ -f "${L_GGUF}" ]]; then
        TMP_JSON="/tmp/llama_bench_${L_PREC}_${P_LEN}_${G_LEN}.json"
        echo "==> Running llama.cpp (${L_PREC}, p=${P_LEN}, g=${G_LEN})"
        "${LLAMA_BENCH_BIN}" -m "${L_GGUF}" -p "${P_LEN}" -n "${G_LEN}" -ngl 99 -fa 0 -r "${TRIALS}" -o json > "${TMP_JSON}"
        "${PYTHON_BIN}" "${REPO_ROOT}/bench/parse_llama_cpp.py" \
          --json "${TMP_JSON}" \
          --precision "${L_PREC}" \
          --variant "llama_cpp_${L_PREC}" \
          --prompt-len "${P_LEN}" \
          --gen-len "${G_LEN}" \
          --model-config "${MODEL_DIR}/config.json" \
          --csv-out "${CSV_OUT}"
        rm -f "${TMP_JSON}"
      fi
    done
  fi
done

if [[ -f "${PPL_CSV}" ]]; then
  echo "==> Merging WikiText-2 perplexity from ${PPL_CSV} -> ${CSV_OUT}"
  "${PYTHON_BIN}" "${REPO_ROOT}/bench/parse_llama_cpp.py" \
    --merge-ppl "${PPL_CSV}" \
    --target-csv "${CSV_OUT}"
fi

NCU_CSV=""
if [[ "${WITH_NSIGHT}" -eq 1 ]]; then
  mkdir -p "${PROFILE_DIR}"
  if command -v ncu >/dev/null 2>&1; then
    NCU_CSV="${PROFILE_DIR}/ncu_ops.csv"
    echo "==> Capturing Nsight Compute per-op latency & DRAM throughput -> ${NCU_CSV}"
    ncu --csv \
      --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.avg \
      --kernel-name-base demangled \
      --launch-skip 120 --launch-count 200 \
      "${BENCH_BIN}" --model "${MODEL_DIR}" --q8-path "${Q8_PATH}" --backend cuda \
      --precision int8 --prompt-len 32 --gen-len 2 --warmup 1 --trials 1 \
      > "${NCU_CSV}"
  else
    echo "WARNING: ncu not found in PATH; skipping Nsight Compute capture." >&2
  fi

  if command -v nsys >/dev/null 2>&1; then
    NSYS_REP="${PROFILE_DIR}/nsys_decode"
    echo "==> Capturing Nsight Systems decode timeline -> ${NSYS_REP}.nsys-rep"
    nsys profile -o "${NSYS_REP}" --force-overwrite true --trace cuda,nvtx \
      "${BENCH_BIN}" --model "${MODEL_DIR}" --q8-path "${Q8_PATH}" --backend cuda \
      --precision int8 --prompt-len 32 --gen-len 32 --warmup 1 --trials 1
    nsys stats "${NSYS_REP}.nsys-rep" > "${PROFILE_DIR}/nsys_stats.txt" 2>&1 || true
  else
    echo "WARNING: nsys not found in PATH; skipping Nsight Systems capture." >&2
  fi
fi

if [[ "${RUN_PLOTS}" -eq 1 ]]; then
  echo "==> Generating plots in ${PLOT_DIR}"
  PLOT_ARGS=(--csv "${CSV_OUT}" --out-dir "${PLOT_DIR}")
  if [[ -n "${NCU_CSV}" && -f "${NCU_CSV}" ]]; then
    PLOT_ARGS+=(--ncu-csv "${NCU_CSV}")
  fi
  "${PYTHON_BIN}" "${REPO_ROOT}/bench/plot_results.py" "${PLOT_ARGS[@]}"
fi

echo "==> Rendering Markdown summary tables -> ${SUMMARY_MD}"
SUMMARY_ARGS=(--bench-csv "${CSV_OUT}" --ppl-csv "${PPL_CSV}" --out "${SUMMARY_MD}")
if [[ -n "${NCU_CSV}" && -f "${NCU_CSV}" ]]; then
  SUMMARY_ARGS+=(--ncu-csv "${NCU_CSV}")
fi
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/summarize_results.py" "${SUMMARY_ARGS[@]}"

echo ""
echo "==> Unified benchmark results saved to ${CSV_OUT}"
cat "${CSV_OUT}"
