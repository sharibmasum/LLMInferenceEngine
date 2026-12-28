#!/usr/bin/env bash
# End-to-end Phase 3b (M3b) verification & INT8 benchmark runner for Tesla T4.
# Builds CUDA targets (sm_75), runs full CTest, runs compute-sanitizer on
# test_gemv_int8, benchmarks standalone FP32/FP16/W8A16/dp4a GEMV GB/s,
# quantizes TinyLlama-1.1B to .q8, verifies INT8 parity & KV equivalence,
# runs W8A16 vs --use-dp4a ablations, and records bench/results/t4_phase3b_int8.csv.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build-cuda"
CUDA_ARCH="${CUDA_ARCH:-75}"
MODEL_DIR=""
Q8_PATH=""
PROMPT="Explain how a GPU cache works:"
CSV_OUT="${REPO_ROOT}/bench/results/t4_phase3b_int8.csv"
PPL_CSV_OUT="${REPO_ROOT}/bench/results/ppl_wikitext2.csv"
SKIP_SANITIZER=0
SKIP_PPL=0
PPL_TOKENS=8192
PPL_FALLBACK=0
RUN_NCU=0
PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="python3"
fi

usage() {
  cat <<EOF
Usage: $(basename "$0") [--model models/tinyllama] [--q8-path models/tinyllama/model.q8] [--arch 75]

Options:
  --model PATH       Optional TinyLlama-1.1B directory for INT8 parity + T4 benchmark
  --q8-path PATH     Optional explicit .q8 file path (default: <model>/model.q8)
  --prompt TEXT      Prompt for streaming demo & benchmark (default: "${PROMPT}")
  --arch SM          CUDA SM architecture (default: ${CUDA_ARCH} for Tesla T4)
  --skip-sanitizer   Skip compute-sanitizer gate (useful when re-running benchmarks)
  --skip-ppl         Skip WikiText-2 perplexity and token-agreement evaluation
  --ppl-tokens N     WikiText-2 evaluation token slice length (default: ${PPL_TOKENS})
  --ppl-fallback     Also evaluate quantized-LM-head and group-128 INT8 ablations
  --ncu              Also run Nsight Compute DRAM throughput profile on bench_gemv
  -h, --help         Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      MODEL_DIR="$2"
      shift 2
      ;;
    --q8-path)
      Q8_PATH="$2"
      shift 2
      ;;
    --prompt)
      PROMPT="$2"
      shift 2
      ;;
    --arch)
      CUDA_ARCH="$2"
      shift 2
      ;;
    --skip-sanitizer)
      SKIP_SANITIZER=1
      shift
      ;;
    --skip-ppl)
      SKIP_PPL=1
      shift
      ;;
    --ppl-tokens)
      PPL_TOKENS="$2"
      shift 2
      ;;
    --ppl-fallback)
      PPL_FALLBACK=1
      shift
      ;;
    --ncu)
      RUN_NCU=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

echo "==> GPU Info"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

echo "==> Configuring and building CUDA targets (sm_${CUDA_ARCH})"
cmake -B "${BUILD_DIR}" -S "${REPO_ROOT}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
  -DLLM_BUILD_TESTS=ON \
  -DLLM_WARNINGS_AS_ERRORS=ON
cmake --build "${BUILD_DIR}" --parallel

echo "==> Running full CTest suite (CPU + CUDA)"
ctest --test-dir "${BUILD_DIR}" --output-on-failure

if [[ "${SKIP_SANITIZER}" -eq 0 ]]; then
  if command -v compute-sanitizer >/dev/null 2>&1; then
    for bin in test_gemv_int8; do
      echo "==> compute-sanitizer memcheck: ${bin}"
      compute-sanitizer --tool memcheck --leak-check=full --error-exitcode=1 \
        "${BUILD_DIR}/tests/${bin}"
      echo "==> compute-sanitizer racecheck: ${bin}"
      compute-sanitizer --tool racecheck --error-exitcode=1 \
        "${BUILD_DIR}/tests/${bin}"
    done
  else
    echo "WARNING: compute-sanitizer not found in PATH; skipping sanitizer gate." >&2
  fi
fi

echo "==> Standalone Vectorized GEMV Microbenchmark (FP32 / FP16 / W8A16 / DP4A)"
"${BUILD_DIR}/bench_gemv"

echo "==> Tiny-fixture smoke run for bench_engine (CUDA)"
"${BUILD_DIR}/bench_engine" \
  --model "${REPO_ROOT}/tests/fixtures/tiny_llama" \
  --backend cuda \
  --precision fp32 \
  --prompt-len 8 \
  --gen-len 4 \
  --warmup 1 \
  --trials 3

if [[ "${RUN_NCU}" -eq 1 ]]; then
  if command -v ncu >/dev/null 2>&1; then
    echo "==> Nsight Compute (ncu) DRAM throughput profile on INT8 GEMV kernels"
    ncu --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.avg \
      --kernel-name-base demangled \
      --kernel-name regex:gemv_w8a \
      --launch-skip 20 --launch-count 10 \
      "${BUILD_DIR}/bench_gemv"
  else
    echo "WARNING: ncu not found in PATH; skipping Nsight Compute profile." >&2
  fi
fi

if [[ -n "${MODEL_DIR}" ]]; then
  if [[ -z "${Q8_PATH}" ]]; then
    Q8_PATH="${MODEL_DIR}/model.q8"
  fi
  if [[ ! -f "${Q8_PATH}" ]]; then
    echo "==> Quantizing ${MODEL_DIR} -> ${Q8_PATH}"
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/quantize_int8.py" \
      --model "${MODEL_DIR}" \
      --out "${Q8_PATH}"
  fi

  OUT_DIR="${REPO_ROOT}/out/phase3b_verify"
  mkdir -p "${OUT_DIR}"

  echo "==> Verifying TinyLlama-1.1B GPU INT8 vs GPU FP32 logits and 64-token KV parity"
  "${BUILD_DIR}/llm_forward" \
    --model "${MODEL_DIR}" \
    --backend cuda \
    --precision fp32 \
    --tokens 1,450,7483,310,3444,338 \
    --last-only \
    --dump-logits "${OUT_DIR}/logits_fp32.bin"

  "${BUILD_DIR}/llm_forward" \
    --model "${MODEL_DIR}" \
    --q8-path "${Q8_PATH}" \
    --backend cuda \
    --precision int8 \
    --tokens 1,450,7483,310,3444,338 \
    --last-only \
    --dump-logits "${OUT_DIR}/logits_int8.bin" \
    --verify-kv-steps 64

  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/compare_logits.py" \
    --ref "${OUT_DIR}/logits_fp32.bin" \
    --actual "${OUT_DIR}/logits_int8.bin" \
    --max-abs-tol 5e-1

  echo "==> Streaming demo with llm_run (INT8 W8A16 + fused decode, 128 tokens)"
  "${BUILD_DIR}/llm_run" \
    --model "${MODEL_DIR}" \
    --q8-path "${Q8_PATH}" \
    --backend cuda \
    --precision int8 \
    --prompt "${PROMPT}" \
    --max-tokens 128 \
    --temp 0.0

  echo "==> Ablation: INT8 W8A8 --use-dp4a (128 tokens, --no-eos --quiet)"
  "${BUILD_DIR}/llm_run" \
    --model "${MODEL_DIR}" \
    --q8-path "${Q8_PATH}" \
    --backend cuda \
    --precision int8 \
    --use-dp4a \
    --prompt "${PROMPT}" \
    --max-tokens 128 \
    --temp 0.0 \
    --no-eos \
    --quiet >/dev/null

  echo "==> Recording Phase 3b Custom INT8 W8A16 Baseline (1 warmup + 3 timed trials) -> ${CSV_OUT}"
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
  DRIVER_VER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1)"
  NVCC_VER="$(nvcc --version | grep -oE 'release [0-9.]+' | head -n 1 || echo unknown)"
  DATE_ISO="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

  "${BUILD_DIR}/llm_run" \
    --model "${MODEL_DIR}" \
    --q8-path "${Q8_PATH}" \
    --backend cuda \
    --precision int8 \
    --prompt "${PROMPT}" \
    --max-tokens 64 \
    --temp 0.0 \
    --no-eos \
    --quiet >/dev/null

  TMP_TRIALS="/tmp/phase3b_int8_trials.csv"
  rm -f "${TMP_TRIALS}"
  for trial in 1 2 3; do
    echo "  Trial ${trial}/3..."
    "${BUILD_DIR}/llm_run" \
      --model "${MODEL_DIR}" \
      --q8-path "${Q8_PATH}" \
      --backend cuda \
      --precision int8 \
      --prompt "${PROMPT}" \
      --max-tokens 128 \
      --temp 0.0 \
      --no-eos \
      --quiet \
      --csv-out "${TMP_TRIALS}" >/dev/null
  done

  mkdir -p "$(dirname "${CSV_OUT}")"
  "${PYTHON_BIN}" - "${TMP_TRIALS}" "${CSV_OUT}" "${GPU_NAME}" "${DRIVER_VER}" "${NVCC_VER}" "${MODEL_DIR}" "${DATE_ISO}" <<'PY'
import csv, sys, numpy as np

src, dst, gpu, driver, nvcc, model, date = sys.argv[1:]
rows = list(csv.DictReader(open(src)))
ttfts = [float(r["ttft_ms_median"]) for r in rows]
prefills = [float(r["prefill_tok_s"]) for r in rows]
decodes = [float(r["decode_tok_s_median"]) for r in rows]
bws = [float(r["eff_bw_gb_s"]) for r in rows]
pcts = [float(r["pct_peak_bw"]) for r in rows]
vram = float(rows[0]["vram_mb"])

with open(dst, "w", newline="") as f:
    f.write(f"# gpu={gpu}, driver={driver}, nvcc={nvcc}, model={model}, llama_cpp_commit=NA, date={date}\n")
    f.write("engine,variant,precision,prompt_len,gen_len,ttft_ms_median,prefill_tok_s,decode_tok_s_median,decode_tok_s_p95,eff_bw_gb_s,pct_peak_bw,vram_mb,ppl_wikitext2\n")
    f.write(
        f"llm_engine,phase3b_int8_w8a16_cuda,int8,{rows[0]['prompt_len']},{rows[0]['gen_len']},"
        f"{np.median(ttfts):.2f},{np.median(prefills):.2f},{np.median(decodes):.2f},"
        f"{np.percentile(decodes, 95):.2f},{np.median(bws):.2f},{np.median(pcts):.2f},{vram:.2f},NA\n"
    )
print(open(dst).read())
PY
  rm -f "${TMP_TRIALS}"

  if [[ "${SKIP_PPL}" -eq 0 ]]; then
    echo "==> Running WikiText-2 Perplexity & Greedy Token Agreement (${PPL_TOKENS} tokens) -> ${PPL_CSV_OUT}"
    PPL_VARIANTS="pytorch_fp32,engine_fp32,engine_fp16,engine_int8,engine_int8_dp4a"
    PPL_EXTRA_ARGS=()
    if [[ "${PPL_FALLBACK}" -eq 1 ]]; then
      PPL_VARIANTS="${PPL_VARIANTS},engine_int8_q_lmhead,pytorch_int8_g128"
      PPL_EXTRA_ARGS+=(--auto-quantize)
    fi
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/eval_ppl.py" \
      --model "${MODEL_DIR}" \
      --llm-forward "${BUILD_DIR}/llm_forward" \
      --backend cuda \
      --q8-path "${Q8_PATH}" \
      --variants "${PPL_VARIANTS}" \
      --max-eval-tokens "${PPL_TOKENS}" \
      --seq-len 512 \
      --csv-out "${PPL_CSV_OUT}" \
      "${PPL_EXTRA_ARGS[@]}"
  fi
  echo "==> Phase 3b summary table"
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/summarize_results.py" \
    --bench-csv "${CSV_OUT}" \
    --ppl-csv "${PPL_CSV_OUT}" \
    --ncu-csv /nonexistent || true
fi

echo "==> Phase 3b GPU verification complete."
if [[ -n "${MODEL_DIR}" ]]; then
  echo "    Next: run full head-to-head T4 + llama.cpp + Nsight suite via:"
  echo "    ./scripts/run_benchmarks.sh --model ${MODEL_DIR} --q8-path ${Q8_PATH} --with-nsight"
fi
