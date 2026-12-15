#!/usr/bin/env bash
# End-to-end Phase 2 (M2) verification and FP32 baseline benchmark runner for Tesla T4.
# Builds CUDA targets, runs full CTest, runs compute-sanitizer on KV-cache CUDA tests,
# verifies 128-token KV-cache parity and BPE tokenizer parity on TinyLlama-1.1B,
# streams text with llm_run, and records bench/results/t4_phase2_fp32.csv.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build-cuda"
CUDA_ARCH="${CUDA_ARCH:-75}"
MODEL_DIR=""
PROMPT="Explain how a GPU cache works:"
CSV_OUT="${REPO_ROOT}/bench/results/t4_phase2_fp32.csv"
PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="python3"
fi

usage() {
  cat <<EOF
Usage: $(basename "$0") [--model models/tinyllama] [--prompt "..."] [--arch 75]

Options:
  --model PATH   Optional TinyLlama-1.1B directory for 128-token KV parity + FP32 baseline
  --prompt TEXT  Prompt for streaming demo & benchmark (default: "${PROMPT}")
  --arch SM      CUDA SM architecture (default: ${CUDA_ARCH} for Tesla T4)
  -h, --help     Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      MODEL_DIR="$2"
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

if command -v compute-sanitizer >/dev/null 2>&1; then
  echo "==> compute-sanitizer memcheck: test_kv_cache_cuda"
  compute-sanitizer --tool memcheck --leak-check=full --error-exitcode=1 \
    "${BUILD_DIR}/tests/test_kv_cache_cuda"
  echo "==> compute-sanitizer racecheck: test_kv_cache_cuda"
  compute-sanitizer --tool racecheck --error-exitcode=1 \
    "${BUILD_DIR}/tests/test_kv_cache_cuda"
else
  echo "WARNING: compute-sanitizer not found in PATH; skipping sanitizer gate." >&2
fi

if [[ -n "${MODEL_DIR}" ]]; then
  echo "==> Verifying 55-prompt TinyLlama tokenizer parity vs HuggingFace AutoTokenizer"
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/export_tokenizer_tests.py" \
    --model "${MODEL_DIR}" \
    --out "${MODEL_DIR}/tokenizer_golden_cases.json"
  "${BUILD_DIR}/tests/test_tokenizer"

  echo "==> Verifying 128-token GPU KV-cache equivalence vs Phase 1 uncached on ${MODEL_DIR}"
  "${BUILD_DIR}/llm_forward" \
    --model "${MODEL_DIR}" \
    --backend cuda \
    --tokens 1,450,7483,310,3444,338 \
    --last-only \
    --verify-kv-steps 128

  echo "==> Streaming demo with llm_run (greedy, 128 tokens)"
  "${BUILD_DIR}/llm_run" \
    --model "${MODEL_DIR}" \
    --backend cuda \
    --prompt "${PROMPT}" \
    --max-tokens 128 \
    --temp 0.0

  echo "==> Recording FP32 + KV Cache baseline (1 warmup + 3 timed trials) -> ${CSV_OUT}"
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
  DRIVER_VER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1)"
  NVCC_VER="$(nvcc --version | grep -oE 'release [0-9.]+' | head -n 1 || echo unknown)"
  DATE_ISO="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

  # Warmup run
  "${BUILD_DIR}/llm_run" \
    --model "${MODEL_DIR}" \
    --backend cuda \
    --prompt "${PROMPT}" \
    --max-tokens 64 \
    --temp 0.0 \
    --no-eos \
    --quiet >/dev/null

  TMP_TRIALS="/tmp/phase2_fp32_trials.csv"
  rm -f "${TMP_TRIALS}"
  for trial in 1 2 3; do
    echo "  Trial ${trial}/3..."
    "${BUILD_DIR}/llm_run" \
      --model "${MODEL_DIR}" \
      --backend cuda \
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
        f"llm_engine,phase2_kv_cuda,fp32,{rows[0]['prompt_len']},{rows[0]['gen_len']},"
        f"{np.median(ttfts):.2f},{np.median(prefills):.2f},{np.median(decodes):.2f},"
        f"{np.percentile(decodes, 95):.2f},{np.median(bws):.2f},{np.median(pcts):.2f},{vram:.2f},NA\n"
    )
print(open(dst).read())
PY
  rm -f "${TMP_TRIALS}"
fi

echo "==> Phase 2 GPU verification complete."
