#!/usr/bin/env bash
# End-to-end Phase 1b verification runner for NVIDIA Tesla T4 (sm_75).
# Builds CUDA targets, runs all GoogleTests, executes compute-sanitizer
# (memcheck + racecheck), and optionally validates TinyLlama-1.1B parity.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build-cuda"
CUDA_ARCH="${CUDA_ARCH:-75}"
MODEL_DIR=""
PROMPT="The capital of France is"
PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="python3"
fi

usage() {
  cat <<EOF
Usage: $(basename "$0") [--model models/tinyllama] [--prompt "..."] [--arch 75]

Options:
  --model PATH   Optional full checkpoint directory (e.g. models/tinyllama) for PyTorch parity check
  --prompt TEXT  Prompt used for full-model validation (default: "${PROMPT}")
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

echo "==> Configuring CUDA build (sm_${CUDA_ARCH})"
cmake -B "${BUILD_DIR}" -S "${REPO_ROOT}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
  -DLLM_BUILD_TESTS=ON \
  -DLLM_WARNINGS_AS_ERRORS=ON

echo "==> Building CUDA targets"
cmake --build "${BUILD_DIR}" --parallel

echo "==> Running full CTest suite (CPU + CUDA)"
ctest --test-dir "${BUILD_DIR}" --output-on-failure

if command -v compute-sanitizer >/dev/null 2>&1; then
  for bin in test_cuda_arena test_cuda_ops test_forward_cuda; do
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

if [[ -n "${MODEL_DIR}" ]]; then
  OUT_DIR="${REPO_ROOT}/out/phase1b_verify"
  mkdir -p "${OUT_DIR}"

  echo "==> Exporting PyTorch FP32 golden logits for ${MODEL_DIR}"
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/golden_ref.py" \
    --model "${MODEL_DIR}" \
    --prompt "${PROMPT}" \
    --out-dir "${OUT_DIR}" \
    --last-only

  echo "==> Running llm_forward --backend cuda on ${MODEL_DIR}"
  "${BUILD_DIR}/llm_forward" \
    --model "${MODEL_DIR}" \
    --backend cuda \
    --tokens-file "${OUT_DIR}/prompt_tokens.bin" \
    --last-only \
    --dump-logits "${OUT_DIR}/cuda_logits.bin" \
    --greedy-steps 16

  VOCAB_SIZE="$("${PYTHON_BIN}" -c "import json; print(json.load(open('${MODEL_DIR}/config.json'))['vocab_size'])")"
  echo "==> Comparing GPU FP32 logits vs PyTorch FP32 (tol <= 1e-3)"
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/compare_logits.py" \
    --ref "${OUT_DIR}/logits_ref.bin" \
    --actual "${OUT_DIR}/cuda_logits.bin" \
    --vocab-size "${VOCAB_SIZE}" \
    --max-abs-tol 1e-3
fi

echo "==> Phase 1b GPU verification complete."
