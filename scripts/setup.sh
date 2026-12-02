#!/usr/bin/env bash
# Environment setup helper for LLMInferenceEngine.
# Creates a local Python virtual environment for offline reference/benchmark
# scripts and optionally downloads TinyLlama-1.1B-Chat-v1.0 from HuggingFace.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${REPO_ROOT}/.venv"
MODEL_DIR="${REPO_ROOT}/models/tinyllama"
MODEL_ID="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DOWNLOAD_MODEL=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [--download-model] [--model-dir PATH]

Options:
  --download-model   Download ${MODEL_ID} into ${MODEL_DIR}
  --model-dir PATH   Override model destination directory
  -h, --help         Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --download-model)
      DOWNLOAD_MODEL=1
      shift
      ;;
    --model-dir)
      MODEL_DIR="$2"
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

echo "==> Checking toolchain versions"
cmake --version | head -n 1
if command -v nvcc >/dev/null 2>&1; then
  nvcc --version | tail -n 1
else
  echo "nvcc: not found (CPU-only mode supported)"
fi

echo "==> Creating Python virtual environment at ${VENV_DIR}"
python3 -m venv "${VENV_DIR}"
"${VENV_DIR}/bin/pip" install --upgrade pip
"${VENV_DIR}/bin/pip" install -r "${REPO_ROOT}/scripts/requirements.txt"

if [[ "${DOWNLOAD_MODEL}" -eq 1 ]]; then
  echo "==> Downloading ${MODEL_ID} to ${MODEL_DIR}"
  mkdir -p "${MODEL_DIR}"
  "${VENV_DIR}/bin/python" - <<PY
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="${MODEL_ID}",
    local_dir="${MODEL_DIR}",
    allow_patterns=["config.json", "model.safetensors", "tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"],
)
PY
fi

cat <<EOF

Setup complete.

Next steps:
  # CPU-only build (macOS / Linux CI)
  cmake -B build -DENABLE_CUDA=OFF && cmake --build build --parallel && ctest --test-dir build --output-on-failure

  # CUDA build on NVIDIA Tesla T4 (sm_75)
  cmake -B build -DENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 && cmake --build build --parallel && ctest --test-dir build --output-on-failure

  # Activate Python tooling environment
  source "${VENV_DIR}/bin/activate"
EOF
