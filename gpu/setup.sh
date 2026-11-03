#!/usr/bin/env bash
# Prepare a fresh Ubuntu host that already has an NVIDIA driver: uv, Python 3.12,
# kaavali (the project venv) and vLLM (its own venv, gpu/.venv-vllm, so the two never
# fight over package versions). Run from anywhere inside the repo copy:
#   bash gpu/setup.sh
set -euo pipefail

VLLM_SPEC="${VLLM_SPEC:-vllm}" # pin after the first good run, e.g. VLLM_SPEC='vllm==<version>'

cd "$(dirname "$0")/.."

for cmd in nvidia-smi curl; do
  command -v "$cmd" >/dev/null || {
    echo "missing: $cmd (install the NVIDIA driver / curl first)" >&2
    exit 1
  }
done
nvidia-smi --query-gpu=name,memory.total --format=csv

if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv python install 3.12
uv sync --frozen # kaavali and its CLI, in .venv

uv venv --python 3.12 gpu/.venv-vllm
uv pip install --python gpu/.venv-vllm/bin/python "$VLLM_SPEC"
gpu/.venv-vllm/bin/vllm --version

echo
echo "Done. Llama Guard 4 is gated: accept its licence on Hugging Face and log in yourself"
echo "(huggingface-cli login) before gpu/serve_guards.sh. Then run gpu/run_evals.sh."
