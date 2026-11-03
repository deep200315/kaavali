#!/usr/bin/env bash
# Install kaavali on a GPU host that runs inside the pinned public vLLM image:
#   vast.ai: create the instance with --image vllm/vllm-openai:v0.32.0 (no Docker inside it)
#   then, from the copied repo:  bash gpu/setup.sh
# The image already has CUDA and vLLM; this adds uv and kaavali in its own .venv, so the
# two never share packages. On a plain host without vLLM it installs the same pinned vLLM
# into gpu/.venv-vllm instead.
set -euo pipefail

VLLM_SPEC="${VLLM_SPEC:-vllm==0.32.0}" # matches the image tag above

cd "$(dirname "$0")/.."

for cmd in nvidia-smi curl; do
  command -v "$cmd" >/dev/null || {
    echo "missing: $cmd (use the vllm/vllm-openai image, or install the NVIDIA driver / curl)" >&2
    exit 1
  }
done
nvidia-smi --query-gpu=name,memory.total --format=csv

if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv python install 3.12
# kaavali and its CLI in .venv; with runlog (experiment records) when ../00-runlog was shipped.
if [[ -f ../00-runlog/pyproject.toml ]]; then
  uv sync --frozen --no-dev --extra runlog
else
  echo "warning: ../00-runlog is missing: runs will write no runlog records" >&2
  uv sync --frozen --no-dev
fi

if command -v vllm >/dev/null; then
  echo "vLLM from the image: $(vllm --version)"
else
  uv venv --python 3.12 gpu/.venv-vllm
  uv pip install --python gpu/.venv-vllm/bin/python "$VLLM_SPEC"
  echo "vLLM in gpu/.venv-vllm: $(gpu/.venv-vllm/bin/vllm --version)"
fi
uv run kaavali --help >/dev/null && echo "kaavali ready"

echo
echo "Llama Guard 4 is gated: accept its licence on Hugging Face and log in yourself"
echo "(huggingface-cli login) before gpu/serve_guards.sh. Then run gpu/run_evals.sh."
