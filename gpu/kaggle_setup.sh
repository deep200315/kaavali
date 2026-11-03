#!/usr/bin/env bash
# Kaggle (GPU T4 x2) setup for the guard-model stage (python -m kaavali.core.kaggle_job).
# Kaggle has no Docker: this builds a Python 3.12 environment with uv in gpu/work/ (under the
# kernel's temp dir, not persisted, not counted against the 20 GB of /kaggle/working) with the
# pinned vLLM and kaavali, then checks the GPUs. Run from the unpacked kaavali folder:
#   bash gpu/kaggle_setup.sh && gpu/work/venv/bin/python -m kaavali.core.kaggle_job smoke
set -euo pipefail

VLLM_SPEC="${VLLM_SPEC:-vllm==0.32.0}" # the same vLLM as the vast.ai image
VENV="${KAAVALI_VENV:-gpu/work/venv}"

cd "$(dirname "$0")/.."
mkdir -p gpu/work
nvidia-smi --query-gpu=name,memory.total --format=csv

python3 -m pip install --quiet uv
python3 -m uv venv --python 3.12 "$VENV"
# Every Kaggle run writes runlog records (GPU_PLAN.md): runlog comes from ../00-runlog, which
# must be shipped next to this folder (an extra repo of the stage).
if [[ ! -f ../00-runlog/pyproject.toml ]]; then
  echo "../00-runlog is missing next to the kaavali folder: ship it with the stage" >&2
  exit 2
fi
python3 -m uv pip install --python "$VENV/bin/python" "$VLLM_SPEC" -e ".[runlog]"
"$VENV/bin/python" -c "import runlog; print('runlog', runlog.__version__)"
"$VENV/bin/vllm" --version
"$VENV/bin/kaavali" --help >/dev/null && echo "kaavali ready in $VENV"
df -h gpu/work /kaggle/working 2>/dev/null || true
