#!/usr/bin/env bash
# Kaggle (GPU T4 x2) setup for the guard-model stage (python -m kaavali.core.kaggle_job).
# Kaggle has no Docker. This builds gpu/work/venv (under the kernel's temp dir, not persisted,
# not counted against the 20 GB of /kaggle/working) from the image's own Python and installs the
# pinned vLLM and kaavali into it. Run from the unpacked kaavali folder:
#   bash gpu/kaggle_setup.sh && gpu/work/venv/bin/python -m kaavali.core.kaggle_job smoke
#
# Facts this relies on (confirmed by Project 3's Kaggle runs, 2026-11-03): 2x Tesla T4, driver
# 580 (CUDA 13.0), Python 3.13 in the image, and Kaggle sets UV_SYSTEM_PYTHON, which sends a
# plain `uv pip install` into the image's Python while a venv stays empty. So every uv call
# below names its interpreter with --python and runs with UV_SYSTEM_PYTHON unset, and the end
# checks that vllm, kaavali and runlog really import from the venv.
#
# vLLM 0.32.0 (PyPI: cp38-abi3 wheel, Python >=3.11) pins torch==2.13.0, whose Linux wheels use
# the CUDA 13.0.3 toolkit (cu13): it matches the host's CUDA 13.0 driver.
set -euo pipefail

VLLM_SPEC="${VLLM_SPEC:-vllm==0.32.0}"
VENV="${KAAVALI_VENV:-gpu/work/venv}"

cd "$(dirname "$0")/.."
mkdir -p gpu/work
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python3 --version

# Every Kaggle run writes runlog records (GPU_PLAN.md): runlog comes from ../00-runlog, which
# vastgpu ships next to this folder (an extra repo of the stage).
if [[ ! -f ../00-runlog/pyproject.toml ]]; then
  echo "../00-runlog is missing next to the kaavali folder: ship it with the stage" >&2
  exit 2
fi

python3 -m pip install --quiet uv
uv() { env -u UV_SYSTEM_PYTHON python3 -m uv "$@"; }
uv venv --python "$(command -v python3)" "$VENV"
uv pip install --python "$VENV/bin/python" "$VLLM_SPEC" -e ".[runlog]"

"$VENV/bin/python" - <<'PY'
import sys

import kaavali, runlog, torch, vllm  # noqa: E401  editable kaavali/runlog live in the repos

assert sys.prefix != sys.base_prefix, "not running inside the venv"
for module in (torch, vllm):  # installed wheels must be inside the venv, not the image's Python
    assert str(module.__file__).startswith(sys.prefix), f"{module.__name__}: {module.__file__}"
print(f"python {sys.version.split()[0]} | torch {torch.__version__} (CUDA {torch.version.cuda})"
      f" | vllm {vllm.__version__} | runlog {runlog.__version__} | kaavali {kaavali.__version__}")
print(f"GPUs: {torch.cuda.device_count()}")
PY
"$VENV/bin/kaavali" --help >/dev/null && echo "kaavali ready in $VENV"
df -h gpu/work /kaggle/working 2>/dev/null || true
