#!/usr/bin/env bash
# The vast.ai stage `guards` (gpu/vastai.toml), run by vastgpu inside the pinned
# vllm/vllm-openai image after gpu/setup.sh:
#   1. fail early, before any download, if HF_TOKEN is missing (Llama Guard 4 is gated);
#      `--preflight` does only this and runs first in the stage's setup, so it fails in seconds;
#   2. record the rental facts vastgpu passes in (price, instance, image; never a token);
#   3. serve the guards with gpu/serve_guards.sh and evaluate them with gpu/run_evals.sh:
#      both at once on an 80 GB card, one at a time on a 48 GB L40S.
# Results land in gpu/results/, which vastgpu pulls back. Stops only what it started.
set -euo pipefail

: "${KAAVALI_HARD_LIMIT:?set KAAVALI_HARD_LIMIT (gpu/vastai.toml sets the agreed count)}"

if [[ -z "${HF_TOKEN:-}" ]]; then
  cat >&2 <<'MSG'
HF_TOKEN is not set on this instance, and Llama Guard 4 (meta-llama/Llama-Guard-4-12B) is gated.
Nothing was downloaded. To fix, once:
  1. accept the licence at https://huggingface.co/meta-llama/Llama-Guard-4-12B with your account;
  2. on your Mac: vastai create env-var HF_TOKEN <your token>   (applies to instances created later);
  3. rent again (vastgpu run-all ... --stage guards).
MSG
  exit 2
fi
if [[ "${1:-}" == "--preflight" ]]; then
  echo "preflight ok: HF_TOKEN is set, KAAVALI_HARD_LIMIT=${KAAVALI_HARD_LIMIT}"
  exit 0
fi

cd "$(dirname "$0")/.."
mkdir -p gpu/results

python3 - <<'PY'
import json, os
keys = ["VASTGPU_PROVIDER", "VASTGPU_INSTANCE_ID", "VASTGPU_OFFER_ID", "VASTGPU_LABEL",
        "VASTGPU_DPH", "VASTGPU_GIT_COMMIT", "VASTGPU_IMAGE", "VASTGPU_GPU_NAME",
        "VASTGPU_NUM_GPUS", "KAAVALI_GPU_COST_SOURCE", "KAAVALI_HARD_LIMIT"]
with open("gpu/results/rental.json", "w") as f:
    json.dump({k: os.environ.get(k) for k in keys}, f, indent=2)
PY

total_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)"
if ((total_mib >= 75000)); then
  batches=("nemotron-safety-guard llama-guard-4")
else
  batches=("nemotron-safety-guard" "llama-guard-4")
fi
echo "GPU memory ${total_mib} MiB: guard batches: ${batches[*]}"

port_of() {
  case "$1" in
    nemotron-safety-guard) echo 8101 ;;
    llama-guard-4) echo 8102 ;;
  esac
}

serve_pid=""
# shellcheck disable=SC2329 # called by the trap below
stop_serving() {
  if [[ -n "$serve_pid" ]] && kill -0 "$serve_pid" 2>/dev/null; then
    kill "$serve_pid"
    wait "$serve_pid" 2>/dev/null || true
  fi
  serve_pid=""
}
trap stop_serving EXIT INT TERM

for guards in "${batches[@]}"; do
  GUARDS="$guards" bash gpu/serve_guards.sh &
  serve_pid=$!
  for guard in $guards; do
    port="$(port_of "$guard")"
    until curl -sf "http://localhost:$port/v1/models" >/dev/null; do
      kill -0 "$serve_pid" 2>/dev/null || {
        echo "serving $guard failed; see gpu/logs/" >&2
        exit 1
      }
      sleep 10
    done
  done
  GUARDS="$guards" bash gpu/run_evals.sh
  stop_serving
done

echo "guard stage done; results in gpu/results/"
