#!/usr/bin/env bash
# Serve both guard models with vLLM's OpenAI-compatible server, in one command:
#   Nemotron Safety Guard 8B v3 -> http://localhost:8101/v1
#   Llama Guard 4 12B           -> http://localhost:8102/v1
# Blocks until Ctrl-C, then stops both. Logs go to gpu/logs/.
#
# Llama Guard 4 is gated. This script never reads or passes a token: it relies on your own
# `huggingface-cli login` (accept the licence on the model page first).
set -euo pipefail

NEMOTRON_MODEL="${NEMOTRON_MODEL:-nvidia/Llama-3.1-Nemotron-Safety-Guard-8B-v3}"
NEMOTRON_PORT="${NEMOTRON_PORT:-8101}"
NEMOTRON_GPU="${NEMOTRON_GPU:-0}"
LLAMA_GUARD_MODEL="${LLAMA_GUARD_MODEL:-meta-llama/Llama-Guard-4-12B}"
LLAMA_GUARD_PORT="${LLAMA_GUARD_PORT:-8102}"
LLAMA_GUARD_GPU="${LLAMA_GUARD_GPU:-0}"
# Both on one 80 GB GPU by default; give each its own GPU and raise this if you have two.
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.42}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-1800}" # first start downloads the weights

cd "$(dirname "$0")/.."
VLLM="vllm"
if [[ -x gpu/.venv-vllm/bin/vllm ]]; then
  VLLM="gpu/.venv-vllm/bin/vllm"
fi
mkdir -p gpu/logs

pids=()
# shellcheck disable=SC2329 # called by the trap below
cleanup() {
  if ((${#pids[@]})); then
    kill "${pids[@]}" 2>/dev/null || true
    wait "${pids[@]}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

start() { # name gpu port model [extra vllm args...]
  local name="$1" gpu="$2" port="$3" model="$4"
  shift 4
  echo "starting $name ($model) on :$port, GPU $gpu, log gpu/logs/$name.log"
  CUDA_VISIBLE_DEVICES="$gpu" "$VLLM" serve "$model" \
    --port "$port" \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    "$@" >"gpu/logs/$name.log" 2>&1 &
  pids+=("$!")
}

wait_ready() { # name port
  local name="$1" port="$2" waited=0
  until curl -sf "http://localhost:$port/v1/models" >/dev/null; do
    if ((waited >= READY_TIMEOUT_S)); then
      echo "$name not ready after ${READY_TIMEOUT_S}s; see gpu/logs/$name.log" >&2
      exit 1
    fi
    sleep 10
    waited=$((waited + 10))
  done
  echo "$name ready on http://localhost:$port/v1"
}

start nemotron-safety-guard "$NEMOTRON_GPU" "$NEMOTRON_PORT" "$NEMOTRON_MODEL"
wait_ready nemotron-safety-guard "$NEMOTRON_PORT"
# Llama Guard 4's chat template reads message content as a list of parts.
start llama-guard-4 "$LLAMA_GUARD_GPU" "$LLAMA_GUARD_PORT" "$LLAMA_GUARD_MODEL" \
  --chat-template-content-format openai
wait_ready llama-guard-4 "$LLAMA_GUARD_PORT"

echo "both guards up; Ctrl-C to stop"
wait -n "${pids[@]}"
echo "a guard server exited; see gpu/logs/" >&2
exit 1
