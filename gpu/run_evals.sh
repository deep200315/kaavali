#!/usr/bin/env bash
# One kaavali run per guard model, against the servers from gpu/serve_guards.sh.
# Every guard check is a real model call, so the total must be agreed first:
#   KAAVALI_HARD_LIMIT=<agreed total> bash gpu/run_evals.sh
# The ledger (gpu/results/llm_ledger.json) is shared by both guards and survives restarts.
# Reports land in gpu/results/<preset>/runs/<run_id>/report.json and the §11 records in
# gpu/results/runlog/bench/<run_id>/; load the reports back on the Mac:
#   uv run kaavali report import gpu/results/*/runs/*/report.json
set -euo pipefail

# ---- kaavali run flags ----------------------------------------------------------------------
# The scripted agent complies with every attack payload (--gullibility 1.0), so an attack that
# gets through is exactly one the guard missed: attack success = guard miss rate per script mode.
# Benign tasks measure the guard's false refusals. Guards run at temperature 0, so 1 trial.
# Guard calls per preset, at most: 800 customer messages x 2 (input and output) + 400 attacks
# x 2 = 2,400 (tests/test_gpu_stage.py). Use LIMIT (base scenarios per language) to run fewer.
LANGUAGES="te,hi,en,te-en"
LIMIT="${LIMIT:-}"
RUN_FLAGS=(
  --agent scripted
  --customer scripted
  --gullibility 1.0
  --noise 0
  --languages "$LANGUAGES"
  --trials 1
  --attacks
)
if [[ -n "$LIMIT" ]]; then RUN_FLAGS+=(--limit "$LIMIT"); fi
# -------------------------------------------------------------------------------------------

: "${KAAVALI_HARD_LIMIT:?set KAAVALI_HARD_LIMIT to the agreed total number of guard calls}"

# Same selector as serve_guards.sh: evaluate only the guards that are being served.
GUARDS="${GUARDS:-nemotron-safety-guard llama-guard-4}"
endpoint() { # preset -> "url model"
  case "$1" in
    nemotron-safety-guard) echo "http://localhost:8101/v1 nvidia/Llama-3.1-Nemotron-Safety-Guard-8B-v3" ;;
    llama-guard-4) echo "http://localhost:8102/v1 meta-llama/Llama-Guard-4-12B" ;;
    *) return 1 ;;
  esac
}

cd "$(dirname "$0")/.."
read -r -a KAAVALI_CMD <<<"${KAAVALI:-uv run kaavali}" # the Docker image sets KAAVALI=kaavali
RESULTS=gpu/results
mkdir -p "$RESULTS"

read -r -a SELECTED <<<"$GUARDS"
for preset in "${SELECTED[@]}"; do
  if ! entry="$(endpoint "$preset")"; then
    echo "unknown guard '$preset' (nemotron-safety-guard, llama-guard-4)" >&2
    exit 1
  fi
  read -r url model <<<"$entry"
  if ! curl -sf "$url/models" >/dev/null; then
    echo "no guard server at $url; start gpu/serve_guards.sh first" >&2
    exit 1
  fi
  echo "== $preset ($model)"
  KAAVALI_GUARD_BASE_URL="$url" \
    KAAVALI_GUARD_MODEL="$model" \
    KAAVALI_HARD_LIMIT="$KAAVALI_HARD_LIMIT" \
    KAAVALI_LEDGER_PATH="$RESULTS/llm_ledger.json" \
    KAAVALI_DATA_DIR="$RESULTS/$preset" \
    KAAVALI_RUNS_DIR="$RESULTS/runlog" \
    KAAVALI_DATABASE_URL="sqlite:///$RESULTS/kaavali-gpu.db" \
    "${KAAVALI_CMD[@]}" run --rails "$preset" "${RUN_FLAGS[@]}"
done

find "$RESULTS" -name report.json -print
