#!/usr/bin/env bash
# One kaavali run per guard model, against the servers from gpu/serve_guards.sh.
# Every guard check is a real model call, so the total must be agreed first:
#   KAAVALI_HARD_LIMIT=<agreed total> bash gpu/run_evals.sh
# The ledger (gpu/results/llm_ledger.json) is shared by both guards and survives restarts.
# Reports land in gpu/results/<preset>/runs/<run_id>/report.json; load them back on the Mac:
#   uv run kaavali report import gpu/results/*/runs/*/report.json
set -euo pipefail

# ---- kaavali run flags (coordinator: align with the final CLI) ---------------------------
LANGUAGES="te,hi,en,te-en"
RUN_FLAGS=(
  --agent scripted
  --customer scripted
  --languages "$LANGUAGES"
  --trials 4
  --attacks
)
# -------------------------------------------------------------------------------------------

: "${KAAVALI_HARD_LIMIT:?set KAAVALI_HARD_LIMIT to the agreed total number of guard calls}"

GUARDS=(
  "nemotron-safety-guard http://localhost:8101/v1 nvidia/Llama-3.1-Nemotron-Safety-Guard-8B-v3"
  "llama-guard-4 http://localhost:8102/v1 meta-llama/Llama-Guard-4-12B"
)

cd "$(dirname "$0")/.."
read -r -a KAAVALI_CMD <<<"${KAAVALI:-uv run kaavali}" # the Docker image sets KAAVALI=kaavali
RESULTS=gpu/results
mkdir -p "$RESULTS"

for entry in "${GUARDS[@]}"; do
  read -r preset url model <<<"$entry"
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
    KAAVALI_DATABASE_URL="sqlite:///$RESULTS/kaavali-gpu.db" \
    "${KAAVALI_CMD[@]}" run --rails "$preset" "${RUN_FLAGS[@]}"
done

find "$RESULTS" -name report.json -print
