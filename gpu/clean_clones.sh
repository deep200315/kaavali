#!/usr/bin/env bash
# Build or refresh a clean sibling layout for Kaggle pushes, away from the shared checkouts that
# other sessions edit:
#   <DIR>/04-kaavali   this repo at its current HEAD (committed code only)
#   <DIR>/00-runlog    at RUNLOG_REF, the version uv.lock records
#   <DIR>/00-vastgpu   at VASTGPU_REF, so the vastgpu that pushes is the locked one
# then `uv sync --locked` in <DIR>/04-kaavali. Push from there, never from the shared tree:
#   bash gpu/clean_clones.sh [DIR]          # default ~/vastgpu-clean/p4
#   cd <DIR>/04-kaavali && VASTGPU_KAGGLE_USER=deepthanushk uv run vastgpu --project . run-all --stage t4-smoke --yes
# run-all pulls into <DIR>/04-kaavali/gpu/results/kaggle-*; copy that into the shared checkout to
# commit it. vastgpu keeps its ledger and run state in ~/.vastgpu, so after an interrupted
# run-all, `vastgpu --project <shared 04-kaavali> pull --stage <stage>` also works.
set -euo pipefail

RUNLOG_REF="${RUNLOG_REF:-v0.1.0}"
VASTGPU_REF="${VASTGPU_REF:-v0.10.0}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PORTFOLIO="$(dirname "$HERE")"
DIR="${1:-$HOME/vastgpu-clean/p4}"

if [[ -n "$(git -C "$HERE" status --porcelain)" ]]; then
  echo "$HERE has uncommitted changes; commit them first (a push ships HEAD only)" >&2
  exit 1
fi

clone() { # source ref destination: a detached, clean checkout of ref
  local src="$1" ref="$2" dest="$3"
  if [[ -d "$dest/.git" ]]; then
    git -C "$dest" fetch -q --tags "$src" "+refs/heads/*:refs/remotes/origin/*"
  else
    git clone -q "$src" "$dest"
  fi
  git -C "$dest" checkout -q --detach "$ref"
  if [[ -n "$(git -C "$dest" status --porcelain)" ]]; then
    echo "$dest has local changes; remove it and rerun" >&2
    exit 1
  fi
  echo "$(basename "$dest") at $(git -C "$dest" rev-parse --short HEAD) ($ref)"
}

mkdir -p "$DIR"
clone "$HERE" "$(git -C "$HERE" rev-parse HEAD)" "$DIR/04-kaavali"
clone "$PORTFOLIO/00-runlog" "$RUNLOG_REF" "$DIR/00-runlog"
clone "$PORTFOLIO/00-vastgpu" "$VASTGPU_REF" "$DIR/00-vastgpu"
(cd "$DIR/04-kaavali" && uv sync -q --locked)
(cd "$DIR/04-kaavali" && uv run vastgpu --project . check)
echo "ready: cd $DIR/04-kaavali"
