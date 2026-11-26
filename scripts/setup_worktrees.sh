#!/usr/bin/env bash
# Create one git worktree (+ its own .venv) per agent, next to this repo.
#   ../ai-soccer-coach-worktrees/{claude,codex,antigravity}
# Usage: scripts/setup_worktrees.sh        (SKIP_VENV=1 to skip venv creation)
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
WT_DIR="${WT_DIR:-$(dirname "$ROOT")/ai-soccer-coach-worktrees}"
mkdir -p "$WT_DIR"
git -C "$ROOT" fetch origin
for agent in claude codex antigravity; do
  dest="$WT_DIR/$agent"
  if [ -d "$dest" ]; then echo "skip: $dest already exists"; continue; fi
  git -C "$ROOT" worktree add -B "agent/$agent" "$dest" origin/main
  if [ "${SKIP_VENV:-0}" != 1 ]; then
    (cd "$dest" && python3 -m venv .venv && .venv/bin/pip install -q -e ".[data,viz,dev]")
  fi
done
git -C "$ROOT" worktree list
