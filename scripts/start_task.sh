#!/usr/bin/env bash
# Claim a GitHub issue and branch off the latest origin/main.
# Usage: scripts/start_task.sh <issue-number> <short-slug>
set -euo pipefail
[ $# -ge 2 ] || { echo "usage: $0 <issue-number> <short-slug>"; exit 1; }
issue="$1"; slug="$2"
agent="${AGENT_NAME:-$(basename "$(git rev-parse --show-toplevel)")}"
case "$agent" in
  claude|codex|antigravity) ;;
  *) echo "error: run inside an agent worktree (claude/codex/antigravity) or set AGENT_NAME"; exit 1 ;;
esac
if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "error: working tree has uncommitted changes"; exit 1
fi
if gh issue view "$issue" --json labels -q '.labels[].name' | grep -qx 'status:in-progress'; then
  echo "error: issue #$issue is already in progress (claimed by another agent?)"; exit 1
fi
branch="$agent/$issue-$slug"
git fetch origin
git switch -c "$branch" origin/main
gh issue edit "$issue" --add-label "agent:$agent,status:in-progress" >/dev/null
gh issue comment "$issue" --body "[$agent] started on branch \`$branch\`" >/dev/null
echo "started: $branch"
