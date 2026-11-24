#!/usr/bin/env bash
# Rebase the current branch onto the latest origin/main.
set -euo pipefail
git fetch origin
git rebase origin/main
echo "rebased $(git branch --show-current) onto origin/main"
