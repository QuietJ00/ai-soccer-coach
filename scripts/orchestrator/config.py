"""Constants, agent areas, default runners/models and the run context."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path

AGENTS = ("claude", "codex", "antigravity")
RUNNERS = ("claude", "codex", "agy", "none")

# Shared contract (AGENTS.md): only a human-approved, dedicated PR may touch these.
CONTRACT = (
    "src/soccer_coach/mdp/spaces.py",
    "src/soccer_coach/mdp/transition.py",
    "docs/MDP_SPEC.md",
    "docs/DECISIONS.md",
    "pyproject.toml",
)

# Paths each agent may change (fnmatch patterns; "*" also matches "/").
ALLOWED: dict[str, tuple[str, ...]] = {
    "claude": (
        "src/soccer_coach/mdp/*",
        "src/soccer_coach/solver/*",
        "src/soccer_coach/sim/*",
        "tests/test_*.py",
    ),
    "codex": ("src/soccer_coach/data/*", "tests/test_data*.py"),
    "antigravity": (
        "src/soccer_coach/viz/*",
        "notebooks/*",
        "docs/presentation/*",
        "tests/test_viz*.py",
    ),
}
# Carve-outs from an agent's broad patterns that belong to someone else.
DENIED: dict[str, tuple[str, ...]] = {
    "claude": ("tests/test_data*", "tests/test_viz*", "tests/test_spaces*"),
    "codex": (),
    "antigravity": (),
}

DEFAULT_RUNNER = {"claude": "claude", "codex": "codex", "antigravity": "agy"}
# Reviewer defaults to a different model family than the author.
DEFAULT_REVIEWER = {"claude": "codex", "codex": "claude", "antigravity": "codex"}

# (model, effort) per runner; override with --model RUNNER=MODEL / --effort RUNNER=LEVEL.
# agy encodes the effort in the model name, so its effort is left empty.
DEFAULT_MODELS: dict[str, tuple[str, str]] = {
    "claude": ("opus", "medium"),
    "codex": ("gpt-6.1-sol", "high"),
    "agy": ("gemini-4-neon-medium", ""),
}
RUNNER_BINARY = {"claude": "claude", "codex": "codex", "agy": "agy"}

GATE_STEPS: tuple[tuple[str, ...], ...] = (
    (".venv/bin/ruff", "check", "."),
    (".venv/bin/ruff", "format", "--check", "."),
    (".venv/bin/pytest", "-q"),
)
GATE_TEXT = ".venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/pytest -q"

MAX_DIFF_CHARS = 150_000
TAIL_LINES = 80
CI_POLL_SECONDS = 30
MERGE_METHODS = ("squash", "merge", "rebase")

_print_lock = threading.Lock()


# --------------------------------------------------------------------------- shell plumbing


@dataclass
class Ctx:
    main_repo: Path
    worktrees: Path
    prompt_dir: Path
    log_dir: Path
    dry_run: bool
    timeout: int
    max_budget_usd: float | None
    auto_merge: bool = False
    merge_method: str = "squash"
    ci_timeout: int = 30 * 60
    runner_max_wait: int = 6 * 3600
    models: dict[str, tuple[str, str]] = field(default_factory=lambda: dict(DEFAULT_MODELS))
