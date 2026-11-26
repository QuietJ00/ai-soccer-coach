"""Atomic JSON persistence shared by model artifacts and the raw-data cache."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_json(
    path: str | Path, payload: Any, *, ensure_ascii: bool = True, newline: bool = True
) -> None:
    """Serialize before touching the destination, then atomically replace it."""
    serialized = json.dumps(payload, indent=2, ensure_ascii=ensure_ascii, allow_nan=False)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    try:
        temporary.write_text(serialized + ("\n" if newline else ""), encoding="utf-8")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
