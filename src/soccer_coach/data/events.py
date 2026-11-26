"""Shared raw StatsBomb name and regulation-event ordering helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def event_name(value: Any) -> str:
    return value.get("name", "") if isinstance(value, Mapping) else str(value or "")


def event_minute(event: Mapping[str, Any]) -> float:
    return float(event.get("minute", 0)) + float(event.get("second", 0)) / 60


def event_clock(event: Mapping[str, Any]) -> tuple[int, float, int]:
    return int(event["period"]), event_minute(event), int(event.get("index", 0))
