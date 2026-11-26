"""Shared matplotlib styling, color palette, Korean font setup, and figure export."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib
from matplotlib import font_manager, rcParams
from matplotlib.figure import Figure

from soccer_coach.mdp.spaces import Action, Fatigue, Stance, State, SubType
from soccer_coach.mdp.transition import TransitionModel

KOREAN_FONT_CANDIDATES = ("NanumGothic", "AppleGothic", "Malgun Gothic")

# Colorblind-aware semantic colors (always paired with text labels).
STANCE_COLORS: dict[Stance, str] = {
    Stance.DEFENSIVE: "#2B6CB0",  # blue
    Stance.BALANCED: "#CBD5E0",  # neutral gray
    Stance.ATTACKING: "#C53030",  # red
}

STANCE_TEXT_COLORS: dict[Stance, str] = {
    Stance.DEFENSIVE: "#FFFFFF",
    Stance.BALANCED: "#1A202C",
    Stance.ATTACKING: "#FFFFFF",
}

STANCE_SHORT: dict[Stance, str] = {
    Stance.DEFENSIVE: "D",
    Stance.BALANCED: "B",
    Stance.ATTACKING: "A",
}

SUB_SYMBOLS: dict[SubType, str] = {
    SubType.NONE: "",
    SubType.LIKE_FOR_LIKE: "↔",
    SubType.ATTACKING: "▲",
    SubType.DEFENSIVE: "▼",
}

FATIGUE_LABELS_KO: dict[Fatigue, str] = {
    Fatigue.LOW: "낮음",
    Fatigue.MID: "중간",
    Fatigue.HIGH: "높음",
}

FATIGUE_LABELS_EN: dict[Fatigue, str] = {
    Fatigue.LOW: "Low",
    Fatigue.MID: "Mid",
    Fatigue.HIGH: "High",
}

REPO_ROOT = Path(__file__).resolve().parents[3]
FIGURES_DIR = REPO_ROOT / "docs" / "presentation" / "figures"
DATA_DIR = REPO_ROOT / "docs" / "presentation" / "data"

_CONFIGURED = False
HAS_KOREAN_FONT = False
ACTIVE_FONT: str | None = None


def configure_style() -> bool:
    """Configure matplotlib font and global styling once. Returns True if Korean font is active."""
    global _CONFIGURED, HAS_KOREAN_FONT, ACTIVE_FONT
    if _CONFIGURED:
        return HAS_KOREAN_FONT

    installed = {f.name for f in font_manager.fontManager.ttflist}
    for candidate in KOREAN_FONT_CANDIDATES:
        if candidate in installed:
            rcParams["font.family"] = [candidate, "DejaVu Sans"]
            HAS_KOREAN_FONT = True
            ACTIVE_FONT = candidate
            break
    else:
        rcParams["font.family"] = ["DejaVu Sans"]
        HAS_KOREAN_FONT = False
        ACTIVE_FONT = None

    rcParams["axes.unicode_minus"] = False
    rcParams["figure.facecolor"] = "white"
    rcParams["axes.facecolor"] = "white"
    rcParams["axes.edgecolor"] = "#4A5568"
    rcParams["axes.linewidth"] = 0.8
    rcParams["savefig.facecolor"] = "white"
    rcParams["savefig.bbox"] = "tight"
    _CONFIGURED = True
    return HAS_KOREAN_FONT


def label(ko: str, en: str) -> str:
    """Return Korean label when a Korean font is available, otherwise English fallback."""
    configure_style()
    return ko if HAS_KOREAN_FONT else en


def stance_name(stance: Stance) -> str:
    names = {
        Stance.DEFENSIVE: label("수비 (D)", "Defensive (D)"),
        Stance.BALANCED: label("균형 (B)", "Balanced (B)"),
        Stance.ATTACKING: label("공격 (A)", "Attacking (A)"),
    }
    return names[stance]


def sub_legend_text() -> str:
    return label(
        "교체 기호: ↔ 동일 포지션  ▲ 공격수 투입  ▼ 수비수 투입",
        "Sub symbols: ↔ Like-for-like  ▲ Attacking  ▼ Defensive",
    )


def fixed_vars_caption(subs_left: int, man_adv: int, fatigue: Fatigue | str) -> str:
    if man_adv == 0:
        man_ko, man_en = "수적 동수 (0)", "even players (0)"
    elif man_adv > 0:
        man_ko, man_en = f"수적 우위 (+{man_adv})", f"man advantage (+{man_adv})"
    else:
        man_ko, man_en = f"수적 열세 ({man_adv})", f"man down ({man_adv})"

    if fatigue == "typical":
        fat_ko, fat_en = "시간대별 대표값", "typical by minute"
    else:
        f = Fatigue(fatigue)
        fat_ko, fat_en = FATIGUE_LABELS_KO[f], FATIGUE_LABELS_EN[f]

    return label(
        f"고정한 변수: 남은 교체 {subs_left}, {man_ko}, 체력 = {fat_ko}",
        f"Fixed state vars: subs left = {subs_left}, {man_en}, fatigue = {fat_en}",
    )


def save(
    fig: Figure,
    name: str,
    out_dir: Path | None = None,
    dpi: int = 200,
    close: bool = False,
) -> Path:
    """Save figure as PNG in `docs/presentation/figures/<name>.png` (default) at 200 dpi."""
    target_dir = out_dir if out_dir is not None else FIGURES_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    filename = name if name.endswith(".png") else f"{name}.png"
    path = target_dir / filename
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    if close:
        matplotlib.pyplot.close(fig)
    return path


def read_csv_rows(path: Path | str) -> list[dict[str, str]]:
    """Read a UTF-8 CSV file into a list of row dicts."""
    with Path(path).open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_csv_rows(
    path: Path | str,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, object]],
) -> Path:
    """Write row dicts to a UTF-8 CSV file with LF line endings, creating parent dirs."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return dest


class CachedTransitionModel:
    """Memoizing wrapper around an immutable TransitionModel for repeated viz solves/MC evals."""

    def __init__(self, model: TransitionModel) -> None:
        self._model = model
        self._cache: dict[tuple[State, Action], list[tuple[State, float]]] = {}

    def outcomes(self, state: State, action: Action) -> list[tuple[State, float]]:
        key = (state, action)
        cached = self._cache.get(key)
        if cached is None:
            cached = self._model.outcomes(state, action)
            self._cache[key] = cached
        return cached
