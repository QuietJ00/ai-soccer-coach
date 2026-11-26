"""Tests for the interim (11/30) slide script generator (Issue #51)."""

from __future__ import annotations

import re
from pathlib import Path

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import initial_state
from soccer_coach.mdp.toy_model import ToyTransitionModel
from soccer_coach.solver.value_iteration import solve
from soccer_coach.viz.slides import (
    DEFAULT_OUTPUT,
    PENDING_TEXT,
    build_interim_slides,
    generate_interim_slides,
)
from soccer_coach.viz.style import REPO_ROOT

PRESENTATION_DIR = REPO_ROOT / "docs" / "presentation"
FIGURE_REF_RE = re.compile(r"!\[[^\]]*\]\((figures/[^)]+\.png)\)")


def _split_slides(markdown: str) -> list[str]:
    """Split generated deck into individual slides (excluding the top header)."""
    parts = [chunk.strip() for chunk in markdown.split("\n---\n") if chunk.strip()]
    # First block is the document title/header before the first `---`.
    assert len(parts) >= 2
    return parts[1:]


def test_all_referenced_figures_exist() -> None:
    """(a) Every figures/*.png referenced in the generated Markdown must exist on disk."""
    md = build_interim_slides()
    refs = FIGURE_REF_RE.findall(md)
    assert refs, "Expected at least one figures/*.png reference"

    for rel_path in refs:
        full_path = PRESENTATION_DIR / rel_path
        assert full_path.is_file(), f"Missing referenced figure: {rel_path}"

    slides = _split_slides(md)
    assert 8 <= len(slides) <= 12
    for idx, slide in enumerate(slides, start=1):
        slide_refs = FIGURE_REF_RE.findall(slide)
        assert 1 <= len(slide_refs) <= 2, f"Slide {idx} should reference 1-2 figures"


def test_each_slide_has_lecture_concept_and_speaker_note() -> None:
    """(b) Every slide includes a COSE361 lecture concept line and a `Note:` speaker block."""
    md = build_interim_slides()
    slides = _split_slides(md)
    assert len(slides) == 10

    for idx, slide in enumerate(slides, start=1):
        lines = [line.strip() for line in slide.splitlines()]
        concept_lines = [line for line in lines if line.startswith("**강의 개념:**")]
        assert len(concept_lines) == 1, f"Slide {idx} missing **강의 개념:** line"
        assert len(concept_lines[0]) > len("**강의 개념:** "), f"Slide {idx} has empty concept"

        note_indices = [i for i, line in enumerate(lines) if line.startswith("Note:")]
        assert len(note_indices) == 1, f"Slide {idx} missing Note: block"
        note_body = [line for line in lines[note_indices[0] + 1 :] if line]
        assert 2 <= len(note_body) <= 4, f"Slide {idx} should have 2-4 speaker note lines"


def test_toy_v_star_matches_solve_to_three_decimals() -> None:
    """(c) Toy league V*(s0) reported in slides matches `solve()` to 3 decimal places."""
    values, _ = solve(ToyTransitionModel(), RewardScheme.LEAGUE, sub_cost=0.02)
    expected = f"{values[initial_state()]:.3f}"

    md = build_interim_slides(sub_cost=0.02)
    assert f"V*(s0)={expected}" in md
    assert expected in md


def test_missing_csvs_fall_back_to_pending_without_error(tmp_path: Path) -> None:
    """(d) Missing CSV/JSON inputs degrade gracefully to '결과 대기' instead of failing."""
    empty_dir = tmp_path / "empty_data"
    empty_dir.mkdir()

    md = build_interim_slides(
        data_dir=empty_dir,
        params_path=tmp_path / "no_params.json",
        hybrid_params_path=tmp_path / "no_hybrid.json",
        cross_eval_csv=tmp_path / "no_cross.csv",
        robust_eval_csv=tmp_path / "no_robust.csv",
    )

    slides = _split_slides(md)
    assert len(slides) == 10
    # Slides 6 (sub_cost), 7 (learning), 8 (data model), 9 (robustness), 10 (opponents)
    for slide_num in (6, 7, 8, 9, 10):
        assert PENDING_TEXT in slides[slide_num - 1], (
            f"Slide {slide_num} should show {PENDING_TEXT}"
        )


def test_generate_interim_slides_writes_file(tmp_path: Path) -> None:
    """CLI helper writes the generated Markdown file and matches the committed deck."""
    out = generate_interim_slides(tmp_path / "interim_slides.md")
    assert out.is_file()
    generated = out.read_text(encoding="utf-8")
    assert DEFAULT_OUTPUT.is_file()
    assert DEFAULT_OUTPUT.read_text(encoding="utf-8") == generated
