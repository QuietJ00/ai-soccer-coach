"""Tests for the interim (11/30) slide script generator (Issue #51)."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest

from soccer_coach.mdp.reward import RewardScheme
from soccer_coach.mdp.spaces import initial_state
from soccer_coach.mdp.toy_model import ToyTransitionModel
from soccer_coach.solver.value_iteration import solve
from soccer_coach.viz.slides import (
    DEFAULT_DATA_DIR,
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


def test_missing_hybrid_or_cross_eval_individually_marks_pending(tmp_path: Path) -> None:
    """Omitting only params_hybrid.json or only cross_eval.csv shows '결과 대기'."""
    md_no_hybrid = build_interim_slides(hybrid_params_path=tmp_path / "missing_hybrid.json")
    slides_no_hybrid = _split_slides(md_no_hybrid)
    assert f"hybrid {PENDING_TEXT}" in slides_no_hybrid[7]  # Slide 8

    md_no_cross = build_interim_slides(cross_eval_csv=tmp_path / "missing_cross.csv")
    slides_no_cross = _split_slides(md_no_cross)
    assert f"교차 평가 {PENDING_TEXT}" in slides_no_cross[9]  # Slide 10


@pytest.mark.parametrize(
    ("missing_csv", "slide_num"),
    [
        ("sub_cost_sensitivity.csv", 6),
        ("model_vs_dqn.csv", 7),
        ("online_learning.csv", 7),
        ("overfitting.csv", 7),
        ("references.csv", 7),
        ("opponent_performance.csv", 10),
    ],
)
def test_missing_single_data_csv_marks_pending(
    tmp_path: Path, missing_csv: str, slide_num: int
) -> None:
    """Removing any single CSV from data_dir marks that slide with '결과 대기'."""
    copied_dir = tmp_path / "data"
    shutil.copytree(DEFAULT_DATA_DIR, copied_dir)
    target = copied_dir / missing_csv
    if target.exists():
        target.unlink()

    md = build_interim_slides(data_dir=copied_dir)
    slides = _split_slides(md)
    assert PENDING_TEXT in slides[slide_num - 1], (
        f"Slide {slide_num} should show {PENDING_TEXT} when {missing_csv} is missing"
    )


def test_slide9_notes_follow_robust_csv_and_fallback_when_missing(tmp_path: Path) -> None:
    """Slide 9 speaker notes reflect robust_eval.csv dynamically and degrade when missing."""
    # Missing robust_eval.csv: notes must say '결과 대기' and not hardcode 0.75/0.50.
    md_missing = build_interim_slides(robust_eval_csv=tmp_path / "missing_robust.csv")
    slide9_missing = _split_slides(md_missing)[8]
    note_section = slide9_missing.split("Note:", maxsplit=1)[1]
    assert PENDING_TEXT in note_section
    assert "0.75" not in slide9_missing
    assert "0.50" not in slide9_missing

    # Custom robust_eval.csv with different winning weights: notes must update to match.
    custom_csv = tmp_path / "custom_robust.csv"
    custom_csv.write_text(
        "\n".join(
            [
                "policy,solved_on,w_toy,eval_model,value,regret",
                'mix_w0.25,"mix(toy,data)",0.25,toy,1.390000,0.200000',
                'mix_w0.25,"mix(toy,data)",0.25,data,1.380000,0.220000',
                'mix_w0.80,"mix(toy,data)",0.80,toy,1.340000,0.050000',
                'mix_w0.80,"mix(toy,data)",0.80,data,1.350000,0.080000',
                "chase_or_protect,rule,,toy,1.250000,0.300000",
                "chase_or_protect,rule,,data,1.260000,0.310000",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    md_custom = build_interim_slides(robust_eval_csv=custom_csv)
    slide9_custom = _split_slides(md_custom)[8]
    note_custom = slide9_custom.split("Note:", maxsplit=1)[1]
    assert "w_toy=0.25" in note_custom
    assert "w_toy=0.80" in note_custom
    assert "1.380" in note_custom
    assert "0.080" in note_custom
    assert "0.75" not in slide9_custom
    assert "0.50" not in slide9_custom


def test_slides_accept_cross_eval_expected_points_schema(tmp_path: Path) -> None:
    """_summarize_cross_eval accepts both `value` and `expected_points` column names."""
    alt_cross = tmp_path / "cross_eval_alt.csv"
    alt_cross.write_text(
        "\n".join(
            [
                "policy,kind,solved_on,eval_model,expected_points,optimal_points,regret",
                "pi_star_data,mdp,data,toy,0.916,1.378,0.462",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    md = build_interim_slides(cross_eval_csv=alt_cross)
    slide10 = _split_slides(md)[9]
    assert "0.916" in slide10
    assert PENDING_TEXT not in slide10
