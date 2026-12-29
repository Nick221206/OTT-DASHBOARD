import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from pitch_infer import (
    normalize_platform_cols,
    validate_pitch_inputs,
    predict_pitch_full,
)


def test_normalize_platform_cols():
    assert normalize_platform_cols(["Prime Video", "Disney+", "Netflix"]) == [
        "Prime_Video",
        "Disney_Plus",
        "Netflix",
    ]
    assert normalize_platform_cols(["Prime_Video", "Prime Video"]) == ["Prime_Video"]
    assert normalize_platform_cols([]) == []


def test_validate_future_year_and_runtime_warnings():
    info = validate_pitch_inputs(
        year=2028,
        runtime=20,
        is_tv=False,
        platforms=[],
        genres=["Drama"],
        age="16+",
        story="Short story",
    )
    assert info["model_year"] == 2021
    assert info["use_story_model"] is False
    assert any("clamped to 2021" in w for w in info["warnings"])
    assert any("Unusual movie runtime" in w for w in info["warnings"])
    assert any("platform-agnostic" in w for w in info["warnings"])
    assert any("very short" in w for w in info["warnings"])


def test_predict_pitch_full_metadata_and_story_modes():
    manual = predict_pitch_full(
        year=2020,
        runtime=45,
        is_tv=True,
        platforms=["Hulu"],
        genres=["Documentary"],
        age="16+",
        model_name="Random Forest",
        story="",
    )
    assert "Metadata-only" in manual["mode"]
    assert 1.0 <= manual["rating_lo"] <= manual["rating_point"] <= manual["rating_hi"] <= 10.0
    assert 0.0 <= manual["prob_7plus"] <= 1.0
    assert manual["agreement"] in ("High", "Moderate", "Low (mixed signal)")
    assert "positive" in manual["drivers"] and "negative" in manual["drivers"]

    story_res = predict_pitch_full(
        year=2026,
        runtime=110,
        is_tv=False,
        platforms=["Netflix"],
        genres=["Crime", "Drama", "Thriller"],
        age="18+",
        model_name="XGBoost",
        story="A retired detective in Mumbai investigates a dark conspiracy after his former partner disappears.",
    )
    assert story_res["mode"] == "Story + Metadata (v2)"
    assert story_res["input_summary"]["model_year"] == 2021
    assert 1.0 <= story_res["rating_lo"] <= story_res["rating_point"] <= story_res["rating_hi"] <= 10.0
    assert len(story_res["matched_terms"]) > 0


def test_tv_documentary_beats_horror_movie():
    doc_tv = predict_pitch_full(
        year=2020,
        runtime=50,
        is_tv=True,
        platforms=["Netflix"],
        genres=["Documentary", "History"],
        age="16+",
        model_name="XGBoost",
    )
    horror_mv = predict_pitch_full(
        year=2020,
        runtime=90,
        is_tv=False,
        platforms=["Prime Video"],
        genres=["Horror"],
        age="18+",
        model_name="XGBoost",
    )
    assert doc_tv["rating_point"] > horror_mv["rating_point"]
    assert doc_tv["prob_7plus"] > horror_mv["prob_7plus"]
