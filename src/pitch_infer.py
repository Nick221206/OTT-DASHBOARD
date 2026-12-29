import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

PLAT_NAME_TO_COL = {
    "Netflix": "Netflix",
    "Hulu": "Hulu",
    "Prime Video": "Prime_Video",
    "Disney+": "Disney_Plus",
}
PLAT_COL_TO_NAME = {v: k for k, v in PLAT_NAME_TO_COL.items()}
ALL_PLAT_COLS = list(PLAT_NAME_TO_COL.values())

TRAIN_MIN_YEAR = 1904
TRAIN_MAX_YEAR = 2021
STORY_MIN_WORDS_FOR_V2 = 5

# Empirical 80th-percentile |y_true - y_pred| on the stratified 20% test split
# (see models/pitch_reg_comparison.csv; raw RF 10-90% tree quantiles only covered 63.9%).
Q80_ABS_ERROR = {
    "Random Forest": 1.173,
    "XGBoost": 1.189,
}

# Dataset base rates (platform_clean.csv, n=12,569 rated titles)
BASE_RATE_7PLUS = {
    "All": 0.381,
    "Movie": 0.236,
    "TV Show": 0.621,
}

TYPICAL_RUNTIME = {
    False: 95,  # Movie median-ish reference
    True: 45,   # TV Show episode reference
}

VERDICT_HIGH = 0.60
VERDICT_LOW = 0.40

_model_cache = None


def make_key(s):
    """'The Office (US)!' -> 'theofficeus' : used to match titles across files."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


def normalize_platform_cols(platforms):
    """Accept display names ('Prime Video') or column names ('Prime_Video')."""
    cols = []
    for p in platforms or []:
        c = PLAT_NAME_TO_COL.get(p, p)
        if c in ALL_PLAT_COLS and c not in cols:
            cols.append(c)
    return cols


def load_pitch_models():
    """Load v2 (story + metadata) and v1 (metadata-only) model bundles once per process."""
    global _model_cache
    if _model_cache is not None:
        return _model_cache

    cols = joblib.load(MODELS / "pitch_feature_columns.joblib")
    tfidf = joblib.load(MODELS / "pitch_tfidf.joblib")
    models = {
        "Random Forest": (
            joblib.load(MODELS / "pitch_reg_rf.joblib"),
            joblib.load(MODELS / "pitch_clf_rf.joblib"),
        ),
        "XGBoost": (
            joblib.load(MODELS / "pitch_reg_xgb.joblib"),
            joblib.load(MODELS / "pitch_clf_xgb.joblib"),
        ),
    }
    _model_cache = (cols, tfidf, models)
    return _model_cache


def load_v1_metadata_models():
    """Load v1 metadata-only classifiers (used when no story text is provided)."""
    v1_cols = joblib.load(MODELS / "feature_columns.joblib")
    v1_models = {
        "Random Forest": joblib.load(MODELS / "random_forest.joblib"),
        "XGBoost": joblib.load(MODELS / "xgboost.joblib"),
    }
    return v1_cols, v1_models


def validate_pitch_inputs(year, runtime, is_tv, platforms, genres, age, story=""):
    """Normalize inputs and collect honest data-coverage / sanity warnings."""
    warnings = []
    clean_story = (story or "").strip()
    word_count = len(clean_story.split())
    plat_cols = normalize_platform_cols(platforms)
    clean_genres = list(dict.fromkeys(g for g in (genres or []) if g))
    clean_age = age or "Unknown"

    raw_year = int(year)
    model_year = raw_year
    if raw_year > TRAIN_MAX_YEAR:
        model_year = TRAIN_MAX_YEAR
        warnings.append(
            f"Release year {raw_year} is beyond the training catalogue ({TRAIN_MIN_YEAR}–{TRAIN_MAX_YEAR}); "
            f"clamped to {TRAIN_MAX_YEAR} for tree inference."
        )
    elif raw_year < 1950:
        model_year = max(TRAIN_MIN_YEAR, raw_year)
        warnings.append(
            f"Titles released before 1950 represent less than 2.5% of the training data — treat estimates cautiously."
        )

    clean_runtime = float(runtime)
    if is_tv:
        if clean_runtime < 15 or clean_runtime > 110:
            warnings.append(
                f"Unusual TV episode runtime ({int(clean_runtime)} min). Most series fall between 20–75 min per episode."
            )
    else:
        if clean_runtime < 50 or clean_runtime > 210:
            warnings.append(
                f"Unusual movie runtime ({int(clean_runtime)} min). Most feature films fall between 75–160 min."
            )

    if len(plat_cols) == 0:
        warnings.append(
            "No platform selected — running in platform-agnostic mode (all platform flags set to 0)."
        )

    if 0 < word_count < STORY_MIN_WORDS_FOR_V2:
        warnings.append(
            f"Story is very short ({word_count} words); using metadata-only classification to avoid noisy text features."
        )

    if len(clean_genres) > 4:
        warnings.append(
            f"{len(clean_genres)} genres selected — multi-genre combinations above 4 are rare in the catalogue."
        )

    return {
        "raw_year": raw_year,
        "model_year": model_year,
        "runtime": clean_runtime,
        "is_tv": bool(is_tv),
        "plat_cols": plat_cols,
        "plat_names": [PLAT_COL_TO_NAME.get(c, c) for c in plat_cols],
        "genres": clean_genres,
        "age": clean_age,
        "story": clean_story,
        "word_count": word_count,
        "use_story_model": word_count >= STORY_MIN_WORDS_FOR_V2,
        "warnings": warnings,
    }


def build_row(year, runtime, is_tv, platforms, genres, age, cols, tfidf, story=""):
    """Construct a single-row v2 feature DataFrame matching training columns."""
    row = pd.DataFrame(0.0, index=[0], columns=cols)

    def put(c, v):
        if c in row.columns:
            row.loc[0, c] = v

    plat_cols = normalize_platform_cols(platforms)
    put("year", year)
    put("runtime", runtime)
    put("is_tv", int(is_tv))
    for p in plat_cols:
        put(p, 1)
    for g in genres:
        put(f"genre_{g}", 1)
    put(f"age_{age}", 1)

    # derived (must match train_pitch_v2.py)
    put("decade", int(year // 10 * 10))
    put("is_recent", int(year >= 2015))
    put("platform_count", len(plat_cols))

    text_cols = [c for c in cols if c.startswith("text_")]
    if text_cols and tfidf is not None and (story or "").strip():
        text_vec = tfidf.transform([story])
        arr = text_vec.toarray()[0]
        for idx, c in enumerate(text_cols):
            val = float(arr[idx])
            if val != 0.0:
                put(c, val)

    return row


def build_v1_row(year, runtime, is_tv, platforms, genres, age, v1_cols):
    """Construct a single-row v1 metadata-only feature DataFrame."""
    row = pd.DataFrame(0.0, index=[0], columns=v1_cols)

    def put(c, v):
        if c in row.columns:
            row.loc[0, c] = v

    plat_cols = normalize_platform_cols(platforms)
    put("year", year)
    put("runtime", runtime)
    put("is_tv", int(is_tv))
    for p in plat_cols:
        put(p, 1)
    for g in genres:
        put(f"genre_{g}", 1)
    put(f"age_{age}", 1)
    return row


def get_matched_story_terms(story, tfidf, top_k=6):
    """Return top readable TF-IDF terms/bigrams present in the story."""
    if not story or tfidf is None or not story.strip():
        return []
    vec = tfidf.transform([story]).toarray()[0]
    nz = np.where(vec > 0)[0]
    if len(nz) == 0:
        return []
    names = tfidf.get_feature_names_out()
    ranked = sorted(nz, key=lambda i: -vec[i])[:top_k]
    return [(str(names[i]), round(float(vec[i]), 3)) for i in ranked]


def predict_with_interval(reg_model, row_df, model_name="Random Forest"):
    """Point prediction + empirical ~80% interval (+ raw RF tree quantiles if available)."""
    point = float(reg_model.predict(row_df)[0])
    point_clamped = float(np.clip(point, 1.0, 10.0))

    raw_lo, raw_hi = None, None
    if hasattr(reg_model, "estimators_"):
        x_np = row_df.to_numpy()
        tree_preds = np.stack([t.predict(x_np)[0] for t in reg_model.estimators_])
        raw_lo = float(np.clip(np.percentile(tree_preds, 10), 1.0, 10.0))
        raw_hi = float(np.clip(np.percentile(tree_preds, 90), 1.0, 10.0))

    half_width = Q80_ABS_ERROR.get(model_name, 1.18)
    lo = float(np.clip(point_clamped - half_width, 1.0, 10.0))
    hi = float(np.clip(point_clamped + half_width, 1.0, 10.0))
    return point_clamped, lo, hi, raw_lo, raw_hi


def _verdict_from_prob(prob_7plus):
    if prob_7plus >= VERDICT_HIGH:
        return "Likely 7.0+", "success"
    if prob_7plus >= VERDICT_LOW:
        return "Uncertain", "warning"
    return "Unlikely 7.0+", "info"


def compute_local_drivers(
    base_rating,
    base_prob,
    reg_model,
    clf_model,
    cols,
    tfidf,
    year,
    runtime,
    is_tv,
    plat_cols,
    genres,
    age,
    story,
    use_story_model,
    v1_cols=None,
    v1_clf=None,
):
    """Directional local explanation via counterfactual ablations for the selected model."""
    def eval_config(
        y=year, rt=runtime, tv=is_tv, pc=plat_cols, gs=genres, ag=age, st=story
    ):
        r_df = build_row(y, rt, tv, pc, gs, ag, cols, tfidf, story=st if use_story_model else "")
        r_val = float(np.clip(reg_model.predict(r_df)[0], 1.0, 10.0))
        if use_story_model or v1_clf is None or v1_cols is None:
            p_val = float(clf_model.predict_proba(r_df)[0, 1])
        else:
            r1 = build_v1_row(y, rt, tv, pc, gs, ag, v1_cols)
            p_val = float(v1_clf.predict_proba(r1)[0, 1])
        return r_val, p_val

    drivers = []

    def add_driver(label, detail, alt_r, alt_p):
        dr = base_rating - alt_r
        dp = base_prob - alt_p
        if abs(dr) >= 0.03 or abs(dp) >= 0.015:
            drivers.append(
                {
                    "factor": label,
                    "detail": detail,
                    "delta_rating": round(dr, 2),
                    "delta_prob": round(dp, 3),
                }
            )

    # 1. Each active genre (vs removing that genre)
    if len(genres) >= 1:
        for g in genres:
            alt_gs = [x for x in genres if x != g]
            alt_r, alt_p = eval_config(gs=alt_gs)
            add_driver(f"Genre: {g}", "vs without this genre", alt_r, alt_p)

    # 2. Format (Movie vs TV Show)
    alt_r, alt_p = eval_config(tv=not is_tv)
    fmt_name = "TV Show" if is_tv else "Movie"
    other_fmt = "Movie" if is_tv else "TV Show"
    add_driver(f"Format: {fmt_name}", f"vs {other_fmt} at same runtime", alt_r, alt_p)

    # 3. Runtime (vs typical median for this format)
    ref_rt = TYPICAL_RUNTIME[bool(is_tv)]
    if abs(runtime - ref_rt) >= 10:
        alt_r, alt_p = eval_config(rt=ref_rt)
        add_driver(
            f"Runtime: {int(runtime)} min",
            f"vs typical {ref_rt} min",
            alt_r,
            alt_p,
        )

    # 4. Each selected platform (vs removing it)
    for p in plat_cols:
        alt_pc = [x for x in plat_cols if x != p]
        alt_r, alt_p = eval_config(pc=alt_pc)
        add_driver(
            f"Platform: {PLAT_COL_TO_NAME.get(p, p)}",
            "vs without this platform",
            alt_r,
            alt_p,
        )

    # 5. Age rating (vs Unknown)
    if age != "Unknown":
        alt_r, alt_p = eval_config(ag="Unknown")
        add_driver(f"Age rating: {age}", "vs Unknown", alt_r, alt_p)

    # 6. Story text (vs empty story)
    if use_story_model and story:
        alt_r, alt_p = eval_config(st="")
        add_driver("Story synopsis (TF-IDF)", "vs metadata only", alt_r, alt_p)

    # 7. Release era (vs 2016 benchmark)
    if abs(year - 2016) >= 5:
        alt_r, alt_p = eval_config(y=2016)
        add_driver(f"Release era: {year}", "vs 2016", alt_r, alt_p)

    positive = sorted(
        [d for d in drivers if d["delta_rating"] > 0 or (abs(d["delta_rating"]) < 0.01 and d["delta_prob"] > 0)],
        key=lambda d: (-d["delta_rating"], -d["delta_prob"]),
    )
    negative = sorted(
        [d for d in drivers if d["delta_rating"] < 0 or (abs(d["delta_rating"]) < 0.01 and d["delta_prob"] < 0)],
        key=lambda d: (d["delta_rating"], d["delta_prob"]),
    )
    return {"positive": positive[:4], "negative": negative[:4]}


def compute_what_if(
    base_rating,
    base_prob,
    reg_model,
    clf_model,
    cols,
    tfidf,
    year,
    runtime,
    is_tv,
    plat_cols,
    genres,
    age,
    story,
    use_story_model,
    v1_cols=None,
    v1_clf=None,
):
    """Test realistic creative/distribution levers and return highest-impact tweaks."""
    def eval_config(y=year, rt=runtime, tv=is_tv, pc=plat_cols, gs=genres, ag=age):
        r_df = build_row(y, rt, tv, pc, gs, ag, cols, tfidf, story=story if use_story_model else "")
        r_val = float(np.clip(reg_model.predict(r_df)[0], 1.0, 10.0))
        if use_story_model or v1_clf is None or v1_cols is None:
            p_val = float(clf_model.predict_proba(r_df)[0, 1])
        else:
            r1 = build_v1_row(y, rt, tv, pc, gs, ag, v1_cols)
            p_val = float(v1_clf.predict_proba(r1)[0, 1])
        return r_val, p_val

    suggestions = []

    def try_option(label, **kwargs):
        r_val, p_val = eval_config(**kwargs)
        dr = r_val - base_rating
        dp = p_val - base_prob
        if dr >= 0.12 or dp >= 0.05:
            suggestions.append(
                {
                    "change": label,
                    "new_rating": round(r_val, 1),
                    "new_prob": round(p_val, 3),
                    "delta_rating": round(dr, 2),
                    "delta_prob": round(dp, 3),
                }
            )

    # Format switch at natural runtime
    if not is_tv:
        try_option("Develop as a 45-min TV / limited series", tv=True, rt=45)
    else:
        try_option("Develop as a 105-min feature film", tv=False, rt=105)

    # Runtime adjustment
    if not is_tv and runtime < 120:
        try_option("Extend runtime to 125 min", rt=125)
    if is_tv and runtime < 55:
        try_option("Extend episode runtime to 55 min", rt=55)
    if not is_tv and runtime > 110:
        try_option("Tighten runtime to 95 min", rt=95)

    # Alternative single platform options
    for alt_col, alt_name in PLAT_COL_TO_NAME.items():
        if alt_col not in plat_cols and len(plat_cols) <= 1:
            try_option(f"Target {alt_name} instead", pc=[alt_col])

    # Add high-performing companion genre if not already selected
    for g in ("Documentary", "History", "Biography", "Animation"):
        if g not in genres and f"genre_{g}" in cols and len(genres) < 3:
            try_option(f"Blend with {g}", gs=genres + [g])

    suggestions.sort(key=lambda s: (-s["delta_prob"], -s["delta_rating"]))
    return suggestions[:3]


# Real story themes that correlate with 7.0+ IMDb ratings in the matched Netflix
# training descriptions (n >= 35 titles per word).
STORY_THEME_CANDIDATES = [
    ("true", "Ground the story in real events or a true-inspired case (56% of similar titles score 7.0+)."),
    ("change", "Focus on personal transformation or a character driving meaningful change (61% score 7.0+)."),
    ("friendship", "Deepen the human bond or central friendship driving the plot (57% score 7.0+)."),
    ("history", "Weave in a richer historical backdrop or era context (50% score 7.0+)."),
    ("case", "Anchor the tension around a layered mystery or central investigation (50% score 7.0+)."),
    ("power", "Raise the stakes with a psychological or political power struggle (55% score 7.0+)."),
    ("writer", "Give the lead a distinct inner life, craft, or creative pursuit (58% score 7.0+)."),
]

# Real cliché keywords from the dataset that correlate with < 7.0 IMDb ratings.
LOW_RATING_CLICHE_TERMS = {
    "faces": 0.09,
    "force": 0.14,
    "girlfriend": 0.14,
    "wedding": 0.15,
    "criminal": 0.15,
    "powers": 0.16,
    "rescue": 0.16,
    "deadly": 0.16,
    "couple": 0.17,
    "moves": 0.19,
}


def suggest_story_angles(
    story,
    base_rating,
    base_prob,
    reg_model,
    clf_model,
    cols,
    tfidf,
    year,
    runtime,
    is_tv,
    plat_cols,
    genres,
    age,
):
    """Return genuine story-level advice: cliché flags + themes that lift this pitch."""
    low_story = (story or "").lower()
    cliche_notes = []
    for word, rate in sorted(LOW_RATING_CLICHE_TERMS.items(), key=lambda kv: kv[1]):
        if re.search(rf"\b{re.escape(word)}\b", low_story):
            cliche_notes.append(
                f"Your pitch uses **\"{word}\"** — only {rate:.0%} of titles with that pattern score 7.0+. "
                "Try framing it with deeper character stakes instead of formulaic plot words."
            )

    story_ideas = []
    for kw, advice in STORY_THEME_CANDIDATES:
        if re.search(rf"\b{re.escape(kw)}\b", low_story):
            continue
        test_story = f"{story.strip()} {kw}".strip()
        r_df = build_row(year, runtime, is_tv, plat_cols, genres, age, cols, tfidf, story=test_story)
        new_r = float(np.clip(reg_model.predict(r_df)[0], 1.0, 10.0))
        new_p = float(clf_model.predict_proba(r_df)[0, 1])
        dr = new_r - base_rating
        dp = new_p - base_prob
        if dr >= 0.02 or dp >= 0.01:
            story_ideas.append(
                {
                    "keyword": kw,
                    "advice": advice,
                    "new_rating": round(new_r, 1),
                    "new_prob": round(new_p, 3),
                    "delta_rating": round(dr, 2),
                    "delta_prob": round(dp, 3),
                }
            )

    story_ideas.sort(key=lambda s: (-s["delta_prob"], -s["delta_rating"]))
    # If the specific model didn't jump on a single word, still show top 2 data-backed themes
    if not story_ideas:
        for kw, advice in STORY_THEME_CANDIDATES[:2]:
            if not re.search(rf"\b{re.escape(kw)}\b", low_story):
                story_ideas.append(
                    {
                        "keyword": kw,
                        "advice": advice,
                        "new_rating": None,
                        "new_prob": None,
                        "delta_rating": 0.0,
                        "delta_prob": 0.0,
                    }
                )
    return {"cliches": cliche_notes[:3], "ideas": story_ideas[:3]}


def predict_pitch_full(
    year,
    runtime,
    is_tv,
    platforms,
    genres,
    age,
    model_name="Random Forest",
    story="",
    bundle=None,
    v1_bundle=None,
):
    """Unified, validated, explainable prediction pipeline for EVERY pitch entry point."""
    info = validate_pitch_inputs(year, runtime, is_tv, platforms, genres, age, story)
    if not info["genres"]:
        raise ValueError("At least one genre is required for prediction.")

    cols, tfidf, models = bundle if bundle is not None else load_pitch_models()
    if model_name not in models:
        raise ValueError(f"Unknown model_name: {model_name}")

    v1_cols, v1_models = v1_bundle if v1_bundle is not None else load_v1_metadata_models()
    other_name = "XGBoost" if model_name == "Random Forest" else "Random Forest"

    reg_model, clf_model = models[model_name]
    other_reg, other_clf = models[other_name]

    use_story = info["use_story_model"]
    row_v2 = build_row(
        info["model_year"],
        info["runtime"],
        info["is_tv"],
        info["plat_cols"],
        info["genres"],
        info["age"],
        cols,
        tfidf,
        story=info["story"] if use_story else "",
    )

    rating_pt, rating_lo, rating_hi, raw_lo, raw_hi = predict_with_interval(
        reg_model, row_v2, model_name=model_name
    )
    other_rating = float(np.clip(other_reg.predict(row_v2)[0], 1.0, 10.0))

    if use_story:
        prob_7plus = float(clf_model.predict_proba(row_v2)[0, 1])
        other_prob = float(other_clf.predict_proba(row_v2)[0, 1])
        mode_label = "Story + Metadata (v2)"
        v1_clf_for_drivers = None
    else:
        row_v1 = build_v1_row(
            info["model_year"],
            info["runtime"],
            info["is_tv"],
            info["plat_cols"],
            info["genres"],
            info["age"],
            v1_cols,
        )
        v1_clf_for_drivers = v1_models[model_name]
        prob_7plus = float(v1_clf_for_drivers.predict_proba(row_v1)[0, 1])
        other_prob = float(v1_models[other_name].predict_proba(row_v1)[0, 1])
        mode_label = "Metadata-only (v1 classifier + v2 regressor)"

    # Model agreement check
    rating_gap = abs(rating_pt - other_rating)
    prob_gap = abs(prob_7plus - other_prob)
    if prob_gap >= 0.15 or rating_gap >= 0.6:
        agreement = "Low (mixed signal)"
        info["warnings"].append(
            f"{model_name} ({prob_7plus:.0%}, {rating_pt:.1f}) and {other_name} "
            f"({other_prob:.0%}, {other_rating:.1f}) disagree noticeably — treat as mixed signal."
        )
    elif prob_gap >= 0.10 or rating_gap >= 0.35:
        agreement = "Moderate"
    else:
        agreement = "High"

    verdict, verdict_tone = _verdict_from_prob(prob_7plus)
    matched_terms = get_matched_story_terms(info["story"], tfidf) if use_story else []

    drivers = compute_local_drivers(
        rating_pt,
        prob_7plus,
        reg_model,
        clf_model,
        cols,
        tfidf,
        info["model_year"],
        info["runtime"],
        info["is_tv"],
        info["plat_cols"],
        info["genres"],
        info["age"],
        info["story"],
        use_story,
        v1_cols=v1_cols,
        v1_clf=v1_clf_for_drivers,
    )

    what_if = compute_what_if(
        rating_pt,
        prob_7plus,
        reg_model,
        clf_model,
        cols,
        tfidf,
        info["model_year"],
        info["runtime"],
        info["is_tv"],
        info["plat_cols"],
        info["genres"],
        info["age"],
        info["story"],
        use_story,
        v1_cols=v1_cols,
        v1_clf=v1_clf_for_drivers,
    )

    story_angles = (
        suggest_story_angles(
            info["story"],
            rating_pt,
            prob_7plus,
            reg_model,
            clf_model,
            cols,
            tfidf,
            info["model_year"],
            info["runtime"],
            info["is_tv"],
            info["plat_cols"],
            info["genres"],
            info["age"],
        )
        if prob_7plus < VERDICT_HIGH
        else {"cliches": [], "ideas": []}
    )

    fmt_label = "TV Show" if info["is_tv"] else "Movie"
    return {
        "rating_point": round(rating_pt, 1),
        "rating_lo": round(rating_lo, 1),
        "rating_hi": round(rating_hi, 1),
        "raw_tree_lo": round(raw_lo, 1) if raw_lo is not None else None,
        "raw_tree_hi": round(raw_hi, 1) if raw_hi is not None else None,
        "interval_label": "80% calibrated interval",
        "prob_7plus": round(prob_7plus, 3),
        "base_rate_7plus": BASE_RATE_7PLUS[fmt_label],
        "verdict": verdict,
        "verdict_tone": verdict_tone,
        "model": model_name,
        "other_model": other_name,
        "other_model_rating": round(other_rating, 1),
        "other_model_prob": round(other_prob, 3),
        "agreement": agreement,
        "mode": mode_label,
        "warnings": info["warnings"],
        "matched_terms": matched_terms,
        "drivers": drivers,
        "what_if": what_if,
        "story_angles": story_angles,
        "input_summary": {
            "type": fmt_label,
            "year": info["raw_year"],
            "model_year": info["model_year"],
            "runtime": int(info["runtime"]),
            "platforms": info["plat_names"],
            "genres": info["genres"],
            "age": info["age"],
            "has_story": use_story,
            "story": info["story"],
        },
    }


def predict_pitch(year, runtime, is_tv, platforms, genres, age, model_name="Random Forest", story=""):
    """Backward-compatible wrapper returning core prediction keys."""
    return predict_pitch_full(
        year, runtime, is_tv, platforms, genres, age, model_name=model_name, story=story
    )
