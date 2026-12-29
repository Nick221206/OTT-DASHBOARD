import os
import sys
import re
import tomllib
import numpy as np
from sklearn.metrics.pairwise import linear_kernel
from pathlib import Path
import html
import plotly.io as pio
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from recommender import recommend, load_bundle  # noqa: E402
from mood import recommend_by_mood, MOODS  # noqa: E402
from pitch_infer import (  # noqa: E402
    load_pitch_models,
    load_v1_metadata_models,
    predict_pitch_full,
)

st.set_page_config(page_title="OTT Content Trends", page_icon="🎬", layout="wide")
pio.templates.default = "plotly_dark"
px.defaults.color_discrete_sequence = ["#D7263D", "#4C9AFF", "#F5C518", "#2ECC71", "#B388FF", "#FF8A65"]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@500;600;700;800&display=swap');

.block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1220px;}
h1, h2, h3, h4, .kpi, .card, .brand, .verdict-box {font-family: 'Manrope', sans-serif !important;}
h1, h2, h3 {letter-spacing: -0.02em;}
h4 {margin-top: 0.25rem; margin-bottom: 0.5rem; font-weight: 700;}

/* Cohesive hero banner */
.hero {
  background: linear-gradient(135deg, #1B1D28 0%, #2A1420 65%, #3B1221 100%);
  border: 1px solid rgba(215, 38, 61, 0.35);
  padding: 28px 32px;
  border-radius: 18px;
  margin-bottom: 20px;
  box-shadow: 0 8px 28px rgba(0, 0, 0, 0.32);
}
.hero h1 {margin: 0; font-size: 1.95rem; font-weight: 800; color: #FFFFFF; line-height: 1.2;}
.hero p {margin: 8px 0 0; color: #D4D7E0; font-size: 0.98rem; line-height: 1.45;}

/* Uniform bordered panel cards */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: #151821;
  border: 1px solid #262B38 !important;
  border-radius: 16px !important;
  padding: 18px 20px !important;
}

/* Styled metric tiles with zero truncation */
[data-testid="stMetric"] {
  background: #1A1E29;
  border: 1px solid #2A3040;
  border-radius: 12px;
  padding: 12px 14px;
}
[data-testid="stMetricLabel"] {
  font-size: 0.78rem !important;
  color: #9AA3B5 !important;
  white-space: normal !important;
  line-height: 1.25 !important;
}
[data-testid="stMetricValue"] {
  font-size: 1.45rem !important;
  font-weight: 800 !important;
  color: #FFFFFF !important;
}

/* Verdict banner */
.verdict-box {
  border-radius: 12px;
  padding: 14px 16px;
  margin: 10px 0 14px;
  border: 1px solid;
}
.verdict-good {background: rgba(46, 204, 113, 0.12); border-color: rgba(46, 204, 113, 0.45); color: #A6F4C5;}
.verdict-mid  {background: rgba(245, 197, 24, 0.12); border-color: rgba(245, 197, 24, 0.45); color: #FDE68A;}
.verdict-low  {background: rgba(215, 38, 61, 0.14); border-color: rgba(215, 38, 61, 0.50); color: #FECACA;}
.verdict-box strong {display: block; font-size: 1.02rem; margin-bottom: 2px; color: #FFFFFF;}
.verdict-box span {font-size: 0.88rem; opacity: 0.92;}

/* Factor chips */
.factor-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 8px 12px;
  border-radius: 10px;
  margin-bottom: 6px;
  font-size: 0.88rem;
  border: 1px solid #262B38;
  background: #1A1E29;
}
.factor-pos {color: #4ADE80; font-weight: 700;}
.factor-neg {color: #FB7185; font-weight: 700;}
.tweak-card {
  padding: 10px 13px;
  border-radius: 10px;
  margin-bottom: 7px;
  background: #192231;
  border: 1px solid #2A3B55;
  font-size: 0.88rem;
}
.tweak-card b {color: #FFFFFF;}

/* Buttons, KPIs, Cards */
.stButton button {border-radius: 10px; min-height: 44px; font-weight: 700; transition: transform .15s, border-color .15s;}
.stButton button:hover {transform: translateY(-1px);}
.kpi {background: #161922; border: 1px solid #262B38; border-radius: 14px; padding: 18px 20px; box-shadow: 0 4px 16px rgba(0,0,0,.28);}
.kpi .v {font-size: 1.9rem; font-weight: 800; color: #FAFAFA; margin-top: 2px;}
.kpi .l {font-size: .76rem; color: #9AA3B5; text-transform: uppercase; letter-spacing: .06em;}
.card {background: #161922; border: 1px solid #262B38; border-radius: 12px; overflow: hidden; margin-bottom: 18px; transition: transform .15s, border-color .15s; box-shadow: 0 4px 16px rgba(0,0,0,.28);}
.card:hover {transform: translateY(-4px); border-color: #D7263D;}
.card img {width: 100%; aspect-ratio: 2/3; object-fit: cover; display: block;}
.card .ph {width: 100%; aspect-ratio: 2/3; display: flex; align-items: center; justify-content: center; font-size: 3rem; background: #232736;}
.card .body {padding: 10px 12px 12px;}
.card .t {font-weight: 600; font-size: .92rem; line-height: 1.25; color: #FAFAFA; min-height: 2.4em;}
.card .m {font-size: .78rem; color: #9AA0AE; margin-top: 4px;}
.badge {display: inline-block; background: #F5C518; color: #111; font-weight: 700; font-size: .78rem; padding: 2px 8px; border-radius: 6px; margin-top: 6px;}
.pill {display: inline-block; background: #2A2E3A; color: #cfd3dc; font-size: .7rem; padding: 2px 8px; border-radius: 20px; margin: 5px 4px 0 0;}
.soon {text-align: center; padding: 60px 20px; border: 2px dashed #2A2E3A; border-radius: 16px; background: #1A1D26;}
.soon .big {font-size: 3.2rem;}
.soon h2 {margin: 10px 0 6px;}
.soon p {color: #9AA0AE; max-width: 560px; margin: 0 auto;}
.section-label {font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em; color: #9AA3B5; font-weight: 700; margin: 14px 0 8px;}
[data-testid="stSidebar"] {background: #1A1D26;}
footer {visibility: hidden;}
@media (prefers-reduced-motion: reduce) {.stButton button, .card {transition: none;}}
</style>
""", unsafe_allow_html=True)


def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def kpi(col, label, value):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div></div>',
                 unsafe_allow_html=True)


def style(fig):
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(t=50, l=10, r=10, b=10))
    return fig


def coming_soon(icon, title, text, items):
    st.markdown(f'<div class="soon"><div class="big">{icon}</div><h2>{title}</h2>'
                f'<p>{text}</p></div>', unsafe_allow_html=True)
    st.write("")
    st.subheader("Planned for the next phase")
    for i in items:
        st.markdown(f"- {i}")

PLAT = {"Netflix": "Netflix", "Hulu": "Hulu", "Prime_Video": "Prime Video", "Disney_Plus": "Disney+"}
PLAT_REV = {v: k for k, v in PLAT.items()}

# TMDB genre names -> IMDb-style names used by the model
GENRE_MAP = {
    "Science Fiction": ["Sci-Fi"], "Sci-Fi & Fantasy": ["Sci-Fi", "Fantasy"],
    "Action & Adventure": ["Action", "Adventure"], "War & Politics": ["War"],
    "Kids": ["Family"], "Soap": ["Drama"], "TV Movie": [], "Reality": ["Reality-TV"],
    "Talk": ["Talk-Show"], "News": ["News"],
}


# ---------------- data and models ----------------
@st.cache_data
def load_platforms():
    df = pd.read_csv(ROOT / "data" / "clean" / "platform_clean.csv")
    df["genre_list"] = df["genres"].fillna("").apply(
        lambda s: [g.strip() for g in s.split(",") if g.strip()])
    return df


@st.cache_data
def load_forecasts():
    fc = pd.read_csv(ROOT / "data" / "clean" / "forecasts.csv", parse_dates=["ds"])
    summ = pd.read_csv(ROOT / "data" / "clean" / "forecast_summary.csv")
    return fc, summ


@st.cache_resource
def load_models():
    m = ROOT / "models"
    models = {"Random Forest": joblib.load(m / "random_forest.joblib"),
              "XGBoost": joblib.load(m / "xgboost.joblib")}
    return models, joblib.load(m / "feature_columns.joblib")


def predict_probs(year, runtime, is_tv, plats, genres, age):
    models, cols = load_models()
    row = pd.DataFrame(0.0, index=[0], columns=cols)

    def put(c, v):
        if c in row.columns:
            row.loc[0, c] = v

    put("year", year)
    put("runtime", runtime)
    put("is_tv", int(is_tv))
    for p in plats:
        put(PLAT_REV[p], 1)
    for g in genres:
        put(f"genre_{g}", 1)
    put(f"age_{age}", 1)
    return {n: float(m.predict_proba(row)[0, 1]) for n, m in models.items()}


def show_prediction(probs):
    cols = st.columns(len(probs))
    for c, (name, p) in zip(cols, probs.items()):
        c.metric(f"{name}: chance of 7.0+", f"{p:.0%}")
    avg = sum(probs.values()) / len(probs)
    st.metric("Overall chance of 7.0+ (average of both)", f"{avg:.0%}",
              f"{(avg - 0.38) * 100:+.0f} pts vs the 38% average title")
    if avg >= 0.5:
        st.success("Likely to be rated 7.0 or higher.")
    elif avg >= 0.38:
        st.info("Better than the average title, but still more likely to be rated below 7.0.")
    else:
        st.warning("Weaker than the average title.")
    st.caption("Based on genre, runtime, age rating and platform, using titles up to 2021. "
               "It is an estimate, not a guarantee.")


# ---------------- TMDB ----------------
def tmdb_key():
    f = ROOT / ".streamlit" / "secrets.toml"
    if f.exists():
        try:
            with open(f, "rb") as fh:
                k = tomllib.load(fh).get("TMDB_API_KEY")
            if k:
                return str(k).strip()
        except Exception:
            pass
    try:
        return st.secrets["TMDB_API_KEY"]
    except Exception:
        return os.getenv("TMDB_API_KEY")

@st.cache_data(ttl=3600)
def tmdb_get(path, **params):
    key = tmdb_key()
    if not key:
        return None
    try:
        r = requests.get(f"https://api.themoviedb.org/3/{path}",
                         params={"api_key": key, **params}, timeout=10)
        return r.json() if r.status_code == 200 else None
    except requests.RequestException:
        return None


# ---------------- pages ----------------
def page_overview():
    def open_page(word):
        st.session_state["nav"] = next(name for name in PAGES if word in name)

    main, side = st.columns([2.2, 1], gap="medium")
    with main:
        hero("Find the next hit,<br>or your next watch.",
             "Trends, forecasts and honest rating benchmarks across Netflix, Prime Video, Hulu and Disney+")
        st.button("Open Pitch Predictor", type="primary", on_click=open_page, args=("Pitch",))
    with side:
        for title, note, word in (
            ("Pick by mood", "Five curated picks in one tap", "Mood"),
            ("Browse titles", "Posters, plots, ratings and cast", "Browse"),
            ("Explore trends", "Genre & platform forecasts", "Trends"),
        ):
            with st.container(border=True):
                st.button(title, width="stretch", on_click=open_page, args=(word,))
                st.caption(note)
    st.write("")
    df = load_platforms()
    c = st.columns(4, gap="medium")
    kpi(c[0], "Total titles", f"{len(df):,}")
    kpi(c[1], "Rated titles", f"{int(df['imdb_rating'].notna().sum()):,}")
    kpi(c[2], "Platforms", len(PLAT))
    kpi(c[3], "Model accuracy", "75.6%")
    st.write("")

    left, right = st.columns(2, gap="medium")
    g = df.explode("genre_list")["genre_list"].value_counts().head(12).reset_index()
    g.columns = ["Genre", "Titles"]
    with left.container(border=True):
        st.plotly_chart(style(px.bar(g.sort_values("Titles"), x="Titles", y="Genre",
                                     orientation="h", title="Top 12 genres")), width="stretch")
    split = df["type"].value_counts().reset_index()
    split.columns = ["Type", "Titles"]
    with right.container(border=True):
        st.plotly_chart(style(px.pie(split, names="Type", values="Titles",
                                     title="Movies vs TV shows", hole=0.52)), width="stretch")

    per = pd.DataFrame({"Platform": list(PLAT.values()),
                        "Titles": [int(df[c_].sum()) for c_ in PLAT]})
    with st.container(border=True):
        st.plotly_chart(style(px.bar(per, x="Platform", y="Titles", color="Platform",
                                     title="Titles per platform")), width="stretch")
    st.caption("Platform availability is a 2020–21 snapshot. A title available on multiple platforms counts once for each.")


def page_trends():
    hero("Trends & Platform Viewer", "Forecasts of Netflix title additions and cross-platform comparisons")
    tab1, tab2 = st.tabs(["Forecasts", "Platform comparison"])

    with tab1:
        fc, summ = load_forecasts()
        c1, c2 = st.columns([1.2, 2], gap="medium")
        series = c1.selectbox("Genre or series", sorted(fc["series"].unique()))
        d = fc[fc["series"] == series].sort_values("ds").reset_index(drop=True)
        n = 3 if series.startswith("Platform") else 36
        d["is_fc"] = False
        d.loc[d.index[-n:], "is_fc"] = True
        lo, hi = int(d["ds"].dt.year.min()), int(d["ds"].dt.year.max())
        yr = c2.slider("Year range", lo, hi, (lo, hi))
        m = d[(d["ds"].dt.year >= yr[0]) & (d["ds"].dt.year <= yr[1])]
        hist, fut = m[~m["is_fc"]], m[m["is_fc"]]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist["ds"], y=hist["yhat"], name="Model fit",
                                 line=dict(color="#4C9AFF", width=2.2)))
        if not fut.empty:
            fig.add_trace(go.Scatter(x=fut["ds"], y=fut["yhat_upper"], line=dict(width=0),
                                     showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=fut["ds"], y=fut["yhat_lower"], fill="tonexty",
                                     fillcolor="rgba(215,38,61,0.18)", line=dict(width=0),
                                     name="Uncertainty range"))
            fig.add_trace(go.Scatter(x=fut["ds"], y=fut["yhat"], name="Forecast",
                                     line=dict(color="#D7263D", dash="dash", width=2.2)))
        fig.update_layout(title=f"{series}: titles added per period", yaxis_title="Titles")
        with st.container(border=True):
            st.plotly_chart(style(fig), width="stretch")

        row = summ[summ["Series"].str.contains(series.replace("Platform: ", ""), regex=False)]
        if not row.empty:
            r = row.iloc[0]
            st.info(f"**Trend:** {r['Trend']} ({r['Change_%']:+.1f}% vs the trailing baseline)")
        with st.expander("Forecast summary for all series"):
            st.dataframe(summ, width="stretch", hide_index=True)
        st.caption("Netflix series are monthly counts of titles added. Platform series use yearly "
                   "release counts, so treat them as indicative only.")

    with tab2:
        df = load_platforms()
        rated = df.dropna(subset=["imdb_rating"])
        avg = pd.DataFrame({"Platform": list(PLAT.values()),
                            "Average IMDb rating": [rated.loc[rated[c] == 1, "imdb_rating"].mean()
                                                    for c in PLAT]})
        g = df.explode("genre_list")
        top8 = g["genre_list"].value_counts().head(8).index
        mix = pd.DataFrame({name: (g[g[c] == 1]["genre_list"].value_counts(normalize=True) * 100)
                            .reindex(top8).fillna(0) for c, name in PLAT.items()})
        p1, p2 = st.columns(2, gap="medium")
        with p1.container(border=True):
            st.plotly_chart(style(px.bar(avg, x="Platform", y="Average IMDb rating", color="Platform",
                                         title="Average IMDb rating by platform", range_y=[5, 7.5])), width="stretch")
        with p2.container(border=True):
            st.plotly_chart(style(px.imshow(mix.round(1), text_auto=True, aspect="auto",
                                            color_continuous_scale="YlGnBu",
                                            title="Genre mix by platform (% of genre tags)")), width="stretch")


def page_rating():
    st.title(" Title Rating Lookup and Prediction")
    models, cols = load_models()
    genre_opts = sorted(c[6:] for c in cols if c.startswith("genre_"))
    age_opts = sorted(c[4:] for c in cols if c.startswith("age_"))

    tab1, tab2 = st.tabs(["Search a real title (TMDB)", "Predict a new title"])

    with tab1:
        if not tmdb_key():
            st.warning("No TMDB API key found. Add it to .streamlit/secrets.toml to use live search.")
        q = st.text_input("Search any movie or TV show")
        if q and tmdb_key():
            data = tmdb_get("search/multi", query=q)
            results = [r for r in (data or {}).get("results", [])
                       if r.get("media_type") in ("movie", "tv")][:8]
            if not results:
                st.info("No results. Try another title.")
            else:
                def label(r):
                    t = r.get("title") or r.get("name")
                    y = (r.get("release_date") or r.get("first_air_date") or "")[:4]
                    return f"{t} ({y or '?'}), {r['media_type']}"
                pick = st.selectbox("Pick a result", results, format_func=label)
                det = tmdb_get(f"{pick['media_type']}/{pick['id']}") or pick
                is_tv = pick["media_type"] == "tv"
                title = det.get("title") or det.get("name")
                c1, c2 = st.columns([1, 3])
                if det.get("poster_path"):
                    c1.image("https://image.tmdb.org/t/p/w300" + det["poster_path"], width=220)
                c2.subheader(title)
                c2.write(det.get("overview", "No overview available."))
                a, b = c2.columns(2)
                a.metric("TMDB audience rating", f"{det.get('vote_average', 0):.1f} / 10")
                b.metric("Votes", f"{det.get('vote_count', 0):,}")
                c2.caption("TMDB ratings come from TMDB users and can differ from IMDb scores.")

                names = [g["name"] for g in det.get("genres", [])]
                mapped = []
                for nme in names:
                    mapped += GENRE_MAP.get(nme, [nme])
                mapped = [g for g in dict.fromkeys(mapped) if g in genre_opts]
                year = int((det.get("release_date") or det.get("first_air_date") or "2020")[:4])
                runtime = det.get("runtime") or ((det.get("episode_run_time") or [45])[0])

                st.markdown("### Model prediction")
                st.write(f"Using: {', '.join(mapped) or 'no matching genres'} | {year} | {runtime} min")
                show_prediction(predict_probs(year, runtime, is_tv, ["Netflix"], mapped, "Unknown"))

                matched, recs = recommend(title, n=5)
                if matched:
                    st.markdown(f"### Similar titles (closest catalogue match: {matched})")
                    st.dataframe(recs[["title", "type", "release_year", "listed_in", "similarity"]])
                else:
                    st.caption("This title isn't in the Netflix catalogue, so no similar titles are shown.")

    with tab2:
        st.write("Describe a title that doesn't exist yet and see what the models expect.")
        c1, c2 = st.columns(2)
        kind = c1.radio("Type", ["Movie", "TV Show"], horizontal=True)
        year = c1.slider("Release year", 1980, 2030, 2025)
        runtime = c1.slider("Runtime (minutes, per episode for TV)", 15, 240, 100 if kind == "Movie" else 45)
        genres = c2.multiselect("Genres", genre_opts, default=["Drama"] if "Drama" in genre_opts else [])
        age = c2.selectbox("Age rating", age_opts, index=age_opts.index("Unknown") if "Unknown" in age_opts else 0)
        plats = c2.multiselect("Platforms", list(PLAT.values()), default=["Netflix"])
        if st.button("Predict"):
            show_prediction(predict_probs(year, runtime, kind == "TV Show", plats, genres, age))

    with st.expander("Model comparison on the test set"):
        comp = pd.read_csv(ROOT / "models" / "model_comparison.csv")
        st.dataframe(comp)
        st.caption("Baseline accuracy (always guessing 'not high') is about 61.9%.")


MOOD_COLORS = ["#F59E0B", "#2563EB", "#D7263D", "#7C3AED", "#059669", "#DB2777", "#0891B2", "#EA580C"]


def page_mood():
    names = list(MOODS)
    colors = {m: MOOD_COLORS[i % len(MOOD_COLORS)] for i, m in enumerate(names)}
    query = st.session_state.get("mood_query")
    color = colors.get(query, "#D7263D")
    st.markdown(f'<div class="hero" style="background:linear-gradient(120deg,{color},#1B1430)">'
                '<h1>How are you feeling?</h1><p>Tap a mood to get five picks</p></div>',
                unsafe_allow_html=True)

    css = "".join(
        f".st-key-mood_{i} button {{height:80px; border:2px solid {colors[m]}; border-radius:16px; "
        f"background:{colors[m]}{'66' if m == query else '1F'};}} "
        f".st-key-mood_{i} button p {{font-size:1.15rem; font-weight:700;}}"
        for i, m in enumerate(names))
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

    def choose(value):
        st.session_state["mood_query"] = value

    with st.container(key="mood_tiles"):
        for start in range(0, len(names), 5):
            for i, col in enumerate(st.columns(5), start):
                if i < len(names):
                    m = names[i]
                    col.button(f"{MOODS[m]['emojis'][0]} {m.title()}", key=f"mood_{i}",
                               on_click=choose, args=(m,), width="stretch")

    st.text_input("...or type a few words and press Enter", key="mood_text",
                  on_change=lambda: choose(st.session_state["mood_text"].strip() or None))
    kind = st.selectbox("Show me", ["Anything", "Movie", "TV Show"])
    if not query:
        return

    # keep the same picks until the mood or type changes
    if st.session_state.get("mood_for") != (query, kind):
        st.session_state["mood_for"] = (query, kind)
        st.session_state["mood_result"] = recommend_by_mood(
            query, n=5, type_filter=None if kind == "Anything" else kind)
    mood, recs = st.session_state["mood_result"]
    if recs.empty:
        st.info("I couldn't find a match for that. Try another mood or different words.")
        return
    st.subheader(f"Picks for: {mood or query}")

    cat = load_platforms()
    cards = []
    for _, r in recs.iterrows():
        year = int(r["release_year"])
        hit = cat[(cat["title"].str.lower() == r["title"].lower()) & (cat["type"] == r["type"])]
        h = hit.iloc[0] if len(hit) else {}
        cards.append(SimpleNamespace(
            title=r["title"], type=r["type"], year=year, genres=r["listed_in"],
            imdb_id=str(h.get("imdb_id", "")), imdb_rating=h.get("imdb_rating"),
            platforms=h.get("platforms", "Netflix"), story=r["description"]))

    key = tmdb_key()
    urls = [None] * len(cards)
    if key:
        with st.spinner("Loading posters..."):
            urls = get_posters(tuple((c.imdb_id, c.title, c.year, c.type == "TV Show")
                                     for c in cards), key)
    top, rest = st.columns([2, 3])
    grid = rest.container(key="mood_grid")
    slots = [top, *grid.columns(2), *grid.columns(2)]
    for i, (col, c, url) in enumerate(zip(slots, cards, urls)):
        if i == 0:
            col.markdown("#### Top pick")
        col.markdown(card_html(c, url), unsafe_allow_html=True)
        if i == 0:
            col.write(c.story)
        if col.button(" Story", key=f"mood_story_{i}"):
            show_details({
                "title": c.title, "year": c.year, "is_tv": c.type == "TV Show", "type": c.type,
                "imdb_id": c.imdb_id if c.imdb_id != "nan" else "",
                "imdb_rating": float(c.imdb_rating) if pd.notna(c.imdb_rating) else None,
                "genres": c.genres,
                "platforms": c.platforms if isinstance(c.platforms, str) else "",
                "poster": url, "story": c.story,
            }, key)


IMG_BASE = "https://image.tmdb.org/t/p/w300"


def _fetch_poster(key, imdb_id, title, year, is_tv):
    """Plain function (no Streamlit calls) so it can run in threads."""
    try:
        if imdb_id.startswith("tt"):
            r = requests.get(f"https://api.themoviedb.org/3/find/{imdb_id}",
                             params={"api_key": key, "external_source": "imdb_id"},
                             timeout=8).json()
            for k in ("movie_results", "tv_results"):
                for item in r.get(k, []):
                    if item.get("poster_path"):
                        return IMG_BASE + item["poster_path"]
        # fallback: search by title (and year for movies)
        params = {"api_key": key, "query": title}
        if year and not is_tv:
            params["year"] = int(year)
        ep = "search/tv" if is_tv else "search/movie"
        r = requests.get(f"https://api.themoviedb.org/3/{ep}", params=params, timeout=8).json()
        for item in r.get("results", [])[:3]:
            if item.get("poster_path"):
                return IMG_BASE + item["poster_path"]
    except Exception:
        pass
    return None


@st.cache_data(ttl=86400, show_spinner=False)
def get_posters(items, key):
    """items: tuple of (imdb_id, title, year, is_tv). Returns a list of poster URLs or None."""
    with ThreadPoolExecutor(max_workers=8) as ex:
        return list(ex.map(lambda a: _fetch_poster(key, *a), items))


def card_html(r, url):
    t = html.escape(str(r.title))
    img = f'<img src="{url}" alt="{t}">' if url else '<div class="ph"></div>'
    year = int(r.year) if pd.notna(r.year) else "?"
    rating = f'<span class="badge"> {r.imdb_rating:.1f}</span>' if pd.notna(r.imdb_rating) else ""
    genres = r.genres if isinstance(r.genres, str) else ""
    plats = r.platforms if isinstance(r.platforms, str) else ""
    gp = "".join(f'<span class="pill">{html.escape(x.strip())}</span>'
                 for x in genres.split(",")[:2] if x.strip())
    pp = "".join(f'<span class="pill">{html.escape(x.strip())}</span>'
                 for x in plats.split(",") if x.strip())
    return (f'<div class="card">{img}<div class="body"><div class="t">{t}</div>'
            f'<div class="m">{year} · {r.type}</div>{rating}<div>{gp}</div><div>{pp}</div></div></div>')




WALL_CSS = """<style>
.wall{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:16px;margin-top:10px}
.wall .p{background:#1A1D26;border:1px solid #2A2E3A;border-radius:12px;overflow:hidden;transition:transform .15s,border-color .15s}
.wall .p:hover{transform:translateY(-4px);border-color:#D7263D}
.wall img{width:100%;aspect-ratio:2/3;object-fit:cover;display:block}
.wall .c{padding:8px 10px}
.wall .n{font-weight:600;font-size:.85rem;color:#FAFAFA;line-height:1.2}
.wall .y{font-size:.75rem;color:#9AA0AE;margin-top:2px}
</style>"""


@st.cache_data(ttl=86400, show_spinner=False)
def get_details(imdb_id, title, year, is_tv, key):
    base = "https://api.themoviedb.org/3"
    try:
        tmdb_id, media = None, None
        if imdb_id.startswith("tt"):
            r = requests.get(f"{base}/find/{imdb_id}",
                             params={"api_key": key, "external_source": "imdb_id"},
                             timeout=8).json()
            order = ((("tv_results", "tv"), ("movie_results", "movie")) if is_tv
                     else (("movie_results", "movie"), ("tv_results", "tv")))
            for k, m in order:
                if r.get(k):
                    tmdb_id, media = r[k][0]["id"], m
                    break
        if tmdb_id is None:
            media = "tv" if is_tv else "movie"
            params = {"api_key": key, "query": title}
            if year and not is_tv:
                params["year"] = int(year)
            r = requests.get(f"{base}/search/{media}", params=params, timeout=8).json()
            if r.get("results"):
                tmdb_id = r["results"][0]["id"]
        if tmdb_id is None:
            return None

        d = requests.get(f"{base}/{media}/{tmdb_id}",
                         params={"api_key": key, "append_to_response": "credits"},
                         timeout=8).json()
        credits = d.get("credits", {})
        cast = [c["name"] for c in credits.get("cast", [])[:6]]
        if media == "movie":
            makers = [c["name"] for c in credits.get("crew", []) if c.get("job") == "Director"][:2]
            runtime = d.get("runtime")
            maker_label = "Director"
        else:
            makers = [c["name"] for c in d.get("created_by", [])][:2]
            ert = d.get("episode_run_time") or []
            runtime = ert[0] if ert else None
            maker_label = "Created by"
        return {"overview": d.get("overview") or "", "tagline": d.get("tagline") or "",
                "tmdb_rating": d.get("vote_average"), "votes": d.get("vote_count"),
                "runtime": runtime, "genres": [g["name"] for g in d.get("genres", [])],
                "cast": cast, "makers": makers, "maker_label": maker_label}
    except Exception:
        return None


@st.dialog("Title details", width="large")
def show_details(info, key):
    d = get_details(info["imdb_id"], info["title"], info["year"], info["is_tv"], key)
    left, right = st.columns([1, 2])
    if info["poster"]:
        left.image(info["poster"])
    with right:
        st.subheader(f"{info['title']} ({info['year'] or '?'})")
        st.caption(f"{info['type']} · {info['platforms'] or 'Platform unknown'}")
        if d and d["tagline"]:
            st.markdown(f"*{d['tagline']}*")

        a, b, c = st.columns(3)
        a.metric("IMDb rating", f"{info['imdb_rating']:.1f}" if info["imdb_rating"] is not None else "n/a")
        if d and d["tmdb_rating"]:
            b.metric("TMDB rating", f"{d['tmdb_rating']:.1f}")
        if d and d["runtime"]:
            c.metric("Runtime", f"{d['runtime']} min")

        st.markdown("#### Story")
        if d and d["overview"]:
            st.write(d["overview"])
        else:
            st.write(info.get("story") or "No story is available for this title on TMDB.")

        genres = ", ".join(d["genres"]) if d and d["genres"] else (info["genres"] or "")
        if genres:
            st.write(f"**Genres:** {genres}")
        if d and d["makers"]:
            st.write(f"**{d['maker_label']}:** {', '.join(d['makers'])}")
        if d and d["cast"]:
            st.write(f"**Cast:** {', '.join(d['cast'])}")

    matched, recs = recommend(info["title"], n=5)
    if matched is not None and not recs.empty:
        st.markdown("#### You might also like")
        st.write(" · ".join(f"{t}" for t in recs["title"]))


def page_browse():
    hero(" Browse and Explore", "Filter the catalogue, then click Story under any poster")
    df = load_platforms()
    side, main = st.columns([1, 3])
    c1 = c2 = c3 = c4 = side.container(border=True)
    q = c1.text_input("Title contains")
    kind = c2.selectbox("Type", ["All", "Movie", "TV Show"])
    all_genres = sorted({g for gl in df["genre_list"] for g in gl})
    genre = c3.selectbox("Genre", ["All"] + all_genres)
    plat = c4.selectbox("Platform", ["All"] + list(PLAT.values()))
    lo, hi = c1.slider("IMDb rating", 0.0, 10.0, (0.0, 10.0), step=0.1)

    f = df.copy()
    if q:
        f = f[f["title"].str.contains(q, case=False, na=False)]
    if kind != "All":
        f = f[f["type"] == kind]
    if genre != "All":
        f = f[f["genre_list"].apply(lambda gl: genre in gl)]
    if plat != "All":
        f = f[f[PLAT_REV[plat]] == 1]
    if (lo, hi) != (0.0, 10.0):
        f = f[f["imdb_rating"].between(lo, hi)]
    f = f.sort_values("imdb_rating", ascending=False).reset_index(drop=True)

    with main.container(key="browse_grid"):
        st.write(f"**{len(f):,}** titles match")
        if f.empty:
            st.info("No titles match these filters.")
            return

        key = tmdb_key()
        if not key:
            secrets_file = ROOT / ".streamlit" / "secrets.toml"
            st.error("TMDB key not found. The app looked for it here:")
            st.code(str(secrets_file))
            return

        per_page = 40
        pages = max(1, -(-len(f) // per_page))
        page = st.number_input("Page", 1, pages, 1)
        chunk = f.iloc[(page - 1) * per_page: page * per_page]
        st.caption(f"Page {page} of {pages}")

        items = tuple((str(r.imdb_id) if pd.notna(r.imdb_id) else "",
                       str(r.title),
                       int(r.year) if pd.notna(r.year) else 0,
                       r.type == "TV Show") for r in chunk.itertuples())
        with st.spinner("Loading posters..."):
            urls = get_posters(items, key)

        shown = [(r, u) for r, u in zip(chunk.itertuples(), urls) if u]
        if not shown:
            st.info("No posters came back for this page. Try another page or filter.")
            return

        for start in range(0, len(shown), 4):
            cols = st.columns(4)
            for col, (r, u) in zip(cols, shown[start:start + 4]):
                with col:
                    year = int(r.year) if pd.notna(r.year) else "?"
                    rating = f" ·  {r.imdb_rating:.1f}" if pd.notna(r.imdb_rating) else ""
                    st.image(u)
                    st.markdown(f"**{r.title}**")
                    st.caption(f"{year}{rating}")
                    if st.button(" Story", key=f"story_{page}_{r.Index}"):
                        show_details({
                            "title": str(r.title),
                            "year": int(r.year) if pd.notna(r.year) else 0,
                            "is_tv": r.type == "TV Show",
                            "type": r.type,
                            "imdb_id": str(r.imdb_id) if pd.notna(r.imdb_id) else "",
                            "imdb_rating": float(r.imdb_rating) if pd.notna(r.imdb_rating) else None,
                            "genres": r.genres if isinstance(r.genres, str) else "",
                            "platforms": r.platforms if isinstance(r.platforms, str) else "",
                            "poster": u,
                        }, key)


# ---------------- navigation ----------------
def page_rating_soon():
    hero(" Title Rating Lookup", "Search any real title and compare it with the model's prediction")
    coming_soon("🚧", "Coming in the next phase",
                "Live TMDB search and the interactive rating predictor will be added once "
                "the core analysis is complete.",
                ["Live TMDB search with poster, overview and audience rating",
                 "Random Forest and XGBoost prediction shown beside the real rating",
                 "Similar-title recommendations for any searched title",
                 "A form to describe a brand-new title and predict its rating"])


def page_mood_soon():
    hero(" Mood-Based Discovery", "Tell us how you feel and get a suggestion")
    coming_soon("🚧", "Coming in the next phase",
                "The recommendation engine is built and tested. Its dashboard page is being "
                "polished for the next release.",
                ["Pick an emoji or type a mood to get a matching title",
                 "Poster cards for every suggestion",
                 "Movie or TV filter and variety on every click"])

NETFLIX_TO_MODEL = [
    ("drama", ["Drama"]), ("comed", ["Comedy"]), ("stand-up", ["Comedy"]),
    ("thriller", ["Thriller"]), ("horror", ["Horror"]),
    ("action", ["Action", "Adventure"]), ("adventure", ["Adventure"]),
    ("sci-fi", ["Sci-Fi", "Fantasy"]), ("fantasy", ["Fantasy"]),
    ("romantic", ["Romance"]), ("documentar", ["Documentary"]),
    ("docuseries", ["Documentary"]), ("crime", ["Crime"]),
    ("mystery", ["Mystery"]), ("mysteries", ["Mystery"]),
    ("family", ["Family"]), ("children", ["Family"]), ("kids", ["Family"]),
    ("anime", ["Animation"]), ("music", ["Music"]), ("reality", ["Reality-TV"]),
    ("sport", ["Sport"]),
]


def infer_genres(story, bundle, top_k=15):
    """Find the catalogue titles closest to the story and vote on their genres."""
    vec, X, meta = bundle["vectorizer"], bundle["matrix"], bundle["meta"]
    sims = linear_kernel(vec.transform([story]), X).ravel()
    idx = np.argsort(sims)[::-1][:top_k]
    weights = {}
    for i in idx:
        if sims[i] <= 0:
            continue
        found = set()
        for g in str(meta.iloc[i]["listed_in"]).lower().split(","):
            for key, mapped in NETFLIX_TO_MODEL:
                if key in g:
                    found.update(mapped)
        for m in found:
            weights[m] = weights.get(m, 0) + float(sims[i])
    return weights, idx, sims


# only genre changes that keep the story recognisably the same
NEAR_GENRES = {
    "Drama": ["Romance", "Crime", "Mystery"],
    "Comedy": ["Drama", "Romance", "Family"],
    "Crime": ["Drama", "Mystery", "Thriller"],
    "Mystery": ["Crime", "Thriller", "Drama"],
    "Thriller": ["Crime", "Mystery", "Drama"],
    "Romance": ["Drama", "Comedy"],
    "Action": ["Adventure", "Thriller", "Crime"],
    "Adventure": ["Action", "Family", "Fantasy"],
    "Horror": ["Thriller", "Mystery"],
    "Fantasy": ["Adventure", "Drama"],
    "Sci-Fi": ["Adventure", "Thriller", "Drama"],
    "Family": ["Comedy", "Adventure"],
}
AGE_ORDER = ["all", "7+", "13+", "16+", "18+"]


def score_setups(setups):
    """Average chance of 7.0+ for many setups at once (one model call per model)."""
    models, cols = load_models()
    rows = []
    for s in setups:
        on = {"year": s["year"], "runtime": s["runtime"], "is_tv": int(s["is_tv"]),
              f"age_{s['age']}": 1}
        on.update({PLAT_REV[p]: 1 for p in s["plats"]})
        on.update({f"genre_{g}": 1 for g in s["genres"]})
        rows.append([on.get(c, 0) for c in cols])
    X = pd.DataFrame(rows, columns=cols, dtype=float)
    return sum(m.predict_proba(X)[:, 1] for m in models.values()) / len(models)


def pitch_fixes(base, genre_opts, age_opts):
    """Try one change at a time and keep the best change of each kind."""
    tries = []  # (kind, advice, changed values)
    have = base["genres"]
    for old in have:
        for g in NEAR_GENRES.get(old, []):
            if g not in genre_opts or g in have:
                continue
            if len(have) < 3:
                tries.append(("genre", f"Add a **{g}** angle to the story", {"genres": have + [g]}))
            tries.append(("genre", f"Lean less on **{old}** and more on **{g}**",
                          {"genres": [g if x == old else x for x in have]}))
    # runtime moves by 20 minutes at most (10 for TV episodes)
    step = 10 if base["is_tv"] else 20
    low, high = (20, 65) if base["is_tv"] else (80, 140)
    for r in (base["runtime"] - step, base["runtime"] + step):
        if low <= r <= high:
            tries.append(("runtime", f"Make the runtime **{r} minutes**", {"runtime": r}))
    # age rating moves one level at most
    if base["age"] in AGE_ORDER:
        i = AGE_ORDER.index(base["age"])
        for a in AGE_ORDER[max(i - 1, 0):i + 2]:
            if a != base["age"] and a in age_opts:
                tries.append(("age", f"Target the **{a}** age rating", {"age": a}))

    scores = score_setups([base] + [{**base, **t[2]} for t in tries])
    now, best = float(scores[0]), {}
    for (kind, advice, change), sc in zip(tries, scores[1:]):
        if sc - now >= 0.01 and (kind not in best or sc > best[kind][0]):
            best[kind] = (float(sc), advice, change)
    return now, sorted(best.values(), key=lambda t: -t[0])


def show_pitch_fixes(base, genre_opts, age_opts):
    st.subheader("🛠️ Fix my pitch")
    with st.spinner("Testing changes to your pitch..."):
        now, fixes = pitch_fixes(base, genre_opts, age_opts)
    if not fixes:
        st.info("No single change raised the score noticeably. Try a different genre or format.")
        return
    st.write("Changes the models score higher, each tested on its own:")
    for sc, advice, _ in fixes[:4]:
        a, b = st.columns([4, 1])
        a.markdown(advice)
        b.metric("New chance", f"{sc:.0%}", f"+{(sc - now) * 100:.0f} pts",
                 label_visibility="collapsed")

    combo = dict(base)
    for _, _, change in fixes[:3]:
        combo.update(change)
    total = float(score_setups([combo])[0])
    if len(fixes) > 1 and total > fixes[0][0]:
        st.success(f"**Improved pitch:** {', '.join(combo['genres'])} | {combo['runtime']} min | "
                   f"{combo['age']} | {', '.join(combo['plats'])}. "
                   f"Chance of 7.0+ goes from {now:.0%} to {total:.0%}.")
    st.caption("These are patterns in past titles, not proof that a change will improve your story.")


# clear story words decide the genre first; similar titles fill the gaps
STORY_WORDS = {
    "Biography": r"biograph\w*|biopic|true story|real[- ]life|legend\w*|great\s+warrior|hero\w*|martyr|leader|founder|freedom fighter|life of|memoir",
    "War": r"war|warrior\w*|soldier\w*|army|battle\w*|nation|border|military|combat|troop\w*|fights?\s+for|died\s+for|sacrifice",
    "History": r"history|historical|empire|kingdom|dynasty|king|queen|ancient|century|revolution|colonial|independence",
    "Action": r"fight\w*|battle\w*|explosion|chase|mission|martial|spy|assassin|agent|combat|rescue",
    "Adventure": r"journey|quest|expedition|island|treasure|explore|survival|wild",
    "Crime": r"kill\w*|murder\w*|gun\w*|shot|police|detective|gangster\w*|robbery|heist|mafia|cartel|criminal",
    "Thriller": r"kidnap\w*|conspiracy|revenge|hostage|suspect|chase|blackmail|thriller",
    "Mystery": r"mystery|disappear\w*|clue|secret|missing|investigat\w*|puzzle|unsolved",
    "Romance": r"love|romance|romantic|wedding|marry|marriage|dating|couple|heartbreak",
    "Horror": r"ghost\w*|haunt\w*|demon\w*|zombie\w*|curse\w*|vampire|possess\w*|monster|nightmare",
    "Sci-Fi": r"alien\w*|robot\w*|spaceship\w*|time travel|planet|galaxy|future|dystopi\w*|ai\b|cyber",
    "Fantasy": r"magic\w*|wizard|witch|dragon|realm|supernatural|myth|curse\w*",
    "Comedy": r"funny|comedy|hilarious|prank\w*|laugh|parody|satire|comedian",
    "Sport": r"football|cricket|soccer|basketball|boxing|boxer|athlete|coach|olympic|champion|match|race|racing",
    "Music": r"music\w*|singer|band|concert|rockstar|hip[- ]hop|rapper|song\w*|musician",
    "Family": r"kids|child\w*|school|parent\w*|grandparent\w*|puppy|dog|friendship|teen\w*",
    "Drama": r"family|struggle|grief|emotion\w*|sacrifice|loss|betrayal|courtroom|tragedy|died",
}
NON_FICTION = {"Documentary", "Reality-TV", "News", "Talk-Show", "Game-Show"}


def story_genres(story, weights, options, max_sim=0.0):
    """Return up to 3 (genre, reason) pairs read from the story (with keyword priority)."""
    found = []
    for g, pattern in STORY_WORDS.items():
        words = re.findall(rf"\b(?:{pattern})\b", story.lower())
        if words and g in options:
            found.append((len(words), g, "words: " + ", ".join(sorted(set(words))[:4])))
    picks = [(g, why) for _, g, why in sorted(found, key=lambda t: -t[0])][:3]
    # Only fall back to similar-title votes when similarity is reasonably strong
    if len(picks) < 2 and max_sim >= 0.22:
        for g, _ in sorted(weights.items(), key=lambda kv: -kv[1]):
            if len(picks) >= (2 if picks else 3):
                break
            if g in options and g not in NON_FICTION and g not in dict(picks):
                picks.append((g, "from similar titles"))
    return picks


@st.cache_resource
def get_pitch_bundle():
    return load_pitch_models()


@st.cache_resource
def get_v1_bundle():
    return load_v1_metadata_models()


@st.cache_resource
def get_recommender_bundle():
    return load_bundle()


def _genres_from_listed_in(listed_in):
    found = set()
    for g in str(listed_in or "").lower().split(","):
        for key, mapped in NETFLIX_TO_MODEL:
            if key in g:
                found.update(mapped)
    return found


def find_comparable_titles(story, genres, is_tv, top_n=5):
    """Return same-format comparable Netflix titles with hybrid text+genre similarity."""
    bundle = get_recommender_bundle()
    meta, X_mat, vec = bundle["meta"], bundle["matrix"], bundle["vectorizer"]
    target_type = "TV Show" if is_tv else "Movie"
    type_mask = (meta["type"] == target_type).to_numpy(copy=True)

    has_story = bool(story and len(story.split()) >= 5)
    query_text = (
        story.strip()
        if has_story
        else " ".join(g.replace("-", " ") for g in genres) + " " + " ".join(genres)
    )
    sims = linear_kernel(vec.transform([query_text]), X_mat).ravel()

    target_genres = set(genres or [])
    scores = np.full(len(meta), -1.0, dtype=float)
    for i in np.where(type_mask)[0]:
        if has_story:
            item_genres = _genres_from_listed_in(meta.iloc[i]["listed_in"])
            jacc = (
                len(target_genres & item_genres) / len(target_genres | item_genres)
                if (target_genres and item_genres)
                else 0.0
            )
            scores[i] = 0.65 * float(sims[i]) + 0.35 * jacc
        else:
            scores[i] = float(sims[i])

    if not np.any(scores > 0):
        scores = np.where(type_mask, sims, -1.0)

    top_idx = [i for i in np.argsort(scores)[::-1][:top_n] if scores[i] > 0]
    if not top_idx:
        return pd.DataFrame(), {"weak_match": True, "max_sim": 0.0, "format": target_type}

    near = meta.iloc[top_idx][["title", "type", "release_year", "listed_in"]].copy()
    near["similarity"] = np.round(scores[top_idx], 3)
    max_sim = float(near["similarity"].max())

    rated = load_platforms().dropna(subset=["imdb_rating"]).copy()
    rated["k"] = rated["title"].str.lower().str.strip()
    rated_same = rated[rated["type"] == target_type]
    lookup = rated_same.drop_duplicates("k").set_index("k")[["imdb_rating", "imdb_votes"]]
    keys = near["title"].str.lower().str.strip()
    near["imdb_rating"] = keys.map(lookup["imdb_rating"])
    near["imdb_votes"] = keys.map(lookup["imdb_votes"])

    got = near["imdb_rating"].dropna()
    stats = {
        "format": target_type,
        "max_sim": round(max_sim, 3),
        "weak_match": max_sim < 0.12,
        "count_rated": int(len(got)),
        "mean": round(float(got.mean()), 1) if len(got) else None,
        "median": round(float(got.median()), 1) if len(got) else None,
        "min": round(float(got.min()), 1) if len(got) else None,
        "max": round(float(got.max()), 1) if len(got) else None,
        "share_7plus": float((got >= 7.0).mean()) if len(got) else None,
    }
    return near.reset_index(drop=True), stats


def run_pitch_prediction(
    year, runtime, is_tv, platforms, genres, age, model_name, story="", label="Pitch"
):
    """Unified prediction entry point used by Story, Manual, TMDB, and Comparison flows."""
    res = predict_pitch_full(
        year=year,
        runtime=runtime,
        is_tv=is_tv,
        platforms=platforms,
        genres=genres,
        age=age,
        model_name=model_name,
        story=story,
        bundle=get_pitch_bundle(),
        v1_bundle=get_v1_bundle(),
    )
    try:
        comp_df, comp_stats = find_comparable_titles(story, res["input_summary"]["genres"], is_tv)
    except Exception:
        comp_df, comp_stats = pd.DataFrame(), {"weak_match": True, "max_sim": 0.0}
    res["comparables"] = comp_df
    res["comp_stats"] = comp_stats
    res["label"] = label

    history = st.session_state.setdefault("pitch_history", [])
    history.insert(
        0,
        {
            "Label": label,
            "Type": res["input_summary"]["type"],
            "Genres": ", ".join(res["input_summary"]["genres"]),
            "Year": res["input_summary"]["year"],
            "Runtime": f"{res['input_summary']['runtime']} min",
            "Platforms": ", ".join(res["input_summary"]["platforms"]) or "None",
            "Model": res["model"],
            "Mode": "Story + Meta" if res["input_summary"]["has_story"] else "Metadata-only",
            "Rating": res["rating_point"],
            "80% Range": f"{res['rating_lo']}–{res['rating_hi']}",
            "P(7.0+)": f"{res['prob_7plus']:.0%}",
            "Verdict": res["verdict"],
        },
    )
    st.session_state["pitch_history"] = history[:8]
    return res


def count_matching_titles(is_tv, genres):
    """Count real rated titles in the dataset that share the format and all selected genres."""
    df = load_platforms().dropna(subset=["imdb_rating"])
    target_type = "TV Show" if is_tv else "Movie"
    sub = df[df["type"] == target_type]
    if not genres:
        return int(len(sub))
    gset = set(genres)
    return int(sub["genre_list"].apply(lambda gl: gset.issubset(set(gl))).sum())


def render_pitch_result(res):
    """Clean, honest, well-aligned result card for the metadata-based Pitch Predictor."""
    inp = res["input_summary"]
    p = res["prob_7plus"]

    st.markdown("#### Prediction Result")

    # Non-truncated 3-column metrics
    m1, m2, m3 = st.columns(3, gap="small")
    m1.metric("Predicted IMDb", f"{res['rating_point']:.1f} / 10")
    m2.metric("7.0+ chance", f"{p:.0%}")
    m3.metric(f"{inp['type']} avg", f"{res['base_rate_7plus']:.0%}")

    # Crisp verdict banner
    if p >= 0.60:
        st.markdown(
            '<div class="verdict-box verdict-good">'
            '<strong>Good rating likely (7.0+)</strong>'
            '<span>Titles with this format, genre, and runtime usually score well on IMDb.</span>'
            '</div>',
            unsafe_allow_html=True,
        )
    elif p >= 0.40:
        st.markdown(
            '<div class="verdict-box verdict-mid">'
            '<strong>Borderline rating (could go either way)</strong>'
            '<span>A few format or genre tweaks below can lift the odds closer to 7.0+.</span>'
            '</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="verdict-box verdict-low">'
            '<strong>Below 7.0 more likely</strong>'
            '<span>Based on past titles with similar setup — see why and real ways to improve the odds.</span>'
            '</div>',
            unsafe_allow_html=True,
        )

    # Compact summary chips
    plats_txt = ", ".join(inp["platforms"]) or "Any platform"
    pills = "".join(f'<span class="pill">{html.escape(g)}</span>' for g in inp["genres"])
    pills += f'<span class="pill">{inp["type"]}</span>'
    pills += f'<span class="pill">{inp["year"]}</span>'
    pills += f'<span class="pill">{inp["runtime"]} min</span>'
    pills += f'<span class="pill">{html.escape(inp["age"])}</span>'
    pills += f'<span class="pill">{html.escape(plats_txt)}</span>'
    st.markdown(pills, unsafe_allow_html=True)

    if inp["year"] > 2021:
        st.caption(
            f"Note: **{inp['year']}** is beyond the 2021 training catalogue — scored using the latest **2021** release-era baseline."
        )

    # Honest rare-combo / sample-support check
    match_cnt = res.get("dataset_match_count")
    if match_cnt is not None and match_cnt < 25:
        st.info(
            f"**Small sample note:** Only **{match_cnt} rated {inp['type']} title"
            f"{'' if match_cnt == 1 else 's'}** in the dataset share "
            f"**{', '.join(inp['genres'])}**. Treat this estimate as directional."
        )

    if res.get("genre_reasons"):
        st.caption(
            "Detected from story: "
            + " · ".join(f"**{g}** ({why})" for g, why in res["genre_reasons"])
        )

    # Only show mismatch warning when keyword detector genuinely disagreed
    if res.get("genre_mismatch_note"):
        st.warning(res["genre_mismatch_note"])

    # ---------- 1. Why it got this rating (genuine metadata factors) ----------
    pos = res["drivers"]["positive"]
    neg = res["drivers"]["negative"]
    if pos or neg:
        st.markdown('<div class="section-label">Why it got this rating</div>', unsafe_allow_html=True)
        for d in pos[:3]:
            st.markdown(
                f'<div class="factor-row"><span>{html.escape(d["factor"])} '
                f'<small style="color:#8B93A7;">({html.escape(d["detail"])})</small></span>'
                f'<span class="factor-pos">{d["delta_rating"]:+.2f} IMDb</span></div>',
                unsafe_allow_html=True,
            )
        for d in neg[:3]:
            st.markdown(
                f'<div class="factor-row"><span>{html.escape(d["factor"])} '
                f'<small style="color:#8B93A7;">({html.escape(d["detail"])})</small></span>'
                f'<span class="factor-neg">{d["delta_rating"]:+.2f} IMDb</span></div>',
                unsafe_allow_html=True,
            )

    # ---------- 2. Real ways to improve the odds (shown when low / borderline) ----------
    if p < 0.60 and res.get("what_if"):
        st.markdown('<div class="section-label">How to improve the odds (tested on the model)</div>', unsafe_allow_html=True)
        for s in res["what_if"]:
            st.markdown(
                f'<div class="tweak-card"><b>{html.escape(s["change"])}</b><br>'
                f'<span style="color:#B8C2D4;">New estimate: <b>{s["new_rating"]:.1f} / 10</b> '
                f'({s["delta_rating"]:+.2f}) · <b>{s["new_prob"]:.0%}</b> chance of 7.0+ '
                f'({s["delta_prob"]:+.0%})</span></div>',
                unsafe_allow_html=True,
            )

    # ---------- 3. Similar real titles (same format) ----------
    near = res.get("comparables", pd.DataFrame())
    cs = res.get("comp_stats", {})
    if not near.empty:
        st.markdown(f'<div class="section-label">Similar real {cs.get("format", "title")}s</div>', unsafe_allow_html=True)
        if cs.get("count_rated"):
            st.caption(
                f"Benchmark average: **{cs['mean']:.1f} / 10**  ·  "
                f"Rated 7.0+: **{cs['share_7plus']:.0%}**  ·  "
                f"Range: **{cs['min']:.1f}–{cs['max']:.1f}**"
            )
        disp = near[["title", "release_year", "listed_in", "imdb_rating"]].copy()
        disp.columns = ["Title", "Year", "Genres", "IMDb"]
        disp["IMDb"] = disp["IMDb"].round(1)
        st.dataframe(disp, width="stretch", hide_index=True)

    # ---------- 4. Honest explainer ----------
    with st.expander("How this score works (and its limits)"):
        st.markdown(
            """
            - **Metadata-only scoring (more accurate):** On our held-out test set of titles with real Netflix descriptions, **metadata alone beat adding 24-word TF-IDF blurbs** (`MAE 0.706 vs 0.734`, `ROC-AUC 0.814 vs 0.790`), so ratings use **Format, Runtime, Genres, Platform, Age rating, and Year** only.
            - **What your story is used for:** Automatically detecting genres (when left blank) and finding similar real Netflix titles to benchmark against.
            - **Good vs. Low rule:** **7.0+ on IMDb** counts as a good rating. Across **12,569 real titles**, **62% of TV shows** score 7.0+ vs **24% of movies** (38% overall).
            - **What the model cannot judge:** Writing quality, acting, directing, cinematography, budget, or marketing.
            """
        )


def page_predictor():
    hero(
        "Pitch Predictor",
        "Genuine metadata-based IMDb prediction, honest benchmarks, and real format/genre tweaks.",
    )
    cols, _, _ = get_pitch_bundle()
    genre_opts = sorted(c[6:] for c in cols if c.startswith("genre_"))
    age_opts = sorted(c[4:] for c in cols if c.startswith("age_"))
    ages_ordered = [a for a in AGE_ORDER if a in age_opts] + [a for a in age_opts if a not in AGE_ORDER]

    left, right = st.columns([1.0, 1.2], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("#### 1. Pitch & Story *(optional)*")
            story = st.text_area(
                "Story summary",
                height=105,
                label_visibility="collapsed",
                placeholder="Example: A real-life story of a great warrior who fights to defend his nation and sacrifices everything for freedom.",
                key="pitch_story",
            )
            st.caption("Used to auto-detect genres (if left empty) and find similar real titles — not to judge writing quality.")

            st.markdown("#### 2. Format & Release")
            c1, c2 = st.columns(2, gap="small")
            kind = c1.radio("Format", ["Movie", "TV Show"], horizontal=True, key="pitch_kind")
            age = c2.selectbox(
                "Age rating",
                ages_ordered,
                index=ages_ordered.index("13+") if "13+" in ages_ordered else 0,
                key="pitch_age",
            )
            runtime = st.slider(
                "Runtime (minutes, per episode for TV)",
                15,
                240,
                120 if kind == "Movie" else 45,
                key="pitch_runtime",
            )
            year = st.slider(
                "Release year",
                1950,
                2030,
                2026,
                key="pitch_year",
                help="Training data covers up to 2021; future years (2022–2030) use the 2021 release-era baseline.",
            )
            plats = st.multiselect("Platform", list(PLAT.values()), default=["Netflix"], key="pitch_plats")

            st.markdown("#### 3. Genres")
            manual = st.multiselect(
                "Choose genres (leave empty to auto-detect from your story)",
                genre_opts,
                key="pitch_manual_genres",
            )
            clicked = st.button("Predict Rating", type="primary", width="stretch", key="pitch_predict_btn")

    with right:
        with st.container(border=True):
            if clicked:
                if not manual and len(story.split()) < 4:
                    st.warning("Please pick at least one genre or write a short story description.")
                    return

                bundle = get_recommender_bundle()
                weights, _, sims = infer_genres(story, bundle) if story.strip() else ({}, [], np.array([0.0]))
                max_sim = float(np.max(sims)) if len(sims) else 0.0
                read = story_genres(story, weights, genre_opts, max_sim=max_sim) if story.strip() else []
                genres = manual or [g for g, _ in read]

                if not genres:
                    st.warning("Couldn't detect a clear genre from your text. Please pick genres in Step 3.")
                    return

                # Option 1: ALWAYS run genuine metadata-only prediction (zero text passed to ML models)
                res = run_pitch_prediction(
                    year=year,
                    runtime=runtime,
                    is_tv=(kind == "TV Show"),
                    platforms=plats,
                    genres=genres,
                    age=age,
                    model_name="Random Forest",
                    story="",
                    label="Your Pitch",
                )
                # Still use the story to find similar real titles for benchmarking
                if story.strip():
                    try:
                        comp_df, comp_stats = find_comparable_titles(story, genres, kind == "TV Show")
                        res["comparables"] = comp_df
                        res["comp_stats"] = comp_stats
                    except Exception:
                        pass

                res["dataset_match_count"] = count_matching_titles(kind == "TV Show", genres)
                res["genre_reasons"] = [] if manual else read

                # Only show mismatch warning when real keyword matches disagreed with manual selection
                keyword_reads = [g for g, why in read if why.startswith("words:")]
                if manual and keyword_reads and not (set(manual) & set(keyword_reads)):
                    res["genre_mismatch_note"] = (
                        f"Your story keywords suggest {', '.join(keyword_reads)}, "
                        f"but you selected {', '.join(manual)} — scoring your selected genres."
                    )
                st.session_state["simple_pitch_res"] = res

            if "simple_pitch_res" not in st.session_state:
                st.markdown("#### Ready to evaluate")
                st.caption(
                    "Pick your format, runtime, platform, and genres (or describe your story) "
                    "and click **Predict Rating** to see:"
                )
                st.markdown(
                    """
                    - **Predicted IMDb rating** and **7.0+ chance** (compared to average movies/TV)
                    - **Exact factors** that helped or lowered the score
                    - **Real tweaks** tested on the model to lift the odds
                    - **Similar real titles** with actual IMDb ratings
                    """
                )
                return

            render_pitch_result(st.session_state["simple_pitch_res"])


# ---------------- navigation ----------------
PAGES = {":material/dashboard: Overview": page_overview,
         ":material/trending_up: Trends": page_trends,
         ":material/movie: Browse": page_browse,
         ":material/auto_awesome: Pitch Predictor": page_predictor,
         ":material/mood: Mood": page_mood}

st.markdown("""
<style>
[data-testid="stSidebar"], [data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"] {display: none;}
header[data-testid="stHeader"] {background: transparent;}

.st-key-topbar {position: sticky; top: 0; z-index: 999; padding: 10px 4px;
    margin-bottom: 18px; background: rgba(14,17,23,.92); backdrop-filter: blur(10px);
    border-bottom: 1px solid #2A2E3A;}
.brand {font-size: 1.3rem; font-weight: 800; color: #FAFAFA; letter-spacing: -.5px; padding-top: 4px;}
.brand span {color: #D7263D;}

.st-key-nav div[role="radiogroup"] {gap: 6px; flex-wrap: wrap; justify-content: flex-end;}
.st-key-nav label[data-baseweb="radio"] {background: transparent; border: 1px solid transparent;
    padding: 7px 16px; border-radius: 999px; margin: 0; cursor: pointer;}
.st-key-nav label[data-baseweb="radio"] > div:first-child {display: none;}
.st-key-nav label[data-baseweb="radio"]:hover {background: #1A1D26;}
.st-key-nav label[data-baseweb="radio"]:has(input:checked) {background: #D7263D;}
.st-key-nav label[data-baseweb="radio"]:has(input:checked) p {color: #fff; font-weight: 600;}

@media (max-width: 640px) {
  .st-key-nav div[role="radiogroup"] {justify-content: flex-start;}
  .st-key-nav label[data-baseweb="radio"] {padding: 6px 12px;}
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>
@media (max-width: 640px) {
  .block-container {padding: 1rem .8rem 3rem;}
  .st-key-topbar {position: static;}
  .st-key-nav div[role="radiogroup"] {flex-wrap: nowrap; overflow-x: auto; padding-bottom: 6px;}
  .st-key-nav label[data-baseweb="radio"] {white-space: nowrap; flex-shrink: 0;}
  .hero {padding: 24px 18px;}
  .hero h1 {font-size: 1.6rem;}
  .stButton button {width: 100%; min-height: 48px;}
  /* two posters or mood tiles per row instead of one */
  .st-key-browse_grid [data-testid="stColumn"], .st-key-mood_grid [data-testid="stColumn"],
  .st-key-mood_tiles [data-testid="stColumn"] {min-width: calc(50% - .5rem) !important; flex: 1 1 calc(50% - .5rem) !important;}
}
</style>
""", unsafe_allow_html=True)

with st.container(key="topbar"):
    left, right = st.columns([1, 3])
    left.markdown('<div class="brand"><svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#D7263D" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:-6px;margin-right:6px"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M10 9l5 3-5 3z" fill="#D7263D"/></svg><span>OTT</span> Insights</div>', unsafe_allow_html=True)
    with right:
        choice = st.radio("Navigate", list(PAGES), horizontal=True,
                          label_visibility="collapsed", key="nav")

PAGES[choice]()
