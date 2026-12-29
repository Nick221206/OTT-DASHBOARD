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
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@500;700;800&display=swap');
h1, h2, h3, .kpi, .card, .brand {font-family: 'Manrope', sans-serif !important;}
.stButton button {border-radius: 999px; min-height: 44px; font-weight: 700; transition: transform .15s;}
.stButton button:hover {transform: translateY(-2px);}
.kpi, .card {box-shadow: 0 4px 16px rgba(0,0,0,.35);}
@media (prefers-reduced-motion: reduce) {.stButton button, .card {transition: none;}}
.block-container {padding-top: 2rem; max-width: 1250px;}
h1, h2, h3 {letter-spacing: -0.5px;}
.hero {background: radial-gradient(circle at 85% 10%, #6B2150, #1B1430 65%); padding: 44px 36px; border-radius: 26px; margin-bottom: 22px;}
.hero h1 {margin: 0; font-size: 2.1rem; color: #fff;}
.hero p {margin: 6px 0 0; color: #f1f1f1; opacity: .9;}
.kpi {background: #1A1D26; border: 1px solid #2A2E3A; border-radius: 14px; padding: 18px 20px;}
.kpi .v {font-size: 1.9rem; font-weight: 700; color: #FAFAFA;}
.kpi .l {font-size: .8rem; color: #9AA0AE; text-transform: uppercase; letter-spacing: .06em;}
.card {background: #1A1D26; border: 1px solid #2A2E3A; border-radius: 12px; overflow: hidden; margin-bottom: 18px; transition: transform .15s, border-color .15s;}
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
[data-testid="stSidebar"] {background: #1A1D26;}
footer {visibility: hidden;}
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

    main, side = st.columns([2, 1])
    with main:
        hero("Find the next hit,<br>or your next watch.",
             "Trends and rating predictions across Netflix, Prime Video, Hulu and Disney+")
        st.button("Test a story idea", type="primary", on_click=open_page, args=("Pitch",))
    for title, note, word in (("Pick by mood", "Five picks in one tap", "Mood"),
                              ("Browse titles", "Posters, plots and cast", "Browse")):
        with side.container(border=True):
            st.button(title, width="stretch", on_click=open_page, args=(word,))
            st.caption(note)
    df = load_platforms()
    c = st.columns(3)
    kpi(c[0], "Titles", f"{len(df):,}")
    kpi(c[1], "Platforms", len(PLAT))
    kpi(c[2], "Model accuracy (held-out titles)", "75%")
    st.write("")

    left, right = st.columns(2)
    g = df.explode("genre_list")["genre_list"].value_counts().head(12).reset_index()
    g.columns = ["Genre", "Titles"]
    left.plotly_chart(style(px.bar(g.sort_values("Titles"), x="Titles", y="Genre",
                                   orientation="h", title="Top 12 genres")))
    split = df["type"].value_counts().reset_index()
    split.columns = ["Type", "Titles"]
    right.plotly_chart(style(px.pie(split, names="Type", values="Titles",
                                    title="Movies vs TV shows", hole=0.5)))

    per = pd.DataFrame({"Platform": list(PLAT.values()),
                        "Titles": [int(df[c_].sum()) for c_ in PLAT]})
    st.plotly_chart(style(px.bar(per, x="Platform", y="Titles", color="Platform",
                                 title="Titles per platform")))
    st.caption("Platform availability is a 2020-21 snapshot. A title on several platforms counts once for each.")


def page_trends():
    st.title(" Trends and Platform Viewer")
    tab1, tab2 = st.tabs(["Forecasts", "Platform comparison"])

    with tab1:
        fc, summ = load_forecasts()
        series = st.selectbox("Genre or series", sorted(fc["series"].unique()))
        d = fc[fc["series"] == series].sort_values("ds").reset_index(drop=True)
        n = 3 if series.startswith("Platform") else 36
        d["is_fc"] = False
        d.loc[d.index[-n:], "is_fc"] = True
        lo, hi = int(d["ds"].dt.year.min()), int(d["ds"].dt.year.max())
        yr = st.slider("Year range", lo, hi, (lo, hi))
        m = d[(d["ds"].dt.year >= yr[0]) & (d["ds"].dt.year <= yr[1])]
        hist, fut = m[~m["is_fc"]], m[m["is_fc"]]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist["ds"], y=hist["yhat"], name="Model fit",
                                 line=dict(color="#4C72B0")))
        if not fut.empty:
            fig.add_trace(go.Scatter(x=fut["ds"], y=fut["yhat_upper"], line=dict(width=0),
                                     showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=fut["ds"], y=fut["yhat_lower"], fill="tonexty",
                                     fillcolor="rgba(196,78,82,0.2)", line=dict(width=0),
                                     name="Uncertainty range"))
            fig.add_trace(go.Scatter(x=fut["ds"], y=fut["yhat"], name="Forecast",
                                     line=dict(color="#C44E52", dash="dash")))
        fig.update_layout(title=f"{series}: titles added per period", yaxis_title="Titles")
        st.plotly_chart(fig)

        row = summ[summ["Series"].str.contains(series.replace("Platform: ", ""), regex=False)]
        if not row.empty:
            r = row.iloc[0]
            st.write(f"**Trend:** {r['Trend']} ({r['Change_%']}% vs the last 12 months)")
        with st.expander("Forecast summary for all series"):
            st.dataframe(summ)
        st.caption("Netflix series are monthly counts of titles added. Platform series use yearly "
                   "release counts, so treat them as indicative only.")

    with tab2:
        df = load_platforms()
        rated = df.dropna(subset=["imdb_rating"])
        avg = pd.DataFrame({"Platform": list(PLAT.values()),
                            "Average IMDb rating": [rated.loc[rated[c] == 1, "imdb_rating"].mean()
                                                    for c in PLAT]})
        st.plotly_chart(px.bar(avg, x="Platform", y="Average IMDb rating",
                               title="Average IMDb rating by platform", range_y=[5, 7.5]))
        g = df.explode("genre_list")
        top8 = g["genre_list"].value_counts().head(8).index
        mix = pd.DataFrame({name: (g[g[c] == 1]["genre_list"].value_counts(normalize=True) * 100)
                            .reindex(top8).fillna(0) for c, name in PLAT.items()})
        st.plotly_chart(px.imshow(mix.round(1), text_auto=True, aspect="auto",
                                  color_continuous_scale="YlGnBu",
                                  title="Genre mix by platform (% of genre tags)"))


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
    "Crime": r"kill\w*|murder\w*|gun\w*|shot|police|detective|gangster\w*|robbery|heist",
    "Thriller": r"kill\w*|murder\w*|gun\w*|kidnap\w*|conspiracy|revenge|hostage",
    "Romance": r"love|romance|romantic|wedding|marry|marriage|dating",
    "Horror": r"ghost\w*|haunt\w*|demon\w*|zombie\w*|curse\w*",
    "Sci-Fi": r"alien\w*|robot\w*|spaceship\w*|time travel",
    "Comedy": r"funny|comedy|hilarious|prank\w*",
}
NON_FICTION = {"Documentary", "Reality-TV", "News", "Talk-Show", "Game-Show"}


def story_genres(story, weights, options):
    """Return up to 3 (genre, reason) pairs read from the story."""
    found = []
    for g, pattern in STORY_WORDS.items():
        words = re.findall(rf"\b(?:{pattern})\b", story.lower())
        if words and g in options:
            found.append((len(words), g, "words in your story: " + ", ".join(sorted(set(words)))))
    picks = [(g, why) for _, g, why in sorted(found, key=lambda t: -t[0])][:3]
    for g, _ in sorted(weights.items(), key=lambda kv: -kv[1]):
        if len(picks) >= (2 if picks else 3):
            break
        if g in options and g not in NON_FICTION and g not in dict(picks):
            picks.append((g, "common among similar titles"))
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


def render_pitch_result(res, tmdb_rating=None):
    """Unified renderer for every Pitch Predictor result."""
    st.subheader(f"Prediction — {res.get('label', 'Pitch')}")
    inp = res["input_summary"]
    st.caption(
        f"Mode: **{res['mode']}**  ·  Format: **{inp['type']}**  ·  "
        f"Genres: **{', '.join(inp['genres'])}**  ·  "
        f"Year: **{inp['year']}** ({inp['runtime']} min)  ·  "
        f"Platforms: **{', '.join(inp['platforms']) or 'Platform-agnostic'}**"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted IMDb rating", f"{res['rating_point']:.1f} / 10")
    c2.metric("Calibrated 80% range", f"{res['rating_lo']:.1f} – {res['rating_hi']:.1f}")
    delta_vs_base = (res["prob_7plus"] - res["base_rate_7plus"]) * 100
    c3.metric(
        "Chance of 7.0+",
        f"{res['prob_7plus']:.0%}",
        delta=f"{delta_vs_base:+.0f} pp vs {inp['type']} avg",
    )
    c4.metric(
        "Model agreement",
        res["agreement"],
        delta=f"{res['other_model']}: {res['other_model_rating']:.1f} ({res['other_model_prob']:.0%})",
        delta_color="off",
    )

    if res["verdict_tone"] == "success":
        st.success(f"**Verdict: {res['verdict']}** — expected to score 7.0+ on IMDb ({res['model']}).")
    elif res["verdict_tone"] == "warning":
        st.warning(f"**Verdict: {res['verdict']}** — borderline confidence (40–60% chance of 7.0+).")
    else:
        st.info(f"**Verdict: {res['verdict']}** — expected below 7.0 on IMDb ({res['model']}).")

    if tmdb_rating:
        diff = res["rating_point"] - float(tmdb_rating)
        st.write(
            f"**TMDB audience rating:** {float(tmdb_rating):.1f} / 10  |  "
            f"**Predicted IMDb vs TMDB:** {diff:+.1f} "
            f"*(different user bases; treat as directional comparison)*"
        )

    for w in res.get("warnings", []):
        st.warning(w)

    if res.get("raw_tree_lo") is not None:
        st.caption(
            f"80% range uses empirical residual calibration. "
            f"Raw RF 10–90% tree quantiles: {res['raw_tree_lo']:.1f}–{res['raw_tree_hi']:.1f} "
            f"(63.9% test coverage)."
        )

    # ---------- Directional local explanation ----------
    st.markdown("#### What pushed this score up or down")
    pos = res["drivers"]["positive"]
    neg = res["drivers"]["negative"]
    if not pos and not neg:
        st.caption("No single factor shifted the prediction significantly relative to baseline.")
    else:
        d1, d2 = st.columns(2)
        with d1:
            st.markdown("**Pushed score UP (+)**")
            if pos:
                for d in pos:
                    st.markdown(
                        f"- **{d['factor']}**: `{d['delta_rating']:+.2f}` rating "
                        f"(`{d['delta_prob']:+.1%}` P(7+)) — *{d['detail']}*"
                    )
            else:
                st.caption("None significant.")
        with d2:
            st.markdown("**Pulled score DOWN (−)**")
            if neg:
                for d in neg:
                    st.markdown(
                        f"- **{d['factor']}**: `{d['delta_rating']:+.2f}` rating "
                        f"(`{d['delta_prob']:+.1%}` P(7+)) — *{d['detail']}*"
                    )
            else:
                st.caption("None significant.")
        st.caption(
            f"Computed via counterfactual ablation on **{res['model']}** "
            f"(comparing the pitch with each individual factor removed or reset)."
        )

    if res.get("matched_terms"):
        terms = ", ".join(f"`{t}` ({w:.2f})" for t, w in res["matched_terms"])
        st.markdown(f"**Matched story keywords (TF-IDF):** {terms}")

    # ---------- Actionable Fix My Pitch / What-If levers ----------
    if res.get("what_if"):
        st.markdown("#### 🛠️ Fix my pitch — What-If levers")
        for s in res["what_if"]:
            st.markdown(
                f"- **{s['change']}** → `{s['new_rating']:.1f} / 10` "
                f"(`{s['delta_rating']:+.2f}` rating, `{s['new_prob']:.0%}` P(7+), `{s['delta_prob']:+.1%}`)"
            )

    # ---------- Same-format comparable titles ----------
    near = res.get("comparables", pd.DataFrame())
    cs = res.get("comp_stats", {})
    if not near.empty:
        st.markdown(f"#### Comparable existing {cs.get('format', 'title')}s")
        if cs.get("weak_match"):
            st.info(
                f"Weak catalogue match (top similarity `{cs.get('max_sim', 0):.2f}`) — "
                "interpret comparable ratings cautiously."
            )
        if cs.get("count_rated"):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Median IMDb", f"{cs['median']:.1f}")
            m2.metric("Mean IMDb", f"{cs['mean']:.1f}")
            m3.metric("Range", f"{cs['min']:.1f} – {cs['max']:.1f}")
            m4.metric("Share 7.0+", f"{cs['share_7plus']:.0%}")

        disp = near[["title", "release_year", "listed_in", "similarity", "imdb_rating", "imdb_votes"]].copy()
        disp.columns = ["Title", "Year", "Genres", "Similarity", "IMDb rating", "Votes"]
        disp["Similarity"] = (disp["Similarity"] * 100).round(0).astype(int).astype(str) + "%"
        disp["IMDb rating"] = disp["IMDb rating"].round(1)
        disp["Votes"] = disp["Votes"].apply(lambda v: f"{int(v):,}" if pd.notna(v) else "—")
        st.dataframe(disp, width="stretch", hide_index=True)

    st.caption(
        "Statistical estimate from historical OTT catalogue metadata and synopsis text (up to 2021). "
        "It does not judge writing craft, casting, budget, or marketing."
    )


def page_predictor():
    hero(
        " Pitch Predictor",
        "Unified prediction logic with calibrated 80% uncertainty, directional drivers, "
        "Fix-my-pitch What-If levers, and same-format comparable titles.",
    )
    cols, _, _ = get_pitch_bundle()
    genre_opts = sorted(c[6:] for c in cols if c.startswith("genre_"))
    age_opts = sorted(c[4:] for c in cols if c.startswith("age_"))
    ages_ordered = [a for a in AGE_ORDER if a in age_opts] + [a for a in age_opts if a not in AGE_ORDER]

    tab_story, tab_manual, tab_tmdb = st.tabs(
        ["From Story (AI genre detection)", "Manual Inputs", "Live TMDB Lookup"]
    )

    # ---------- Tab 1: From Story ----------
    with tab_story:
        story = st.text_area(
            "Your story (2 to 3 lines)",
            height=110,
            placeholder="A retired detective in Mumbai is pulled back into a case when his "
            "former partner disappears, forcing him to face a conspiracy inside the police.",
        )
        c1, c2 = st.columns(2)
        kind = c1.radio("Type", ["Movie", "TV Show"], horizontal=True, key="story_kind")
        year = c1.slider("Release year", 1980, 2030, 2026, key="story_year")
        runtime = c1.slider(
            "Runtime (minutes, per episode for TV)",
            15,
            240,
            110 if kind == "Movie" else 45,
            key="story_runtime",
        )
        plats = c2.multiselect("Platforms", list(PLAT.values()), default=["Netflix"], key="story_plats")
        age = c2.selectbox(
            "Age rating",
            ages_ordered,
            index=ages_ordered.index("13+") if "13+" in ages_ordered else 0,
            key="story_age",
        )
        manual = c2.multiselect(
            "Override genres (optional — leave empty to detect from the story)",
            genre_opts,
            key="story_manual",
        )
        model_name = st.selectbox("Model", ["Random Forest", "XGBoost"], key="story_model")

        if st.button("Predict outcome", type="primary", key="story_predict"):
            if len(story.split()) < 8 and not manual:
                st.warning("Please write at least a couple of full sentences, or choose genres manually.")
            else:
                bundle = get_recommender_bundle()
                weights, _, _ = infer_genres(story, bundle) if story.strip() else ({}, [], [])
                read = story_genres(story, weights, genre_opts) if story.strip() else []
                genres = manual or [g for g, _ in read]
                if not genres:
                    st.warning("Couldn't match this story to any genre. Add more detail or pick genres manually.")
                else:
                    res = run_pitch_prediction(
                        year=year,
                        runtime=runtime,
                        is_tv=(kind == "TV Show"),
                        platforms=plats,
                        genres=genres,
                        age=age,
                        model_name=model_name,
                        story=story,
                        label="Story Pitch",
                    )
                    res["genre_reasons"] = [] if manual else read
                    if manual and read and not (set(manual) & {g for g, _ in read}):
                        res["genre_mismatch_note"] = (
                            f"Your story reads like {', '.join(g for g, _ in read)}, "
                            f"but you selected {', '.join(manual)}. This score reflects your override."
                        )
                    st.session_state["pitch_story_res"] = res

        if "pitch_story_res" in st.session_state:
            s_res = st.session_state["pitch_story_res"]
            if s_res.get("genre_reasons"):
                st.caption(
                    "Detected genres: "
                    + " · ".join(f"**{g}** ({why})" for g, why in s_res["genre_reasons"])
                )
            if s_res.get("genre_mismatch_note"):
                st.warning(s_res["genre_mismatch_note"])
            render_pitch_result(s_res)

    # ---------- Tab 2: Manual ----------
    with tab_manual:
        st.write("Fill in structured details directly. Routes classification to the metadata-only v1 model (zero missing-text bias).")
        c1, c2 = st.columns(2)
        kind2 = c1.radio("Type", ["Movie", "TV Show"], horizontal=True, key="manual_kind")
        year2 = c1.slider("Release year", 1980, 2030, 2026, key="manual_year")
        runtime2 = c1.slider(
            "Runtime (minutes, per episode for TV)",
            15,
            240,
            110 if kind2 == "Movie" else 45,
            key="manual_runtime",
        )
        genres2 = c2.multiselect(
            "Genres",
            genre_opts,
            default=["Drama"] if "Drama" in genre_opts else [],
            key="manual_genres",
        )
        age2 = c2.selectbox(
            "Age rating",
            ages_ordered,
            index=ages_ordered.index("Unknown") if "Unknown" in ages_ordered else 0,
            key="manual_age",
        )
        plats2 = c2.multiselect("Platforms", list(PLAT.values()), default=["Netflix"], key="manual_plats")
        model_name2 = st.selectbox("Model", ["Random Forest", "XGBoost"], key="manual_model")

        if st.button("Predict outcome", type="primary", key="manual_predict"):
            if not genres2:
                st.warning("Please select at least one genre.")
            else:
                st.session_state["pitch_manual_res"] = run_pitch_prediction(
                    year=year2,
                    runtime=runtime2,
                    is_tv=(kind2 == "TV Show"),
                    platforms=plats2,
                    genres=genres2,
                    age=age2,
                    model_name=model_name2,
                    story="",
                    label="Manual Pitch",
                )

        if "pitch_manual_res" in st.session_state:
            render_pitch_result(st.session_state["pitch_manual_res"])

    # ---------- Tab 3: Live TMDB Lookup ----------
    with tab_tmdb:
        st.write("Search any title on TMDB; its overview, genres, year, and runtime run through the exact same pipeline.")
        from tmdb_enrich import search_tmdb, enrich_by_tmdb_id

        if not tmdb_key():
            st.warning("No TMDB API key found. Add `TMDB_API_KEY` to `.streamlit/secrets.toml` to use live search.")

        @st.cache_data(ttl=86400)
        def get_tmdb_genres():
            key = tmdb_key()
            if not key:
                return {}
            r = requests.get(
                "https://api.themoviedb.org/3/genre/movie/list", params={"api_key": key}, timeout=10
            )
            mg = {g["id"]: g["name"] for g in r.json().get("genres", [])} if r.status_code == 200 else {}
            r2 = requests.get(
                "https://api.themoviedb.org/3/genre/tv/list", params={"api_key": key}, timeout=10
            )
            tg = {g["id"]: g["name"] for g in r2.json().get("genres", [])} if r2.status_code == 200 else {}
            return {**mg, **tg}

        tmdb_genres = get_tmdb_genres()
        query = st.text_input("Search a movie or TV show on TMDB", key="tmdb_search")
        results = search_tmdb(query) if (query and tmdb_key()) else []

        selected = None
        if results:
            def tmdb_label(r):
                t = r.get("title") or r.get("name", "")
                y = (r.get("release_date") or r.get("first_air_date") or "")[:4]
                return f"{t} ({y or '?'}) [{r.get('media_type', 'title')}]"

            selected = st.selectbox("Results", results, format_func=tmdb_label, key="tmdb_select")

        if selected:
            media_type = selected.get("media_type", "movie")
            tmdb_id = selected["id"]
            with st.spinner("Fetching TMDB details..."):
                details = enrich_by_tmdb_id(tmdb_id, media_type)

            col1, col2 = st.columns([1, 3])
            if selected.get("poster_path"):
                col1.image(f"https://image.tmdb.org/t/p/w300{selected['poster_path']}", width=200)
            else:
                col1.write("No poster")

            title = selected.get("title") or selected.get("name", "Unknown")
            overview = selected.get("overview") or ""
            year_str = (selected.get("release_date") or selected.get("first_air_date") or "")[:4]
            year_val = int(year_str) if year_str.isdigit() else 2021

            col2.subheader(title)
            col2.write(f"**Type:** {media_type.title()}  |  **Year:** {year_val}")
            if overview:
                col2.write(overview)
            if details.get("vote_average"):
                col2.metric("TMDB Audience Rating", f"{details['vote_average']:.1f} / 10")
            if details.get("vote_count"):
                col2.write(f"Votes: {details['vote_count']:,}")

            tmdb_genre_names = [
                tmdb_genres.get(gid, "") for gid in selected.get("genre_ids", []) if tmdb_genres.get(gid)
            ]
            if tmdb_genre_names:
                col2.write(f"**TMDB Genres:** {', '.join(tmdb_genre_names)}")
            if details.get("keywords"):
                col2.write(f"**Keywords:** {', '.join(details['keywords'][:8])}")
            if details.get("production_companies"):
                col2.write(f"**Production:** {', '.join(details['production_companies'][:5])}")
            if details.get("networks") and media_type == "tv":
                col2.write(f"**Networks:** {', '.join(details['networks'])}")
            if details.get("trailer_key"):
                col2.write(f"[Watch Trailer](https://www.youtube.com/watch?v={details['trailer_key']})")

            mapped_genres = []
            for gname in tmdb_genre_names:
                for mg in GENRE_MAP.get(gname, [gname]):
                    if mg in genre_opts and mg not in mapped_genres:
                        mapped_genres.append(mg)

            st.divider()
            st.subheader("Run Pitch Predictor on TMDB Data")
            c1, c2, c3 = st.columns(3)
            is_tv_tmdb = media_type == "tv"
            runtime_tmdb = c1.slider(
                "Runtime (minutes)",
                15,
                240,
                int(details.get("runtime") or (45 if is_tv_tmdb else 110)),
                key=f"tmdb_runtime_{tmdb_id}",
            )
            year_tmdb = c2.slider(
                "Release year",
                1980,
                2030,
                min(max(year_val, 1980), 2030),
                key=f"tmdb_year_{tmdb_id}",
            )
            plats_tmdb = c3.multiselect(
                "Platforms", list(PLAT.values()), default=["Netflix"], key=f"tmdb_plats_{tmdb_id}"
            )
            age_tmdb = st.selectbox(
                "Age rating",
                ages_ordered,
                index=ages_ordered.index("Unknown") if "Unknown" in ages_ordered else 0,
                key=f"tmdb_age_{tmdb_id}",
            )
            genres_tmdb = st.multiselect(
                "Genres (auto-mapped from TMDB, editable)",
                genre_opts,
                default=mapped_genres[:3] if mapped_genres else ["Drama"],
                key=f"tmdb_genres_{tmdb_id}",
            )
            use_overview = st.checkbox(
                "Include TMDB overview text in prediction",
                value=bool(overview),
                disabled=not bool(overview),
                key=f"tmdb_use_ov_{tmdb_id}",
            )
            model_tmdb = st.selectbox("Model", ["Random Forest", "XGBoost"], key=f"tmdb_model_{tmdb_id}")

            if st.button("Predict outcome", type="primary", key=f"tmdb_predict_{tmdb_id}"):
                if not genres_tmdb:
                    st.warning("Please select at least one genre.")
                else:
                    res_tmdb = run_pitch_prediction(
                        year=year_tmdb,
                        runtime=runtime_tmdb,
                        is_tv=is_tv_tmdb,
                        platforms=plats_tmdb,
                        genres=genres_tmdb,
                        age=age_tmdb,
                        model_name=model_tmdb,
                        story=overview if use_overview else "",
                        label=f"TMDB: {title}",
                    )
                    res_tmdb["tmdb_rating"] = details.get("vote_average")
                    res_tmdb["tmdb_id"] = tmdb_id
                    st.session_state["pitch_tmdb_res"] = res_tmdb

            if (
                "pitch_tmdb_res" in st.session_state
                and st.session_state["pitch_tmdb_res"].get("tmdb_id") == tmdb_id
            ):
                render_pitch_result(
                    st.session_state["pitch_tmdb_res"],
                    tmdb_rating=st.session_state["pitch_tmdb_res"].get("tmdb_rating"),
                )

    # ---------- Stateful side-by-side comparison ----------
    st.divider()
    st.subheader("Compare two pitches")
    st.write("Both pitches stay saved in session state, so clicking **Predict Pitch B** keeps **Pitch A**.")

    def _pitch_form(suffix, default_label):
        st.markdown(f"#### {default_label}")
        story_s = st.text_area(
            "Story (optional)",
            height=90,
            placeholder="Write 2–3 lines or leave blank for metadata-only...",
            key=f"comp_story_{suffix}",
        )
        kind_s = st.radio("Type", ["Movie", "TV Show"], horizontal=True, key=f"comp_kind_{suffix}")
        year_s = st.slider("Year", 1980, 2030, 2025, key=f"comp_year_{suffix}")
        runtime_s = st.slider(
            "Runtime (min)", 15, 240, 110 if kind_s == "Movie" else 45, key=f"comp_runtime_{suffix}"
        )
        genres_s = st.multiselect(
            "Genres (leave empty to auto-detect from story)",
            genre_opts,
            default=["Drama"] if suffix == "a" else ["Documentary"],
            key=f"comp_genres_{suffix}",
        )
        age_s = st.selectbox(
            "Age rating",
            ages_ordered,
            index=ages_ordered.index("Unknown") if "Unknown" in ages_ordered else 0,
            key=f"comp_age_{suffix}",
        )
        plats_s = st.multiselect(
            "Platforms", list(PLAT.values()), default=["Netflix"], key=f"comp_plats_{suffix}"
        )
        model_s = st.selectbox("Model", ["Random Forest", "XGBoost"], key=f"comp_model_{suffix}")
        if st.button(f"Predict {default_label}", type="primary", key=f"comp_predict_{suffix}"):
            use_genres = genres_s
            if not use_genres and len(story_s.split()) >= 5:
                weights, _, _ = infer_genres(story_s, get_recommender_bundle())
                use_genres = [g for g, _ in story_genres(story_s, weights, genre_opts)]
            if not use_genres:
                st.warning(f"{default_label}: please select at least one genre or enter a longer story.")
            else:
                st.session_state[f"pitch_comp_{suffix}"] = run_pitch_prediction(
                    year=year_s,
                    runtime=runtime_s,
                    is_tv=(kind_s == "TV Show"),
                    platforms=plats_s,
                    genres=use_genres,
                    age=age_s,
                    model_name=model_s,
                    story=story_s,
                    label=default_label,
                )

    comp1, comp2 = st.columns(2)
    with comp1:
        _pitch_form("a", "Pitch A")
    with comp2:
        _pitch_form("b", "Pitch B")

    res_a = st.session_state.get("pitch_comp_a")
    res_b = st.session_state.get("pitch_comp_b")
    if res_a or res_b:
        rcol1, rcol2 = st.columns(2)
        if res_a:
            with rcol1:
                st.metric("Pitch A rating", f"{res_a['rating_point']:.1f} / 10", delta=res_a["verdict"])
                st.caption(
                    f"P(7.0+): **{res_a['prob_7plus']:.0%}** · 80% range: "
                    f"**{res_a['rating_lo']:.1f}–{res_a['rating_hi']:.1f}** · {res_a['mode']}"
                )
        if res_b:
            with rcol2:
                st.metric("Pitch B rating", f"{res_b['rating_point']:.1f} / 10", delta=res_b["verdict"])
                st.caption(
                    f"P(7.0+): **{res_b['prob_7plus']:.0%}** · 80% range: "
                    f"**{res_b['rating_lo']:.1f}–{res_b['rating_hi']:.1f}** · {res_b['mode']}"
                )

    if res_a and res_b:
        st.markdown("#### Side-by-side comparison")
        comp_table = pd.DataFrame(
            [
                {"Metric": "Format", "Pitch A": res_a["input_summary"]["type"], "Pitch B": res_b["input_summary"]["type"]},
                {"Metric": "Predicted IMDb Rating", "Pitch A": f"{res_a['rating_point']:.1f}", "Pitch B": f"{res_b['rating_point']:.1f}"},
                {"Metric": "Calibrated 80% Range", "Pitch A": f"{res_a['rating_lo']:.1f} – {res_a['rating_hi']:.1f}", "Pitch B": f"{res_b['rating_lo']:.1f} – {res_b['rating_hi']:.1f}"},
                {"Metric": "Chance of 7.0+", "Pitch A": f"{res_a['prob_7plus']:.0%}", "Pitch B": f"{res_b['prob_7plus']:.0%}"},
                {"Metric": "Verdict", "Pitch A": res_a["verdict"], "Pitch B": res_b["verdict"]},
                {"Metric": "Model Agreement", "Pitch A": res_a["agreement"], "Pitch B": res_b["agreement"]},
                {"Metric": "Comparable Median IMDb", "Pitch A": f"{res_a['comp_stats']['median']:.1f}" if res_a["comp_stats"].get("median") else "—", "Pitch B": f"{res_b['comp_stats']['median']:.1f}" if res_b["comp_stats"].get("median") else "—"},
            ]
        )
        st.dataframe(comp_table, width="stretch", hide_index=True)

        dr = res_a["rating_point"] - res_b["rating_point"]
        dp = res_a["prob_7plus"] - res_b["prob_7plus"]
        if dp > 0.01 or (abs(dp) <= 0.01 and dr > 0.05):
            st.success(f"**Pitch A leads** (`{dp:+.0%}` chance of 7.0+, `{dr:+.1f}` predicted rating).")
        elif dp < -0.01 or (abs(dp) <= 0.01 and dr < -0.05):
            st.success(f"**Pitch B leads** (`{-dp:+.0%}` chance of 7.0+, `{-dr:+.1f}` predicted rating).")
        else:
            st.info("Both pitches have essentially the same predicted outcome.")

    # ---------- Recent Pitch History ----------
    if st.session_state.get("pitch_history"):
        with st.expander("Recent pitch history (this session)"):
            st.dataframe(pd.DataFrame(st.session_state["pitch_history"]), width="stretch", hide_index=True)
            if st.button("Clear pitch history", key="clear_pitch_history"):
                st.session_state["pitch_history"] = []
                st.rerun()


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
