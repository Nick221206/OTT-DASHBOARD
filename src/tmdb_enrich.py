import requests
import tomllib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://api.themoviedb.org/3"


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
        import streamlit as st
        return st.secrets["TMDB_API_KEY"]
    except Exception:
        return os.getenv("TMDB_API_KEY")


KEY = tmdb_key()


def tmdb_get(path, **params):
    if not KEY:
        return None
    try:
        r = requests.get(
            f"{BASE}/{path}", params={"api_key": KEY, **params}, timeout=10
        )
        return r.json() if r.status_code == 200 else None
    except requests.RequestException:
        return None


def enrich_by_tmdb_id(tmdb_id, media_type="movie"):
    """Return keywords, production companies, networks, trailer key, popularity, etc."""
    d = tmdb_get(
        f"{media_type}/{tmdb_id}",
        append_to_response="keywords,production_companies,networks,videos",
    )
    if not d:
        return {}
    out = {
        "keywords": [k["name"] for k in d.get("keywords", {}).get("keywords", [])],
        "production_companies": [c["name"] for c in d.get("production_companies", [])],
        "networks": [n["name"] for n in d.get("networks", [])] if media_type == "tv" else [],
        "trailer_key": None,
        "vote_average": d.get("vote_average"),
        "vote_count": d.get("vote_count"),
        "popularity": d.get("popularity"),
        "budget": d.get("budget"),
        "revenue": d.get("revenue"),
        "runtime": d.get("runtime"),
    }
    for v in d.get("videos", {}).get("results", []):
        if v.get("site") == "YouTube" and v.get("type") in ("Trailer", "Teaser"):
            out["trailer_key"] = v["key"]
            break
    return out


def search_tmdb(query, media_type="multi"):
    """Search TMDB by title. Returns list of results."""
    data = tmdb_get("search/multi", query=query)
    if not data:
        return []
    return [
        r
        for r in data.get("results", [])
        if r.get("media_type") in ("movie", "tv")
    ][:8]