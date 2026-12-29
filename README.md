# OTT Content Trends and Prediction Dashboard

Final-year B.Sc. Data Science project covering Netflix, Prime Video, Hulu, and Disney+.

**Live app:** https://ott-dashboard.streamlit.app/

## Features
- **Overview:** title counts, top genres, movies vs TV shows, and platform split
- **Trends:** Prophet forecasts with uncertainty bands and platform comparison heatmaps
- **Browse:** filter the catalogue, load TMDB posters concurrently, and open a story/cast popup
- **Pitch Predictor (Page 4):** unified pipeline across **From Story** (keyword + TF-IDF genre detection), **Manual Inputs** (metadata-only routing), **Live TMDB Lookup** (using real overview text), and **Side-by-Side Comparison** — featuring calibrated 80% uncertainty ranges, dual-model agreement (Random Forest & XGBoost), directional up/down drivers, matched TF-IDF keywords, actionable What-If levers, and same-format comparable titles
- **Mood (Page 5):** emoji and text-based mood suggestions using TF-IDF ranking

## Data
- Public streaming catalogue files (availability is a 2020–21 snapshot, merged to **14,882 titles**, **12,569 rated**)
- IMDb non-commercial datasets (ratings, votes, genres, runtime). Information courtesy of IMDb (https://www.imdb.com). Used with permission.
- TMDB API for posters, cast/credits, and live title details. This product uses the TMDB API but is not endorsed or certified by TMDB.

## Model Results (Held-Out 20% Stratified Test Set)

### Classification — Chance of IMDb Rating 7.0+ (Baseline: 61.9%)
| Version | Model | Features | Accuracy | F1 | ROC-AUC | Brier |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| v1 (Metadata-only) | Random Forest | 38 | 0.754 | 0.670 | **0.834** | — |
| v1 (Metadata-only) | XGBoost | 38 | 0.756 | **0.672** | 0.830 | — |
| v2 (Story + Meta) | Random Forest | 241 | 0.744 | — | 0.825 | 0.168 |
| v2 (Story + Meta) | XGBoost | 241 | **0.762** | — | 0.830 | **0.162** |

### Regression — Predicted IMDb Rating (0–10)
| Version | Model | MAE | R² | Empirical 80% Half-Width |
| :--- | :--- | ---: | ---: | ---: |
| v2 (Story + Meta) | Random Forest | **0.742** | **0.395** | ±1.173 |
| v2 (Story + Meta) | XGBoost | 0.750 | 0.387 | ±1.189 |

## Limitations
- Predictions use genre, year, runtime, age rating, platform, and brief synopsis text — not writing craft, cast, budget, or marketing.
- The OTT catalogue snapshot ends in 2021; future years are clamped to 2021 for tree inference with an explicit warning.
- Only 29.4% of rated titles have matched Netflix descriptions; metadata-only mode automatically routes classification to v1 to avoid empty-text proxy bias.
- What-If levers reflect historical patterns, not proven causal effects.

## Run Locally & Test
```bash
pip install -r requirements.txt
streamlit run app.py
```

For posters and live TMDB lookup, add `TMDB_API_KEY` to `.streamlit/secrets.toml`. Do not commit that file.
