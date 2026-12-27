# OTT Content Trends and Prediction Dashboard

Final-year B.Sc. Data Science project covering Netflix, Prime Video, Hulu and Disney+.

**Live app:** https://ott-dashboard.streamlit.app/

## Features
- **Overview:** title counts, top genres, movies vs TV shows
- **Trends:** Prophet forecasts and platform comparison
- **Browse:** filter the catalogue and open a story popup
- **Pitch Predictor:** chance of a new story being rated 7.0+, with "Fix my pitch" suggestions
- **Mood:** suggestions based on how you feel (TF-IDF and mood-to-genre mapping)

## Data
- Public streaming catalogue files (availability is a 2020-21 snapshot)
- IMDb non-commercial datasets (ratings, genres, runtime). Information courtesy of IMDb (https://www.imdb.com). Used with permission.
- TMDB for posters and story details. This product uses the TMDB API but is not endorsed or certified by TMDB.

## Model results (held-out 20% test set)
| Model | Accuracy | F1 | ROC AUC |
|---|---|---|---|
| Random Forest | 0.754 | 0.670 | 0.834 |
| XGBoost | 0.756 | 0.672 | 0.830 |

Always guessing "not high" gives about 0.619 accuracy.

## Limitations
- Predictions use genre, year, runtime, age rating and platform, not writing, cast or marketing.
- The test split is random, not time-based.
- "Fix my pitch" shows patterns in past titles, not proven causes.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
For posters, add `TMDB_API_KEY` to `.streamlit/secrets.toml`. Do not commit that file.
