# OTT Content Trends and Prediction Dashboard

Final-year B.Sc. Data Science project. A Streamlit dashboard that analyses OTT catalogue data and predicts the chance a new title scores 7.0+ on IMDb.

## Main feature: Pitch Predictor

The Pitch Predictor is the centrepiece of the app. A user enters a story (2–3 lines), and the app estimates:

- Predicted IMDb rating (0–10)
- Uncertainty range (10–90% from tree quantiles)
- Chance of a 7.0+ rating
- Simple verdict: **Likely 7.0+** (≥60%), **Uncertain** (40–60%), or **Unlikely** (<40%)
- 5 similar existing titles with their IMDb ratings
- Plain-English explanation of what drove the score up or down (based on Random Forest feature importances)

The story text is a real model input: it is converted to TF-IDF text features (fitted on training data only) and combined with structured features (genre, year, runtime, age rating, platform, type).

## How it works

1. **Story → TF-IDF**: The user's story is transformed with a TF-IDF vectorizer fitted on Netflix title descriptions from the training split only.
2. **Structured features**: Genre, platform, age rating, release year, runtime, and type are encoded as multi-hot booleans.
3. **Model**: A Random Forest (or XGBoost) classifier predicts the probability of a 7.0+ IMDb rating; a regressor predicts the rating point estimate.
4. **Similar titles**: The app finds the 5 most similar titles in the Netflix catalogue using TF-IDF cosine similarity and shows their IMDb ratings.

## Pages

- **Pitch Predictor** (default): story-based and manual rating prediction, plus side-by-side comparison of two pitches
- **Overview**: key metrics and charts from the cleaned OTT catalogue
- **Trends**: Netflix title-addition forecasts by genre and platform
- **Browse**: filter and explore the catalogue with poster lookup via TMDB

## Data

- `data/raw/`: IMDb title basics/ratings, Netflix titles, Movies on Streaming Platforms, TV shows
- `data/clean/`: merged platform catalogue with IMDb ratings; forecast outputs
- `models/`: trained Random Forest and XGBoost models, TF-IDF vectorizer, feature columns

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the app:

```bash
streamlit run app.py
```

## TMDB API key

Some pages (Browse poster lookup, Pitch Predictor TMDB tab) use the TMDB API. Add your key to `.streamlit/secrets.toml`:

```toml
TMDB_API_KEY = "your_key_here"
```

Never commit this file — it is listed in `.gitignore`.

## Files

- `app.py` — Streamlit app (Pitch Predictor is the first page)
- `src/train_pitch_v2.py` — trains the pitch rating/classification models with TF-IDF text features
- `src/pitch_infer.py` — inference: loads models, builds feature rows, predicts
- `src/recommender.py` — builds and loads the TF-IDF recommender bundle for similar-title lookup
- `src/mood.py` — mood-based discovery (not yet wired to a dashboard page)
- `src/clean_merge.py` — cleans and merges raw OTT data
- `src/forecast.py` — Prophet forecasts of Netflix title additions
- `src/eda_platforms.py` — generates the EDA figures
