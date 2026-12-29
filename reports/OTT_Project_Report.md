# OTT Content Trends and Prediction Dashboard

**Final-Year B.Sc. Data Science Project Report**

| Field | Details |
| :--- | :--- |
| **Project Title** | OTT Content Trends and Prediction Dashboard |
| **Domain** | Data Science, Machine Learning, Natural Language Processing & Time-Series Forecasting |
| **Platforms Analysed** | Netflix, Amazon Prime Video, Hulu, Disney+ |
| **Student Name** | _[Your Name]_ |
| **Roll Number / ID** | _[Your Roll Number]_ |
| **Supervisor / Guide** | _[Supervisor Name]_ |
| **Department / Institution** | _[Department of Data Science, College / University Name]_ |
| **Academic Year** | 2026 |

---

## Abstract

Over-the-top (OTT) streaming platforms generate vast, rapidly evolving catalogues of movies and television shows, creating decision challenges for both content creators deciding what to greenlight and viewers deciding what to watch. This project presents **OTT Content Trends and Prediction Dashboard**, an end-to-end data science pipeline and interactive Streamlit web application built on a merged catalogue of **14,882 titles** across Netflix, Amazon Prime Video, Hulu, and Disney+ enriched with official IMDb ratings.

The system integrates four core components: (1) an automated data cleaning and IMDb entity-matching pipeline (`src/clean_merge.py`) covering **12,569 rated titles** (84.5% rating coverage); (2) exploratory data analysis quantifying catalogue size, movies-versus-TV composition, genre mix, temporal growth, and rating distributions; (3) machine learning models (Random Forest and XGBoost) predicting both the probability of a **7.0+ IMDb rating** (classification) and the **point rating with 10–90% uncertainty intervals** (regression), extended with **TF-IDF text features** fitted exclusively on training descriptions to support story-based pitch evaluation; and (4) **Prophet time-series forecasts** of monthly Netflix title additions and yearly platform release counts, alongside a **TF-IDF cosine-similarity recommender** and a **mood-based discovery module**.

On a stratified 80/20 test split (majority-class baseline accuracy **61.9%**), the structured-feature Random Forest classifier achieves **75.4% accuracy, 0.670 F1, and 0.834 ROC-AUC** (XGBoost: **75.6% accuracy, 0.672 F1, 0.830 ROC-AUC**). The multimodal Pitch Predictor (v2, 241 features combining 41 structured and 200 TF-IDF text features) achieves **76.2% accuracy and 0.830 ROC-AUC** with XGBoost classification, and **0.742 MAE / 0.395 R²** with Random Forest regression (**63.9%** actual coverage for the 10–90% tree-quantile interval). Backtesting Prophet against a naive 12-month trailing average shows that forecasting monthly platform additions after 2020 is challenging due to pandemic-era volatility—only *TV Dramas* beats the naive baseline (MAE **4.77** vs **5.75**). All insights, forecasts, predictions, and live TMDB metadata are delivered through a multi-page dark-themed Streamlit dashboard (`app.py`).

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Objectives and Scope](#2-objectives-and-scope)
3. [Datasets and Data Engineering](#3-datasets-and-data-engineering)
4. [System Architecture and Tech Stack](#4-system-architecture-and-tech-stack)
5. [Exploratory Data Analysis (EDA)](#5-exploratory-data-analysis-eda)
6. [Predictive Modeling and Pitch Predictor](#6-predictive-modeling-and-pitch-predictor)
7. [Time-Series Forecasting](#7-time-series-forecasting)
8. [Recommendation and Mood-Based Discovery](#8-recommendation-and-mood-based-discovery)
9. [Interactive Streamlit Dashboard](#9-interactive-streamlit-dashboard)
10. [Key Findings and Discussion](#10-key-findings-and-discussion)
11. [Limitations and Technical Audit](#11-limitations-and-technical-audit)
12. [Future Work](#12-future-work)
13. [Conclusion](#13-conclusion)
14. [Appendix: Project Structure and Reproducibility](#14-appendix-project-structure-and-reproducibility)

---

## 1. Introduction

The global shift from linear television to subscription-based OTT streaming has transformed media production and consumption. Major platforms compete on catalogue breadth, original programming, genre positioning, and audience reception. While platforms publish selective performance highlights, aggregated cross-platform catalogues combined with public rating databases (such as IMDb and TMDB) allow data-driven examination of what types of titles achieve strong critical/audience reception and how platform libraries evolve over time.

At the early concept stage, producers and analysts often evaluate a title pitch using only limited metadata—its format (movie or series), intended runtime, target genre mix, age rating, platform, release window, and a brief 2–3 line logline. This project addresses that workflow directly by combining **historical OTT catalogue analytics**, **predictive rating modeling with uncertainty estimates**, **genre/platform trend forecasting**, and **content-based similarity lookup** inside a single interactive dashboard.

---

## 2. Objectives and Scope

### Primary Objectives
1. **Unify multi-platform OTT catalogues**: Clean, deduplicate, and merge movie and TV show availability across Netflix, Hulu, Prime Video, and Disney+ and link them accurately to IMDb ratings, votes, runtimes, and genres.
2. **Analyse platform and genre patterns**: Quantify catalogue size, movies-versus-TV ratios, genre concentration, release-decade skew, and rating distributions across platforms and genres.
3. **Predict audience reception (7.0+ threshold and exact score)**: Train and compare Random Forest and XGBoost models for both binary classification (≥7.0 IMDb rating) and continuous regression (0–10 IMDb rating), incorporating story text via TF-IDF while preventing data leakage.
4. **Provide interpretable, actionable predictions**: Present point estimates, uncertainty intervals, verdict bands, feature-importance explanations, and comparable existing titles alongside their real IMDb ratings.
5. **Forecast content-addition trends**: Fit Prophet time-series models to Netflix's monthly additions overall and across top genres, evaluating forecast error honestly against a naive baseline.
6. **Build a content-based recommender and mood engine**: Enable similarity lookup and mood-driven discovery across the Netflix catalogue using TF-IDF vectorization and cosine similarity.
7. **Deliver an interactive web application**: Expose all capabilities through a cohesive Streamlit dashboard enriched with live TMDB metadata and poster previews.

### Scope Boundaries
- Platform availability represents a **2020–2021 snapshot** of Netflix, Hulu, Prime Video, and Disney+.
- Predictions estimate *statistical expectation* from catalogue metadata and brief synopsis text; they do not evaluate script quality, acting, directing craft, budget, or marketing spend.
- Netflix monthly addition forecasts cover `2016-01` to `2021-08` actuals (projected 36 months ahead to `2024-08`). Yearly platform release forecasts (`2000–2020`) are flagged as experimental.

---

## 3. Datasets and Data Engineering

### 3.1 Raw Data Sources (`data/raw/`)

| File | Size | Rows | Columns | Purpose |
| :--- | ---: | ---: | ---: | :--- |
| `MoviesOnStreamingPlatforms_updated.csv.csv` | 0.51 MB | 9,515 | 11 | Movie availability flags, year, age, Rotten Tomatoes |
| `tv_shows.csv` | 0.31 MB | 5,368 | 12 | TV show availability flags, year, age, IMDb, Rotten Tomatoes |
| `netflix_titles.csv.csv` | 3.41 MB | 8,807 | 12 | Netflix catalogue (6,131 Movies, 2,676 TV Shows), `date_added`, `listed_in`, `description` |
| `title.basics.tsv.gz` | 229.19 MB | Chunked | 7 used | Official IMDb title metadata (`movie`, `tvMovie`, `tvSeries`, `tvMiniSeries`) |
| `title.ratings.tsv.gz` | 8.72 MB | — | 3 | Official IMDb `averageRating` and `numVotes` |

### 3.2 Cleaning, Normalization, and IMDb Matching (`src/clean_merge.py`)

Because platform CSVs lack consistent identifiers and the movies CSV omits IMDb scores, genres, and runtimes, `src/clean_merge.py` performs a multi-step reconciliation pipeline:

1. **Chunked IMDb ingestion**: `title.basics.tsv.gz` is read in chunks of `500,000` rows, filtered to `{movie, tvMovie, tvSeries, tvMiniSeries}`, and inner-joined with `title.ratings.tsv.gz` on `tconst`.
2. **Title-key normalization (`make_key`)**: Titles are Unicode-normalized (`NFKD`), ASCII-folded, lowercased, and stripped of all non-alphanumeric characters (e.g., `"The Office (US)!"` → `"theofficeus"`). Both `primaryTitle` and `originalTitle` are indexed for IMDb matching.
3. **Numeric parsing (`to_number`)**: Strings such as `"8.8/10"` or `"98/100"` are parsed via regex into numeric values for `imdb_orig` and `rotten_tomatoes`.
4. **Deduplication**: Movies (9,515) and TV Shows (5,368) total 14,883 raw rows. Grouping by `(title_key, year, type)` merges **1 duplicate** and takes the logical OR (`max`) of platform flags, producing **14,882 unique titles**.
5. **Entity matching (`attach_imdb`)**:
   - Exact match on `title_key` and identical media kind (`is_tv == imdb_is_tv`).
   - Release-year tolerance: **±1 year** for Movies and **±15 years** for TV Shows (to handle multi-year runs and region-specific release metadata).
   - Tie-breaking: smallest absolute year difference first, then highest `numVotes`.
6. **Coalescing & target construction**:
   - `imdb_rating` uses `imdb_orig` first (available for TV shows), falling back to IMDb file ratings (`imdb_rating_file`).
   - `genres` and `runtime` fall back to IMDb values when absent from source CSVs.
   - Binary target `high_rating` is defined as `1` if `imdb_rating >= 7.0`, `0` if `< 7.0`, and `NaN` when unrated.

### 3.3 Cleaned Dataset Profile (`data/clean/platform_clean.csv`)

The resulting table contains **14,882 rows × 19 columns**, spanning release years **1904 to 2021** (**9,515 Movies [63.9%]** and **5,367 TV Shows [36.1%]**).

| Column | Non-Null Count | Coverage (%) | Notes |
| :--- | ---: | ---: | :--- |
| `title`, `year`, `type`, platform flags | 14,882 | 100.0% | Core identifiers and binary availability |
| `rotten_tomatoes` | 14,875 | 100.0% | Cleaned numeric score (not yet used in ML models) |
| `imdb_rating` / `high_rating` | 12,569 | 84.5% | Target variable for classification & regression |
| `imdb_id` / `imdb_votes` | 12,260 | 82.4% | Used for TMDB poster lookup (`/find/{imdb_id}`) |
| `genres` | 12,230 | 82.2% | 28 unique IMDb-style genre labels |
| `runtime` | 11,414 | 76.7% | Median-imputed per media type during modeling |
| `age` | 8,579 | 57.6% | Missing values mapped to `"Unknown"` (6,303 titles) |
| `country` | 0 | 0.0% | Not present in raw movie/TV source CSVs |
| `language` | 0 | 0.0% | Not present in raw movie/TV source CSVs |

**Cross-platform overlap**: 14,258 titles (95.8%) appear on exactly 1 platform; 581 (3.9%) on 2 platforms; 41 (0.3%) on 3 platforms; and only 2 titles appear on all 4 platforms.

---

## 4. System Architecture and Tech Stack

### 4.1 Pipeline Architecture

```mermaid
flowchart LR
    A["Raw Data<br/>(Movies CSV, TV CSV,<br/>Netflix CSV, IMDb TSVs)"] --> B["clean_merge.py<br/>Clean, Deduplicate &<br/>Match IMDb"]
    B --> C["platform_clean.csv<br/>(14,882 titles)"]
    C --> D["eda_platforms.py<br/>12 Static Figures"]
    C --> E["train_models.py<br/>v1 Structured ML<br/>(RF & XGBoost)"]
    C --> F["train_pitch_v2.py<br/>v2 Pitch Predictor<br/>(Structured + TF-IDF)"]
    A --> F
    A --> G["forecast.py<br/>Prophet Time-Series<br/>(Overall, Genres, Platforms)"]
    C --> G
    A --> H["recommender.py<br/>TF-IDF Cosine Similarity<br/>& mood.py"]
    E & F & G & H --> I["app.py (Streamlit)<br/>Interactive Dashboard"]
    J["TMDB REST API<br/>(tmdb_enrich.py)"] --> I
```

### 4.2 Technology Stack

| Layer | Libraries / Tools |
| :--- | :--- |
| **Data Processing** | `pandas`, `numpy`, `unicodedata`, `re` |
| **Machine Learning & NLP** | `scikit-learn` (Random Forest, TF-IDF, train/test split, metrics), `xgboost`, `joblib` |
| **Time-Series Forecasting** | `prophet` (`cmdstanpy` backend) |
| **Visualization** | `matplotlib`, `seaborn` (static report figures), `plotly` (interactive dashboard charts) |
| **Web App & API** | `streamlit`, `requests`, `concurrent.futures.ThreadPoolExecutor`, TMDB API v3 |
| **Configuration & Quality** | `python-dotenv`, `tomllib`, `rapidfuzz`, `pytest` |

---

## 5. Exploratory Data Analysis (EDA)

All 12 publication-ready static figures were generated by `src/eda_platforms.py`, `src/train_models.py`, and `src/forecast.py` and stored in `figures/`.

### 5.1 Platform Catalogue Size and Format Split

| Platform | Total Titles | Movies (%) | TV Shows (%) | Rated Titles | Mean IMDb | Median IMDb | Std Dev | Share ≥ 7.0 (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Prime Video** | 5,944 | 4,113 (69.2%) | 1,831 (30.8%) | 4,945 | 6.250 | 6.30 | 1.300 | 32.2% |
| **Netflix** | 5,666 | 3,695 (65.2%) | 1,971 (34.8%) | 4,859 | 6.566 | 6.70 | 1.174 | 40.4% |
| **Hulu** | 2,668 | 1,047 (39.2%) | 1,621 (60.8%) | 2,461 | **6.737** | **6.90** | 1.224 | **49.6%** |
| **Disney+** | 1,273 | 922 (72.4%) | 351 (27.6%) | 938 | 6.628 | 6.60 | **1.011** | 38.6% |

- **Prime Video** holds the largest overall library (5,944 titles), closely followed by **Netflix** (5,666).
- **Hulu** is the only TV-heavy platform (**60.8% TV Shows**), whereas Disney+ (72.4%), Prime Video (69.2%), and Netflix (65.2%) are predominantly movie catalogues.

![Number of titles per platform](../figures/01_titles_per_platform.png)

![Movies vs TV shows by platform](../figures/02_movies_vs_tv.png)

### 5.2 Genre Distribution and Platform Positioning

Across the **28 unique genres** present in `platform_clean.csv`, the top 12 genres overall are led by **Drama (5,621)**, **Comedy (3,900)**, **Action (2,061)**, **Adventure (1,765)**, **Crime (1,683)**, **Documentary (1,601)**, and **Romance (1,534)**, followed by Animation (1,357), Thriller (1,182), Family (1,146), Mystery (900), and Horror (831).

![Top 12 genres across all platforms](../figures/03_top_genres.png)

The platform-by-genre heatmap reveals distinct editorial identities:
- **Netflix** and **Prime Video** lean heavily into **Drama** (22.1% and 22.0% of genre tags) and **Comedy** (14.5% and 12.4%).
- **Disney+** differentiates sharply through **Adventure** (17.7%), **Comedy** (17.7%), **Animation** (10.5%), and **Documentary** (7.2%), with negligible Crime (0.7%) and Romance (0.7%).
- **Hulu** balances Drama (17.7%), Comedy (14.6%), Action (7.9%), and Animation (7.2%).

![Genre mix by platform](../figures/04_genre_mix_by_platform.png)

### 5.3 Release Decade Distribution

The combined catalogue is heavily skewed toward modern content: **8,931 titles (60.0%)** were released in the **2010s**, **1,953 (13.1%)** in the **2000s**, and **1,902 (12.8%)** in just the first two years of the **2020s (2020–2021)**. Earlier decades hold far fewer titles (1990s: 723; 1980s: 405; 1970s: 257; 1960s: 148; 1950s: 199; before 1950: 364).

![Titles by release decade](../figures/05_titles_by_decade.png)

### 5.4 Age Ratings

Among all 14,882 titles, **6,303 (42.4%)** have an `"Unknown"` age rating. Of the remaining labelled titles, **18+** is the largest group (3,130), followed by **7+** (1,921), **16+** (1,271), **all** (1,250), and **13+** (1,007).

### 5.5 IMDb Rating Distribution and High-Rating Drivers

Across **12,569 rated titles**, IMDb ratings follow a left-skewed distribution with **mean = 6.462**, **median = 6.60**, **std = 1.235**, **IQR = 5.7–7.4**, and range **1.1–9.6**. Exactly **4,790 titles (38.1%)** are rated **7.0 or higher**, versus **7,779 (61.9%)** below 7.0.

![IMDb rating distribution](../figures/06_rating_distribution.png)

Three strong structural effects explain rating variation:
1. **Format gap (Movies vs TV Shows)**: TV Shows average **7.080** (median 7.30, **62.1% rated 7.0+** across 4,735 rated titles), whereas Movies average **6.089** (median 6.20, **23.6% rated 7.0+** across 7,834 rated titles).
2. **Platform effect**: Hulu achieves the highest mean rating (**6.737**, 49.6% ≥7.0)—largely driven by its 60.8% TV Show mix—followed by Disney+ (**6.628**, lowest variance at std 1.011), Netflix (**6.566**), and Prime Video (**6.250**, 32.2% ≥7.0).
3. **Genre effect** (genres with ≥200 rated titles):
   - *Highest 7.0+ share*: **Documentary (64.7%)**, **History (63.7%)**, **Biography (57.8%)**, **Animation (50.2%)**, **Sport (47.0%)**, **Reality-TV (44.3%)**.
   - *Lowest 7.0+ share*: **Horror (12.9%)**, **Thriller (21.1%)**, **Sci-Fi (24.1%)**, **Family (27.9%)**, **Romance (30.3%)**.

![Average IMDb rating by platform](../figures/07_avg_rating_by_platform.png)

![Share of titles rated 7.0+ by genre](../figures/08_high_rating_by_genre.png)

---

## 6. Predictive Modeling and Pitch Predictor

### 6.1 Experimental Setup and Leakage Prevention

- **Dataset**: 12,569 titles with non-null `imdb_rating` and `year`.
- **Split**: Stratified 80/20 train/test split (`random_state=42`, stratified on `high_rating`).
- **Imputation**: Missing `runtime` values are imputed with the media-type median (Movie/TV Show); missing `age` values become `"Unknown"`.
- **Baseline**: Always predicting the majority class (`<7.0`) yields **61.9% accuracy**.
- **Hyperparameters**:
  - **Random Forest**: `n_estimators=300`, `min_samples_leaf=3`, `random_state=42`.
  - **XGBoost**: `n_estimators=300`, `max_depth=5`, `learning_rate=0.08`, `subsample=0.9`, `colsample_bytree=0.9`, `random_state=42` (`eval_metric="logloss"` for classifiers).
- **Leakage control (v2)**: The `TfidfVectorizer` (`stop_words="english"`, `ngram_range=(1, 2)`, `min_df=2`, `max_features=200`) is fitted **exclusively on the training split descriptions** before transforming train and test sets separately.

### 6.2 Model Comparison: v1 (Structured Features) vs v2 (Pitch Predictor with TF-IDF)

**v1 (`src/train_models.py`)** uses **38 structured features**: `year`, `runtime`, `is_tv`, 4 platform flags, top 25 multi-hot genres, and 6 one-hot age ratings.

**v2 (`src/train_pitch_v2.py`)** expands to **241 features**: **41 structured features** (adding `decade`, `is_recent` [`year >= 2015`], and `platform_count`) plus **200 TF-IDF text features**. Netflix descriptions matched **3,691 / 12,569 (29.4%)** rated titles.

#### Classification Results (Predicting IMDb Rating ≥ 7.0)

| Version | Model | Features | Accuracy | F1 Score | ROC-AUC | vs Baseline (+pp) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Baseline | Majority class (`<7.0`) | — | 0.619 | — | 0.500 | — |
| **v1** | **Random Forest** (`best_model.joblib`) | 38 | 0.754 | 0.670 | **0.834** | +13.5 pp |
| **v1** | XGBoost | 38 | 0.756 | **0.672** | 0.830 | +13.7 pp |
| **v2** | Random Forest | 241 | 0.744 | — | 0.825 | +12.5 pp |
| **v2** | **XGBoost** | 241 | **0.762** | — | 0.830 | **+14.3 pp** |

#### Regression Results (Predicting Continuous IMDb Rating, 0–10)

| Version | Model | Features | MAE | R² | 10–90% Coverage | Avg Interval Width |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **v2** | **Random Forest** | 241 | **0.742** | **0.395** | 0.639 (63.9%) | 1.679 rating pts |
| **v2** | XGBoost | 241 | 0.750 | 0.387 | N/A | N/A |

*Observation on v1 vs v2*: Adding 200 TF-IDF text columns improves XGBoost classification accuracy slightly (**0.756 → 0.762**), while Random Forest ROC-AUC dips slightly (**0.834 → 0.825**). Because **70.6%** of rated titles lack a matched Netflix description (non-Netflix titles receive empty strings), dense random-forest splitting over 200 sparse text columns slightly dilutes pure tabular splits.

### 6.3 Feature Importance and Interpretability

In the **v1 Random Forest**, the strongest predictors match the EDA findings directly: `runtime` (**0.285**), `is_tv` (**0.160**), `year` (**0.121**), `genre_Documentary` (**0.081**), `genre_Drama` (**0.027**), `age_16+` (**0.022**), `genre_Comedy` (**0.018**), `genre_Biography` (**0.018**), `Hulu` (**0.017**), and `Prime_Video` (**0.017**).

![Top 15 features: Random Forest v1](../figures/09_feature_importance.png)

In the **v2 Random Forest models**:
- **Classifier**: `runtime` (0.226), `is_tv` (0.180), `genre_Documentary` (0.075), `year` (0.048), `age_16+` (0.026), `decade` (0.023), `genre_Horror` (0.021), `genre_Drama` (0.020). Collectively, the **200 TF-IDF text features contribute 13.9%** of total feature importance.
- **Regressor**: `runtime` (0.203), `is_tv` (0.202), `year` (0.131), `genre_Documentary` (0.068), `genre_Drama` (0.028), `genre_Horror` (0.021), `genre_Animation` (0.021), `age_Unknown` (0.021). Collectively, text features contribute **5.7%** of total regressor importance.

### 6.4 Uncertainty Quantification and Verdict Logic (`src/pitch_infer.py`)

For Random Forest regression, `predict_with_interval()` gathers predictions from all 300 individual decision trees and extracts the **10th and 90th percentiles** as a prediction interval (`rating_lo`, `rating_hi`). On the test set, this interval averages **1.679 IMDb points** wide and captures **63.9%** of actual ratings (below the nominal 80% target—see Section 11).

In the Pitch Predictor UI, probabilities map to three clear verdicts:
- **Likely 7.0+**: `prob_7plus >= 0.60`
- **Uncertain**: `0.40 <= prob_7plus < 0.60`
- **Unlikely 7.0+**: `prob_7plus < 0.40`

---

## 7. Time-Series Forecasting

`src/forecast.py` uses Facebook/Meta **Prophet** (`yearly_seasonality=True`, `interval_width=0.8`, `changepoint_prior_scale=0.1`) to forecast monthly Netflix title additions from `2016-01` through `2021-08` (**68 months**, dropping incomplete September 2021) over a **36-month horizon** (`2021-09` to `2024-08`). Each monthly series is evaluated via a **12-month holdout backtest** against a naive forecast equal to the trailing 12-month mean.

For the overall Netflix monthly series, actual additions averaged **124.6 titles/month** (min 13, max 257 in July 2021). The trailing 12-month actual mean was **164.4 titles/month**, compared with Prophet's first-year forecast mean of **184.1** (+12.0%, *Growing*) and final-year forecast mean of **199.1**.

![Netflix titles added per month: forecast](../figures/10_forecast_overall.png)

### 7.1 Forecast Summary and Backtest Results (`data/clean/forecast_summary.csv`)

| Series | Trend Label | Change (%) | Prophet MAE | Naive MAE | Beats Naive? |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **All titles (Netflix)** | Growing | +12.0% | 46.53 | 30.08 | No |
| **International Movies** | Growing | +12.7% | 20.07 | 12.75 | No |
| **Dramas** | Growing | +17.7% | 18.27 | 8.44 | No |
| **Comedies** | Growing | +25.5% | 15.82 | 7.78 | No |
| **International TV Shows** | Growing | +19.8% | 10.91 | 8.32 | No |
| **Documentaries** | Stable | +7.9% | 5.44 | 3.11 | No |
| **Action & Adventure** | Growing | +34.2% | 9.26 | 6.42 | No |
| **TV Dramas** | Growing | +16.5% | **4.77** | 5.75 | **Yes** |
| **Independent Movies** | Stable | −4.9% | 7.12 | 4.64 | No |
| *Platform: Netflix (yearly)* | Declining | −12.8% | — | — | Experimental |
| *Platform: Hulu (yearly)* | Stable | +7.6% | — | — | Experimental |
| *Platform: Prime Video (yearly)* | Growing | +37.9% | — | — | Experimental |
| *Platform: Disney+ (yearly)* | Declining | −12.9% | — | — | Experimental |

*Interpretation*: **7 of 8 genre series** and the overall monthly series show higher backtest MAE with Prophet than with the simple 12-month trailing average; **only TV Dramas** outperforms the naive baseline (**4.77 vs 5.75**). Monthly Netflix ingestion exhibited sharp seasonality and pandemic-era dips/rebounds during 2020–2021 (seen clearly in the holdout window), causing additive trend extrapolation to overshoot. In contrast, the experimental yearly platform release counts (`2000–2020`, projected 3 years to `2023`) reflect the pre-2020 catalogue surge and sharp 2020 production slowdown (especially Prime Video's 2017 peak).

![Netflix genre addition forecasts](../figures/11_forecast_genres.png)

![Experimental yearly platform release forecasts](../figures/12_forecast_platforms.png)

---

## 8. Recommendation and Mood-Based Discovery

### 8.1 Content-Based Recommender (`src/recommender.py`)

A TF-IDF similarity index is built over **8,807 deduplicated Netflix titles**:
- Each title document concatenates its normalized genre tokens **twice** (giving genres higher weight than synopsis wording) plus its `description`.
- Vectorizer settings: `stop_words="english"`, `ngram_range=(1, 2)`, `min_df=2`, `max_features=30000`.
- Similarity is computed via exact cosine similarity (`sklearn.metrics.pairwise.linear_kernel` over L2-normalized TF-IDF vectors).
- Fuzzy title lookup (`difflib.get_close_matches`, `cutoff=0.6`) handles minor typos.
- Optional `type_filter` restricts results to `Movie` or `TV Show`.
- Built-in evaluation (`genre_overlap_score`) computes mean **Jaccard genre overlap** across top-5 recommendations on a random sample of 300 titles.

Inside the **Pitch Predictor**, the same recommender bundle serves two purposes:
1. **Automatic genre detection (`infer_genres`)**: Projects a user's 2–3 line story onto the Netflix TF-IDF matrix, retrieves the 15 closest titles, and aggregates similarity-weighted genre votes mapped to IMDb-style model genres.
2. **Comparable-title benchmarking**: Returns the 5 most similar existing Netflix titles along with their actual IMDb ratings, mean rating, and 7.0+ share.

### 8.2 Mood-Based Discovery (`src/mood.py`)

A standalone module maps **10 moods**—`happy`, `sad`, `scared`, `romantic`, `excited`, `relaxed`, `curious`, `adventurous`, `angry`, and `family`—via curated emojis, synonym keywords, genre filters, and semantic query expansions combined with TF-IDF ranking and optional randomized pooling for variety. The module is implemented and CLI-tested (`__main__`), ready to be integrated as a dedicated page in `app.py`.

---

## 9. Interactive Streamlit Dashboard

`app.py` (1,100 lines) presents a cohesive, dark-themed UI styled with Netflix-inspired red (`#E50914`), charcoal surfaces (`#1A1D26`), sticky top navigation pills, and Plotly dark templates.

### Active Pages

| Page | Key Features |
| :--- | :--- |
| **Pitch Predictor** *(default)* | Three tabs (**From Story**, **Manual Inputs**, **Live TMDB Lookup**) plus **Compare Two Pitches** side-by-side; displays predicted IMDb rating, 10–90% uncertainty interval, 7.0+ probability, verdict badge, top active Random Forest feature explanations, and 5 comparable titles with real IMDb ratings. |
| **Overview** | KPI cards (Total titles, Movies, TV shows, Platforms), horizontal bar chart of top 12 genres, Movies vs TV donut chart, and titles-per-platform bar chart. |
| **Trends** | Interactive **Forecasts** tab with series dropdown, year-range slider, uncertainty band shading, and full summary table expander; **Platform Comparison** tab with average IMDb rating bars and genre-mix heatmap. |
| **Browse** | Multi-filter catalogue explorer (title search, type, genre, platform, IMDb rating slider), paginated at 40 titles/page, concurrent TMDB poster fetching (`ThreadPoolExecutor(max_workers=8)`), and a modal **Title Details** dialog (`@st.dialog`) showing tagline, ratings, runtime, synopsis, director/creator, cast, and similar titles. |

### TMDB API Integration
API keys are loaded safely from `.streamlit/secrets.toml` (git-ignored) or the `TMDB_API_KEY` environment variable via `tmdb_key()`, with 1-hour to 24-hour Streamlit response caching (`@st.cache_data`) for poster lookups, credits, and `src/tmdb_enrich.py` metadata (keywords, production companies, networks, YouTube trailers, budget, revenue).

---

## 10. Key Findings and Discussion

1. **Format (`is_tv`) and runtime dominate rating predictions**: TV series enjoy a massive **+1.00 IMDb point** mean advantage over movies (7.080 vs 6.089) and nearly triple the chance of scoring 7.0+ (**62.1% vs 23.6%**). Consequently, platform rating averages mirror format mix—Hulu ranks highest (6.737) largely because 60.8% of its catalogue is TV.
2. **Genre strongly separates reception tiers**: Non-fiction and biographical formats (Documentary 64.7%, History 63.7%, Biography 57.8%) outperform Horror (12.9%) and Thriller (21.1%) by 35–52 percentage points on the 7.0+ threshold.
3. **Structured metadata already captures substantial signal**: Using only 38 basic catalogue features, Random Forest reaches **0.834 ROC-AUC** (+13.5 percentage points above the majority-class baseline).
4. **Synopsis text adds meaningful signal where available**: Even though only 29.4% of rated titles have matched descriptions, TF-IDF features absorb **13.9%** of v2 Random Forest classifier importance and nudge XGBoost accuracy up to **76.2%**.
5. **Statistical forecasting must be benchmarked honestly**: Simple Prophet defaults fail to beat a 12-month trailing average on 7 of 8 Netflix genre series because sudden pandemic-era catalogue fluctuations violate smooth trend assumptions.

---

## 11. Limitations and Technical Audit

### Recent Pitch Predictor Upgrade (Implemented)
1. **Unified inference pipeline (`src/pitch_infer.py`)**: All entry points (Story, Manual, Live TMDB, and Side-by-Side Comparison) now route through `predict_pitch_full()` with input validation, future-year clamping (`> 2021`), runtime/format sanity warnings, and platform-agnostic handling.
2. **Smart model routing**: Story inputs (`>= 5` words) use the **v2 (Story + Metadata)** models; metadata-only inputs route classification to **v1** (higher ROC-AUC `0.834`, zero missing-text bias).
3. **Calibrated 80% intervals & agreement check**: Added empirical 80th-percentile residual half-widths (`±1.173` RF, `±1.189` XGBoost; Brier scores `0.168` RF, `0.162` XGBoost) plus dual-model agreement monitoring (*High / Moderate / Low*).
4. **Directional local explanations & What-If levers**: Replaced global RF importances with counterfactual ablations on the selected model, surfaced readable TF-IDF matched keywords, and generated actionable What-If suggestions.
5. **UI bug fixes & caching (`app.py`)**: Removed the early `return` in `with tab_story:`, cached models/recommender via `@st.cache_resource`, made Pitch A vs B comparison stateful via `st.session_state`, added same-format hybrid comparable-title benchmarking, and added unit tests in `tests/test_pitch_logic.py`.

### Remaining Limitations
1. **Description sparsity in Pitch Predictor v2**: Only **3,691 / 12,569 (29.4%)** of rated titles have Netflix descriptions; Hulu, Prime Video, and Disney+ exclusives train with empty text `""`.
2. **Unpinned dependencies and pickle compatibility**: `requirements.txt` does not pin library versions. Loading saved artifacts across Python 3.12 (`sklearn 1.9.0`) and Python 3.13 (`sklearn 1.9.1`, `pandas 3.0.3`) triggers version warnings and breaks `recommender.joblib` unpickling on older pandas.
3. **Unused available columns & empty columns**: `country` and `language` are 100% null in `platform_clean.csv` because raw source CSVs omit them, while `rotten_tomatoes` (100% populated) and `imdb_votes` (82.4% populated) are cleaned but not yet used in modeling.
4. **Temporal snapshot**: The OTT catalogue ends in **2021** (no 2022–2026 platform additions), and `src/inspect_data.py` looks for single `.csv` filenames whereas `data/raw/` holds `.csv.csv` double extensions.

---

## 12. Future Work

- **Fix UI control flow**: Replace the early `return` inside `with tab_story:` in `app.py` with an `if st.button(...):` block so Manual, TMDB, and Comparison views remain immediately accessible.
- **Wire up Mood-Based Discovery**: Add `page_mood` (using `src/mood.py`) to the top navigation bar with TMDB poster cards.
- **Enrich text descriptions across all platforms**: Pull plot overviews via TMDB for Hulu, Prime Video, and Disney+ titles to eliminate the 70.6% missing-text gap, then replace TF-IDF with compact sentence embeddings (e.g., `all-MiniLM-L6-v2`).
- **Calibrate uncertainty & probabilities**: Apply split conformal prediction to guarantee true 80% interval coverage and isotonic/Platt scaling for calibrated 7.0+ probabilities.
- **Exploit unused features & address overfitting**: Add `imdb_votes` (for Bayesian weighted ratings / confidence filtering) and `rotten_tomatoes` (as an auxiliary benchmark), tune Prophet changepoints / SARIMA baselines with cross-validation, and refresh the dataset with post-2021 catalogue snapshots.
- **Production hygiene**: Pin exact versions in `requirements.txt`, serialize recommender matrices as portable `.npz`/Parquet instead of pandas pickle objects, and add `pytest` unit tests for `make_key`, `build_row`, `predict_pitch`, and `recommend`.

---

## 13. Conclusion

The **OTT Content Trends and Prediction Dashboard** successfully delivers an end-to-end data science workflow—from raw multi-source ingestion and entity matching to EDA, interpretable machine learning, time-series forecasting, content-based recommendation, and a polished interactive web application. It demonstrates both solid predictive performance (**0.834 ROC-AUC** structured; **76.2% accuracy** with text features; **0.742 MAE** rating regression) and rigorous scientific honesty by benchmarking forecasts against naive baselines, quantifying interval coverage, and auditing code/data constraints.

---

## 14. Appendix: Project Structure and Reproducibility

### Repository Layout
```text
OTT_Project/
├── app.py                              # Multi-page Streamlit dashboard
├── requirements.txt                    # Python dependencies
├── README.md                           # Project overview & setup guide
├── .env.example                        # Template for TMDB_API_KEY
├── data/
│   ├── raw/                            # Source CSVs & IMDb TSV.gz files
│   └── clean/
│       ├── platform_clean.csv          # Merged 14,882-title catalogue
│       ├── forecasts.csv               # Prophet forecast series
│       └── forecast_summary.csv        # Trend & backtest MAE summary
├── figures/                            # 12 EDA, feature importance & forecast PNGs
├── models/                             # Saved RF, XGBoost, TF-IDF & recommender artifacts
│   ├── model_comparison.csv            # v1 classifier benchmark
│   ├── pitch_clf_comparison.csv        # v2 classifier benchmark
│   └── pitch_reg_comparison.csv        # v2 regressor benchmark
├── reports/
│   └── OTT_Project_Report.md           # This report
└── src/
    ├── clean_merge.py                  # Data cleaning & IMDb matching pipeline
    ├── eda_platforms.py                # Generates figures 01–08
    ├── train_models.py                 # Trains v1 RF/XGBoost + figure 09
    ├── train_pitch_v2.py               # Trains v2 Pitch Predictor (TF-IDF + structured)
    ├── pitch_infer.py                  # Inference + 10–90% quantile intervals
    ├── forecast.py                     # Prophet forecasts + figures 10–12
    ├── recommender.py                  # TF-IDF cosine-similarity recommender
    ├── mood.py                         # Mood-to-genre & TF-IDF discovery engine
    ├── tmdb_enrich.py                  # TMDB REST API enrichment helpers
    ├── check_clean.py                  # Quick verification script for clean CSV
    └── inspect_data.py                 # Raw schema inspection script
```

### Trained Model Artifacts (`models/`)

| Artifact | Size | Description |
| :--- | ---: | :--- |
| `random_forest.joblib` / `best_model.joblib` | 34.60 MB | v1 Random Forest classifier (38 features, ROC-AUC 0.834) |
| `xgboost.joblib` | 0.70 MB | v1 XGBoost classifier (38 features, ROC-AUC 0.830) |
| `feature_columns.joblib` | 547 B | Ordered v1 feature schema (38 columns) |
| `pitch_reg_rf.joblib` | 74.85 MB | v2 Random Forest regressor (241 features, MAE 0.742) |
| `pitch_reg_xgb.joblib` | 0.61 MB | v2 XGBoost regressor (241 features, MAE 0.750) |
| `pitch_clf_rf.joblib` | 18.61 MB | v2 Random Forest classifier (241 features, AUC 0.825) |
| `pitch_clf_xgb.joblib` | 0.51 MB | v2 XGBoost classifier (241 features, Acc 0.762, AUC 0.830) |
| `pitch_tfidf.joblib` | 8.03 KB | Fitted TF-IDF vectorizer (200 features, train split only) |
| `pitch_feature_columns.joblib` | 2.68 KB | Ordered v2 feature schema (241 columns) |
| `recommender.joblib` | 4.74 MB | Netflix TF-IDF recommender bundle (8,807 titles) |

### Reproduction Commands
```bash
pip install -r requirements.txt
python src/clean_merge.py
python src/eda_platforms.py
python src/train_models.py
python src/train_pitch_v2.py
python src/forecast.py
python src/recommender.py
streamlit run app.py
```

*Note: Configure `TMDB_API_KEY` in `.streamlit/secrets.toml` to enable poster loading and live TMDB lookups inside the dashboard.*
