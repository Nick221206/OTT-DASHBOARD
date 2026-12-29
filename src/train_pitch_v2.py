import numpy as np
import pandas as pd
import joblib
import re
import unicodedata
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score, accuracy_score
from xgboost import XGBRegressor, XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
RAW = ROOT / "data" / "raw"
FIG = ROOT / "figures"
MODELS.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)


def make_key(s):
    """'The Office (US)!' -> 'theofficeus' : used to match titles across files."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


df = pd.read_csv(ROOT / "data" / "clean" / "platform_clean.csv")
df = df.dropna(subset=["imdb_rating", "year"]).copy()

# ---------- attach descriptions from Netflix titles (for story text) ----------
nf = pd.read_csv(RAW / "netflix_titles.csv.csv")
nf = nf.dropna(subset=["title"]).copy()
nf["title_key"] = nf["title"].map(make_key)
nf["release_year"] = pd.to_numeric(nf["release_year"], errors="coerce")

# Build a lookup: (title_key, release_year) -> description
nf_lookup = nf.set_index(["title_key", "release_year"])["description"].to_dict()

df["title_key"] = df["title"].map(make_key)
df["description"] = df.apply(
    lambda r: nf_lookup.get((r["title_key"], r["year"]), ""), axis=1
)
df["description"] = df["description"].fillna("").astype(str)
print(f"Titles with a Netflix description: {(df['description'] != '').sum():,} / {len(df):,}")

# ---------- core cleaning ----------
df["runtime"] = pd.to_numeric(df["runtime"], errors="coerce")
df["runtime"] = df["runtime"].fillna(df.groupby("type")["runtime"].transform("median"))
df["runtime"] = df["runtime"].fillna(df["runtime"].median())
df["age"] = df["age"].fillna("Unknown").astype(str)
df["is_tv"] = (df["type"] == "TV Show").astype(int)

# ---------- derived features ----------
df["decade"] = (df["year"] // 10 * 10).astype(int)
df["is_recent"] = (df["year"] >= 2015).astype(int)
df["platform_count"] = df[["Netflix", "Hulu", "Prime_Video", "Disney_Plus"]].sum(axis=1)

# ---------- genre multi-hot (top 25) ----------
gl = df["genres"].fillna("").str.split(",").apply(lambda xs: [x.strip() for x in xs if x.strip()])
top_genres = pd.Series([g for xs in gl for g in xs]).value_counts().head(25).index
G = pd.DataFrame(
    {f"genre_{g}": gl.apply(lambda xs, g=g: int(g in xs)) for g in top_genres},
    index=df.index,
)

age = pd.get_dummies(df["age"], prefix="age").astype(int)
plat = df[["Netflix", "Hulu", "Prime_Video", "Disney_Plus"]]

X = pd.concat(
    [
        df[["year", "runtime", "is_tv", "decade", "is_recent", "platform_count", "description"]],
        plat,
        G,
        age,
    ],
    axis=1,
)

y_reg = df["imdb_rating"]
y_clf = (df["imdb_rating"] >= 7.0).astype(int)

print(f"Titles with rating: {len(df):,}")
print(f"Rating range: {y_reg.min():.1f} - {y_reg.max():.1f} | mean {y_reg.mean():.1f}")
print(f"High-rating (>=7.0) share: {y_clf.mean():.1%}")
print(f"Number of features: {X.shape[1]}")

# ---------- train / test split (fit TF-IDF on train only to avoid leakage) ----------
X_train, X_test, y_train_r, y_test_r, y_train_c, y_test_c = train_test_split(
    X, y_reg, y_clf, test_size=0.2, random_state=42, stratify=y_clf
)

# ---------- TF-IDF text features (fit on train descriptions only) ----------
text_train = X_train["description"].values if "description" in X_train.columns else pd.Series([""] * len(X_train))
text_test = X_test["description"].values if "description" in X_test.columns else pd.Series([""] * len(X_test))

tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, max_features=200)
tfidf.fit(text_train)
X_train_text = tfidf.transform(text_train)
X_test_text = tfidf.transform(text_test)

# Save the vectorizer for inference
joblib.dump(tfidf, MODELS / "pitch_tfidf.joblib")

# Convert sparse text features to dense and add to X
text_cols = [f"text_{i}" for i in range(X_train_text.shape[1])]
X_train_text_df = pd.DataFrame(X_train_text.toarray(), columns=text_cols, index=X_train.index)
X_test_text_df = pd.DataFrame(X_test_text.toarray(), columns=text_cols, index=X_test.index)

X_train = pd.concat([X_train.drop(columns=["description"]), X_train_text_df], axis=1)
X_test = pd.concat([X_test.drop(columns=["description"]), X_test_text_df], axis=1)

print(f"TF-IDF text features: {X_train_text.shape[1]}")
print(f"Total features: {X_train.shape[1]}")

# ---------- regression: predict actual IMDb rating ----------
reg_models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=42
    ),
    "XGBoost": XGBRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
    ),
}

reg_rows, fitted_reg = [], {}
for name, m in reg_models.items():
    m.fit(X_train, y_train_r)
    pred = m.predict(X_test)

    # prediction interval from individual tree quantiles (RF only; XGB uses point)
    if hasattr(m, "estimators_"):
        tree_preds = np.stack([t.predict(X_test) for t in m.estimators_])
        lo = np.percentile(tree_preds, 10, axis=0)
        hi = np.percentile(tree_preds, 90, axis=0)
        coverage = np.mean((y_test_r >= lo) & (y_test_r <= hi))
        width = np.mean(hi - lo)
    else:
        coverage, width = np.nan, np.nan

    reg_rows.append(
        {
            "Model": name,
            "MAE": round(mean_absolute_error(y_test_r, pred), 3),
            "R2": round(r2_score(y_test_r, pred), 3),
            "IntervalCoverage_10_90": round(coverage, 3) if pd.notna(coverage) else None,
            "AvgIntervalWidth": round(width, 3) if pd.notna(width) else None,
        }
    )
    fitted_reg[name] = m
    print(f"[REG] {name}: MAE={mean_absolute_error(y_test_r, pred):.3f} R2={r2_score(y_test_r, pred):.3f}")

# ---------- classification: probability of 7.0+ ----------
clf_models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=42
    ),
    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=42,
    ),
}

clf_rows, fitted_clf = [], {}
for name, m in clf_models.items():
    m.fit(X_train, y_train_c)
    pred = m.predict(X_test)
    prob = m.predict_proba(X_test)[:, 1]
    clf_rows.append(
        {
            "Model": name,
            "Accuracy": round(accuracy_score(y_test_c, pred), 3),
            "ROC_AUC": round(roc_auc_score(y_test_c, prob), 3),
        }
    )
    fitted_clf[name] = m
    print(f"[CLF] {name}: Acc={accuracy_score(y_test_c, pred):.3f} ROC-AUC={roc_auc_score(y_test_c, prob):.3f}")

# ---------- save ----------
joblib.dump(fitted_reg["Random Forest"], MODELS / "pitch_reg_rf.joblib")
joblib.dump(fitted_reg["XGBoost"], MODELS / "pitch_reg_xgb.joblib")
joblib.dump(fitted_clf["Random Forest"], MODELS / "pitch_clf_rf.joblib")
joblib.dump(fitted_clf["XGBoost"], MODELS / "pitch_clf_xgb.joblib")
joblib.dump(list(X_train.columns), MODELS / "pitch_feature_columns.joblib")

pd.DataFrame(reg_rows).to_csv(MODELS / "pitch_reg_comparison.csv", index=False)
pd.DataFrame(clf_rows).to_csv(MODELS / "pitch_clf_comparison.csv", index=False)

print("\nSaved pitch v2 models to models/")
print("Files: pitch_reg_rf.joblib, pitch_reg_xgb.joblib, pitch_clf_rf.joblib, pitch_clf_xgb.joblib, pitch_feature_columns.joblib")