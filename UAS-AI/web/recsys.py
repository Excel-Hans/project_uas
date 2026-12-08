import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["danceability", "energy", "loudness", "speechiness", "acousticness", "instrumentalness",
       "liveness", "valence", "tempo", "duration_ms", "popularity"]
BIN = ["explicit", "mode"]
CAT = ["key", "time_signature", "track_genre"]
FEATURES = NUM + BIN + CAT
AUDIO_SIM = ["danceability", "energy", "loudness", "speechiness", "acousticness",
             "instrumentalness", "liveness", "valence", "tempo"]


def find_dataset(base):
    for rel in ("data/dataset.csv", "../data/dataset.csv", "dataset.csv", "../dataset.csv"):
        path = os.path.join(base, rel)
        if os.path.exists(path):
            return path
    raise FileNotFoundError("dataset.csv tidak ditemukan. Letakkan di folder data/ (lihat PANDUAN_DOSEN.md).")


def load_catalog(base):
    df = pd.read_csv(find_dataset(base))
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    df = df.dropna(subset=["track_id", "track_name", "artists"]).drop_duplicates(subset="track_id")
    df = df[(df["tempo"] > 0) & (df["time_signature"] > 0)].copy()
    df["explicit"] = df["explicit"].astype(int)
    df["duration_ms"] = df["duration_ms"].clip(upper=df["duration_ms"].quantile(0.99))
    df["song_key"] = df["track_name"].str.lower().str.strip() + "|" + df["artists"].str.lower().str.strip()
    return df.reset_index(drop=True)


def make_model(name, params):
    params = {k.replace("clf__", ""): v for k, v in (params or {}).items()}
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("bin", "passthrough", BIN),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), CAT)])
    if name == "rf":
        clf = RandomForestClassifier(**{**dict(n_estimators=200, class_weight="balanced_subsample",
                                               n_jobs=-1, random_state=42), **params})
    else:
        clf = LogisticRegression(**{**dict(max_iter=3000, class_weight="balanced"), **params})
    return Pipeline([("prep", pre), ("clf", clf)])


def taste_similarity(cand, liked_df, catalog):
    sc = StandardScaler().fit(catalog[AUDIO_SIM])
    Z = sc.transform(cand[AUDIO_SIM])
    prof = sc.transform(liked_df[AUDIO_SIM]).mean(axis=0)
    cos = (Z @ prof) / (np.linalg.norm(Z, axis=1) * np.linalg.norm(prof) + 1e-9)
    return (cos + 1) / 2


def train_and_recommend(catalog, liked_ids, cfg, top_n=20, alpha=None, seed=42, max_per_artist=2):
    alpha = cfg.get("alpha", 1.0) if alpha is None else alpha
    pos = catalog[catalog.track_id.isin(liked_ids)].drop_duplicates("song_key")
    pool = catalog[~catalog.song_key.isin(set(pos.song_key))].drop_duplicates("song_key")
    neg = pool.sample(n=min(len(pool), len(pos) * cfg.get("neg_ratio", 10)), random_state=seed)
    data = pd.concat([pos.assign(liked=1), neg.assign(liked=0)])
    model = make_model(cfg.get("model", "logreg"), cfg.get("params")).fit(data[FEATURES], data["liked"])

    pool = pool.copy()
    pool["p_liked"] = model.predict_proba(pool[FEATURES])[:, 1]
    pool["cosine"] = taste_similarity(pool, pos, catalog)
    p = pool["p_liked"].values
    pool["score"] = alpha * (p - p.min()) / (np.ptp(p) + 1e-9) + (1 - alpha) * pool["cosine"]

    rows, count = [], {}
    for _, r in pool.sort_values("score", ascending=False).iterrows():
        a = r["artists"].split(";")[0]
        if count.get(a, 0) >= max_per_artist:
            continue
        count[a] = count.get(a, 0) + 1
        rows.append(r)
        if len(rows) == top_n:
            break
    cols = ["track_id", "track_name", "artists", "track_genre", "p_liked", "cosine", "score"]
    return pd.DataFrame(rows)[cols], len(pos)
