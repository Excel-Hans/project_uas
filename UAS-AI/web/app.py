import json
import os
import random
from functools import lru_cache

import pandas as pd
from flask import Flask, jsonify, render_template, request

from recsys import load_catalog, train_and_recommend

BASE = os.path.dirname(os.path.abspath(__file__))
MIN_PICK, FULL_ML, PAGE, SHUFFLE_POOL = 5, 30, 12, 60

app = Flask(__name__)
CATALOG = load_catalog(BASE)

cfg_path = os.path.join(BASE, "config.json")
CFG = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {"model": "logreg", "params": {}, "alpha": 1.0, "neg_ratio": 10}

OWNER = {"ok": False}


def init_owner():
    path = os.path.join(BASE, "my_liked_ids.csv")
    if not os.path.exists(path):
        return
    ids = set(pd.read_csv(path)["track_id"])
    if int(CATALOG["track_id"].isin(ids).sum()) < FULL_ML:
        return
    recs, n = train_and_recommend(CATALOG, ids, CFG, top_n=100)
    OWNER.update(ok=True, recs=recs, n=n)


init_owner()


def song(r):
    return {"id": r.track_id, "name": r.track_name, "artists": r.artists.replace(";", ", "), "genre": r.track_genre}


@lru_cache(maxsize=None)
def genre_songs(genre):
    df = CATALOG[CATALOG["track_genre"] == genre].drop_duplicates("song_key").sort_values("popularity", ascending=False)
    out, seen = [], set()
    for r in df.itertuples():
        a = r.artists.split(";")[0]
        if a not in seen:
            seen.add(a)
            out.append(song(r))
    return out


TOP = (CATALOG.drop_duplicates("song_key").sort_values("popularity", ascending=False)
       .drop_duplicates("artists").head(PAGE))
TOP = [song(r) for r in TOP.itertuples()]
GENRES = sorted(CATALOG["track_genre"].unique())


def page(**kw):
    return render_template("index.html", top_songs=TOP, genres=GENRES, min_pick=MIN_PICK, owner_ok=OWNER["ok"], **kw)


@app.after_request
def no_cache(resp):
    if request.path in ("/owner", "/suggest"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/")
def index():
    return page()


@app.route("/search")
def search():
    q = request.args.get("q", "").strip().lower()
    if len(q) < 2:
        return jsonify([])
    m = CATALOG[CATALOG["song_key"].str.contains(q, regex=False)].drop_duplicates("song_key").nlargest(8, "popularity")
    return jsonify([song(r) for r in m.itertuples()])


@app.route("/browse")
def browse():
    genre = request.args.get("genre", "")
    try:
        pg = max(int(request.args.get("page", 0)), 0)
    except ValueError:
        pg = 0
    return jsonify(genre_songs(genre)[pg * PAGE:(pg + 1) * PAGE] if genre in GENRES else [])


@app.route("/suggest")
def suggest():
    if not OWNER["ok"]:
        return jsonify([])
    top = OWNER["recs"].head(SHUFFLE_POOL)
    return jsonify([song(r) for r in random.sample(list(top.itertuples()), min(PAGE, len(top)))])


@app.route("/owner")
def owner():
    if not OWNER["ok"]:
        return page(error="Profil pemilik tidak tersedia (berkas my_liked_ids.csv tidak ada atau terlalu sedikit lagu yang cocok).")
    top = OWNER["recs"].head(SHUFFLE_POOL)
    recs = top.sample(n=20, weights=top["score"]).sort_values("score", ascending=False)
    return render_template("index.html", recs=recs.to_dict("records"), n_pos=OWNER["n"], picked_names=[],
                           top_songs=TOP, genres=GENRES, min_pick=MIN_PICK, owner_ok=True,
                           source="histori pemilik aplikasi", note=None, shuffle_url="/owner")


@app.route("/pick", methods=["POST"])
def pick():
    ids = set(request.form.getlist("picked"))
    valid = CATALOG[CATALOG["track_id"].isin(ids)]
    if len(valid) < MIN_PICK:
        return page(error=f"Pilih minimal {MIN_PICK} lagu favorit (terbaca {len(valid)}).")
    note = (f"Kamu memilih {len(valid)} lagu (kurang dari {FULL_ML}); hasil kurang stabil. "
            f"Pilih lebih banyak lagu agar lebih personal.") if len(valid) < FULL_ML else None
    recs, n_pos = train_and_recommend(CATALOG, set(valid["track_id"]), CFG, top_n=20)
    names = [f"{r.track_name} - {r.artists.split(';')[0]}" for r in valid.drop_duplicates("song_key").itertuples()]
    return render_template("index.html", recs=recs.to_dict("records"), n_pos=n_pos, note=note, picked_names=names,
                           top_songs=TOP, genres=GENRES, min_pick=MIN_PICK, owner_ok=OWNER["ok"], source=None)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 8000)), debug=False)
