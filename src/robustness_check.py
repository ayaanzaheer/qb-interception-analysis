# robustness check: does adding weather, home/away, and opponent defense change the answer?
# the main model only uses the game situation. this script adds:
#   - outdoors, temperature, and wind (Buffalo plays a lot of cold, windy games)
#   - home or away
#   - opponent defense strength: that defense's INT rate in its OTHER games that season
# run after notebooks/02_model.ipynb (needs data/processed/passes.parquet and xint.parquet)
import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

con = duckdb.connect()
df = con.execute("""
    SELECT p.*, x.xint AS xint_base,
           r.roof, r.temp, r.wind,
           CASE WHEN r.posteam = r.home_team THEN 1 ELSE 0 END AS home
    FROM read_parquet('data/processed/passes.parquet') p
    JOIN read_parquet('data/processed/xint.parquet') x USING (game_id, play_id)
    JOIN read_parquet('data/raw/pbp_*.parquet') r USING (game_id, play_id)
    WHERE p.pass_location IS NOT NULL
""").df()

# weather: domes and closed roofs count as 70 degrees and no wind
df["outdoors"] = df["roof"].isin(["outdoors", "open"]).astype(int)
df["temp"] = np.where(df["outdoors"] == 1, df["temp"], 70)
df["wind"] = np.where(df["outdoors"] == 1, df["wind"], 0)
df["temp"] = df["temp"].fillna(df["temp"].median())
df["wind"] = df["wind"].fillna(df["wind"].median())

# opponent defense INT rate, leaving out the current game (so it never sees its own result)
season = df.groupby(["opponent", "season"])["interception"].agg(["sum", "count"])
game = df.groupby(["opponent", "season", "game_id"])["interception"].agg(["sum", "count"])
loo = game.join(season, rsuffix="_season")
loo["def_int_rate"] = (loo["sum_season"] - loo["sum"]) / (loo["count_season"] - loo["count"])
df = df.merge(loo["def_int_rate"].reset_index(), on=["opponent", "season", "game_id"])
df["def_int_rate"] = df["def_int_rate"].fillna(df["interception"].mean())

# same features as the main model, plus the new ones
X = df[["air_yards", "qb_hit", "shotgun", "no_huddle", "down", "ydstogo", "yardline_100",
        "score_differential", "half_seconds_remaining", "wp"]].copy()
X["wp"] = X["wp"].fillna(0.5)
X = pd.concat([X, pd.get_dummies(df["pass_location"], prefix="loc", dtype=int)], axis=1)
X["air_sq"] = X["air_yards"] ** 2
for col in ["outdoors", "temp", "wind", "home", "def_int_rate"]:
    X[col] = df[col]
y = df["interception"].astype(int)

# out of fold predictions, grouped by game (same setup as the main model)
df["xint_full"] = 0.0
for tr, te in GroupKFold(n_splits=5).split(X, y, groups=df["game_id"]):
    m = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
                      colsample_bytree=0.8, min_child_weight=20, n_jobs=2)
    m.fit(X.iloc[tr], y.iloc[tr])
    df.loc[df.index[te], "xint_full"] = m.predict_proba(X.iloc[te])[:, 1]

print("AUC base:", round(roc_auc_score(y, df["xint_base"]), 4), " with extra features:", round(roc_auc_score(y, df["xint_full"]), 4))


def summary(d, col):
    e = d["interception"].sum() - d[col].sum()
    v = (d[col] * (1 - d[col])).sum()
    return d[col].sum(), e, 2 * stats.norm.sf(abs(e / np.sqrt(v)))


rows = []
for qb_id, d in df.groupby("qb_id"):
    if len(d) < 1500:
        continue
    xb, eb, pb = summary(d, "xint_base")
    xf, ef, pf = summary(d, "xint_full")
    rows.append({"qb_id": qb_id, "qb": d["qb_name"].iloc[-1], "throws": len(d), "ints": d["interception"].sum(),
                 "xints_base": xb, "ioe_base": eb, "p_base": pb,
                 "xints_full": xf, "ioe_full": ef, "p_full": pf,
                 "ioe100_base": eb / len(d) * 100, "ioe100_full": ef / len(d) * 100})
r = pd.DataFrame(rows)
r["rank_base"] = r["ioe100_base"].rank().astype(int)
r["rank_full"] = r["ioe100_full"].rank().astype(int)
r.round(3).to_csv("results/robustness.csv", index=False)

a = r[r["qb_id"] == "00-0034857"].iloc[0]
print(f"Allen base: {a.ints} vs {a.xints_base:.1f} expected, rank {a.rank_base} of {len(r)}, p = {a.p_base:.3f}")
print(f"Allen with weather, home, opponent: {a.ints} vs {a.xints_full:.1f} expected, rank {a.rank_full}, p = {a.p_full:.3f}")
print("rank correlation between the two models:", round(r["rank_base"].corr(r["rank_full"], method="spearman"), 3))
# Buffalo weather: how much colder and windier are Allen's throws?
al = df[df["qb_id"] == "00-0034857"]
print(f"Allen outdoors {al.outdoors.mean() * 100:.0f}% vs league {df.outdoors.mean() * 100:.0f}%, "
      f"avg wind {al.wind.mean():.1f} vs {df.wind.mean():.1f} mph, avg temp {al.temp.mean():.0f} vs {df.temp.mean():.0f}")
