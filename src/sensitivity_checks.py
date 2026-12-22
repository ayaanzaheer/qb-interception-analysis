# sensitivity checks: do small modeling choices change Allen's answer?
#   1. baseline built only from starters (QBs with 200+ throws that season)
#   2. league trends: add the season to the model, and check accuracy by season
#   3. accuracy by throw depth (is the model fair to deep throws?)
#   4. throws in the same game aren't independent: resample whole games (bootstrap)
#   5. leave Allen out of his own baseline
# run after notebooks/02_model.ipynb and src/export_dashboard_data.py
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

ALLEN = "00-0034857"
rng = np.random.default_rng(42)

df = pd.read_parquet("data/processed/passes.parquet")
df = df.merge(pd.read_parquet("data/processed/xint.parquet"), on=["game_id", "play_id"])
df = df[df["pass_location"].notna()].reset_index(drop=True)

# same features as the main model
X = df[["air_yards", "qb_hit", "shotgun", "no_huddle", "down", "ydstogo", "yardline_100",
        "score_differential", "half_seconds_remaining", "wp"]].copy()
X["wp"] = X["wp"].fillna(0.5)
X = pd.concat([X, pd.get_dummies(df["pass_location"], prefix="loc", dtype=int)], axis=1)
X["air_sq"] = X["air_yards"] ** 2
y = df["interception"].astype(int)
is_allen = df["qb_id"] == ALLEN
allen = df[is_allen]


def fit_predict(train_mask, features):
    # train on the chosen throws, then predict Allen's throws
    m = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
                      colsample_bytree=0.8, min_child_weight=20, n_jobs=2)
    m.fit(features[train_mask], y[train_mask])
    return m.predict_proba(features[is_allen])[:, 1]


rows = [{"check": "Main model", "allen_expected": allen["xint"].sum()}]

# 5. leave Allen out of his own baseline
rows.append({"check": "Allen left out of the baseline", "allen_expected": fit_predict(~is_allen, X).sum()})

# 1. starters only (200+ throws that season), Allen left out
per_season = df.groupby(["qb_id", "season"])["play_id"].transform("size")
starters = (per_season >= 200) & ~is_allen
rows.append({"check": "Baseline from starters only (200+ throws that season)", "allen_expected": fit_predict(starters, X).sum()})

# 2. add the season so the model can follow league trends, Allen left out
Xs = X.copy()
Xs["season"] = df["season"]
rows.append({"check": "Season added to the model", "allen_expected": fit_predict(~is_allen, Xs).sum()})

sens = pd.DataFrame(rows)
sens["allen_actual"] = allen["interception"].sum()
sens["ints_over_expected"] = sens["allen_actual"] - sens["allen_expected"]
# p-value: the count of rare events is close to Poisson, so its variance is about the expected count
from scipy import stats
sens["p_value"] = 2 * stats.norm.sf(abs(sens["ints_over_expected"]) / np.sqrt(sens["allen_expected"]))
sens.round(3).to_csv("results/sensitivity.csv", index=False)
print(sens.round(2).to_string(index=False))

# 2b. accuracy by season (main model): does it run hot or cold in some years?
by_season = df.groupby("season").agg(actual=("interception", "sum"), expected=("xint", "sum"))
by_season["actual_vs_expected_pct"] = (by_season["actual"] / by_season["expected"] - 1) * 100
by_season.round(1).to_csv("results/calibration_by_season.csv")
print()
print(by_season.round(1).to_string())

# 3. accuracy by throw depth
df["depth"] = pd.cut(df["air_yards"], [-99, 0, 9, 19, 29, 99],
                     labels=["Behind LOS", "1 to 9", "10 to 19", "20 to 29", "30+"])
by_depth = df.groupby("depth", observed=True).agg(throws=("xint", "size"), actual=("interception", "sum"), expected=("xint", "sum"))
by_depth["actual_vs_expected_pct"] = (by_depth["actual"] / by_depth["expected"] - 1) * 100
by_depth.round(1).to_csv("results/calibration_by_depth.csv")
print()
print(by_depth.round(1).to_string())

# 4. bootstrap by game: resample Allen's games with replacement 5,000 times
games = allen.groupby("game_id").agg(ints=("interception", "sum"), xints=("xint", "sum"))
gap = games["ints"].to_numpy() - games["xints"].to_numpy()
boot = np.array([rng.choice(gap, size=len(gap), replace=True).sum() for _ in range(5000)])
lo, hi = np.percentile(boot, [5, 95])
p_boot = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
pd.DataFrame([{"games": len(games), "ints_over_expected": gap.sum(), "low_90": lo, "high_90": hi, "p_value": p_boot}]).round(3).to_csv("results/bootstrap_allen.csv", index=False)
print(f"\nbootstrap over {len(games)} games: INTs over expected {gap.sum():.1f}, 90% interval {lo:.1f} to {hi:.1f}, p = {p_boot:.2f}")
