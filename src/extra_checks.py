# extra checks that answer the main criticisms of the project
#   1. stability: is beating your expected INTs a repeatable skill, or mostly luck?
#   2. multiple tests: which of the Allen results survive a Holm correction?
#   3. dropbacks: compare risky throws to ALL outcomes of a dropback (sacks and scrambles too)
# run after src/export_dashboard_data.py
import duckdb
import numpy as np
import pandas as pd
from scipy import stats

ALLEN = "00-0034857"
t = pd.read_parquet("results/throws.parquet")

# ---------- 1. stability ----------
# for every QB with 300+ throws in back to back seasons, does this year's
# INTs over expected (per 100 throws) predict next year's?
s = t.groupby(["qb_id", "season"]).agg(n=("xint", "size"), ints=("interception", "sum"), xints=("xint", "sum"))
s = s[s["n"] >= 300].copy()
s["ioe100"] = (s["ints"] - s["xints"]) / s["n"] * 100
s["int_rate"] = s["ints"] / s["n"] * 100
s["xint_rate"] = s["xints"] / s["n"] * 100
s = s.reset_index()
nxt = s.copy()
nxt["season"] -= 1
pairs = s.merge(nxt, on=["qb_id", "season"], suffixes=("", "_next"))

stab = []
for col, label in [("ioe100", "INTs over expected per 100 throws"),
                   ("int_rate", "Raw INT rate"),
                   ("xint_rate", "Expected INT rate (throw choices)")]:
    r, p = stats.pearsonr(pairs[col], pairs[col + "_next"])
    stab.append({"metric": label, "year_to_year_r": r, "p_value": p, "pairs": len(pairs)})
stab = pd.DataFrame(stab)

# same check with the charting data: is throwing INT worthy balls repeatable?
c = t[t["int_worthy"].notna()].copy()
c["iw"] = c["int_worthy"].astype(int)
cs = c.groupby(["qb_id", "season"]).agg(n=("iw", "size"), iw=("iw", "mean")).reset_index()
cs = cs[cs["n"] >= 300]
cn = cs.copy()
cn["season"] -= 1
cp = cs.merge(cn, on=["qb_id", "season"], suffixes=("", "_next"))
r, p = stats.pearsonr(cp["iw"], cp["iw_next"])
stab.loc[len(stab)] = {"metric": "INT worthy throw rate (charting, 2022+)", "year_to_year_r": r, "p_value": p, "pairs": len(cp)}
stab.round(3).to_csv("results/stability.csv", index=False)
print(stab.round(3).to_string(index=False))


# ---------- 2. Holm correction for the Allen tests ----------
def z_test(d):
    gap = d["interception"].sum() - d["xint"].sum()
    var = (d["xint"] * (1 - d["xint"])).sum()
    return 2 * stats.norm.sf(abs(gap / np.sqrt(var)))


a = t[t["qb_id"] == ALLEN]
chart = pd.read_csv("results/charting_qb.csv").set_index("qb_id").loc[ALLEN]
rob = pd.read_csv("results/robustness.csv").set_index("qb_id").loc[ALLEN]
tests = {"Career INTs vs expected": z_test(a),
         "Deep throws (20+ yards)": z_test(a[a["air_yards"] >= 20]),
         "Throws under 20 yards": z_test(a[a["air_yards"] < 20]),
         "Without arm punts and heaves": z_test(a[~a["low_cost"]]),
         "With weather, home, opponent": rob["p_full"],
         "INT worthy throws, raw": chart["raw_p_value"],
         "INT worthy throws, risk adjusted": chart["adj_p_value"]}
for yr in sorted(a["season"].unique()):
    tests[f"{yr} season"] = z_test(a[a["season"] == yr])

h = pd.DataFrame({"test": list(tests), "p_value": list(tests.values())}).sort_values("p_value").reset_index(drop=True)
# Holm: multiply the smallest p by m, the next by m-1, and so on, keeping them in order
m = len(h)
h["holm_p"] = np.minimum(1, np.maximum.accumulate(h["p_value"] * (m - np.arange(m))))
h["significant_after_correction"] = h["holm_p"] < 0.05
h.round(4).to_csv("results/allen_tests_holm.csv", index=False)
print()
print(h.round(3).to_string(index=False))

# ---------- 3. every dropback, not just throws ----------
con = duckdb.connect()
db = con.execute("""
    SELECT r.game_id, r.play_id, r.passer_player_id AS qb_id, r.epa, r.sack, r.qb_scramble,
           r.interception, x.xint
    FROM read_parquet('data/raw/pbp_*.parquet') r
    LEFT JOIN read_parquet('data/processed/xint.parquet') x USING (game_id, play_id)
    WHERE r.qb_dropback = 1 AND r.qb_spike = 0 AND r.two_point_attempt = 0 AND r.epa IS NOT NULL
""").df()
# scrambles list the rusher, not the passer; fill the QB from the rusher column
rush = con.execute("""
    SELECT game_id, play_id, rusher_player_id FROM read_parquet('data/raw/pbp_*.parquet') WHERE qb_dropback = 1
""").df()
db = db.merge(rush, on=["game_id", "play_id"], how="left")
db["qb_id"] = db["qb_id"].fillna(db["rusher_player_id"])

risky_cut = t["xint"].quantile(0.8)
db["outcome"] = np.select(
    [db["sack"] == 1, db["qb_scramble"] == 1, db["xint"].isna(), db["xint"] >= risky_cut],
    ["Sack", "Scramble", "Throwaway or other", "Riskiest 20% of throws"],
    "All other throws")


def outcomes(d):
    g = d.groupby("outcome")["epa"].agg(["size", "mean"])
    g["share"] = g["size"] / len(d) * 100
    return g


al, lg = outcomes(db[db["qb_id"] == ALLEN]), outcomes(db)
out = al.join(lg, lsuffix="_allen", rsuffix="_league")
out.loc["All dropbacks"] = [len(db[db["qb_id"] == ALLEN]), db.loc[db["qb_id"] == ALLEN, "epa"].mean(), 100,
                            len(db), db["epa"].mean(), 100]
out.round(3).to_csv("results/dropbacks.csv")

# the same dropback summary for every QB with 1,500+ dropbacks (for the dashboard)
per_qb = db.groupby("qb_id").agg(dropbacks=("epa", "size"), epa=("epa", "mean"),
                                 sack_rate=("sack", "mean"), scramble_rate=("qb_scramble", "mean"))
scr = db[db["qb_scramble"] == 1].groupby("qb_id")["epa"].mean().rename("scramble_epa")
per_qb = per_qb.join(scr)
per_qb = per_qb[per_qb["dropbacks"] >= 1500]
per_qb[["sack_rate", "scramble_rate"]] *= 100
per_qb.round(3).to_csv("results/dropbacks_qb.csv")
print()
print(out.round(3).to_string())
