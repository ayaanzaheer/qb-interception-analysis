# charting check: does a QB throw more "interception worthy" passes than he should?
# FTN charters watch every throw and mark ones that should have been intercepted
# (dropped INTs count, tipped balls off receivers don't). Data: 2022 to 2026.
# run after src/export_dashboard_data.py
import numpy as np
import pandas as pd
from scipy import stats

t = pd.read_parquet("results/throws.parquet")
t = t[t["int_worthy"].notna()].copy()        # charted throws only (2022+)
t["int_worthy"] = t["int_worthy"].astype(int)

# situation adjustment: riskier throws (higher xint) are more often interception worthy,
# so each throw's expected chance = league rate among throws with similar xint (20 bins)
t["risk_bin"] = pd.qcut(t["xint"], 20, labels=False, duplicates="drop")
t["x_worthy"] = t.groupby("risk_bin")["int_worthy"].transform("mean")

# QBs with 1,000+ charted throws
counts = t.groupby("qb_id").size()
q = t[t["qb_id"].isin(counts[counts >= 1000].index)]
league_rate = q["int_worthy"].mean()

rows = []
for qb_id, d in q.groupby("qb_id"):
    n = len(d)
    worthy = d["int_worthy"].sum()
    expected = d["x_worthy"].sum()
    var = (d["x_worthy"] * (1 - d["x_worthy"])).sum()
    rows.append({
        "qb_id": qb_id, "qb": d["qb"].iloc[-1], "throws": n,
        "int_worthy": int(worthy), "int_worthy_rate": worthy / n * 100,
        "raw_p_value": stats.binomtest(int(worthy), n, league_rate).pvalue,   # vs league rate, no adjustment
        "expected_worthy": expected, "worthy_over_expected": worthy - expected,
        "over_per_100": (worthy - expected) / n * 100,
        "adj_p_value": 2 * stats.norm.sf(abs((worthy - expected) / np.sqrt(var))),  # situation adjusted
        "worthy_caught_pct": d.loc[d["int_worthy"] == 1, "interception"].mean() * 100,
        "ints": int(d["interception"].sum()), "xints": d["xint"].sum()})

qb = pd.DataFrame(rows).sort_values("over_per_100")
qb["rank"] = range(1, len(qb) + 1)                # 1 = fewest interception worthy throws vs expected
qb["raw_rank"] = qb["int_worthy_rate"].rank().astype(int)
qb.round(3).to_csv("results/charting_qb.csv", index=False)

a = qb[qb["qb"] == "Josh Allen"].iloc[0]
print(f"league rate {league_rate * 100:.2f}% over {len(qb)} QBs")
print(f"Allen raw: {a.int_worthy_rate:.2f}% ({a.int_worthy} of {a.throws}), rank {a.raw_rank}, p = {a.raw_p_value:.3f}")
print(f"Allen adjusted: {a.int_worthy} vs {a.expected_worthy:.1f} expected, rank {a['rank']}, p = {a.adj_p_value:.3f}")
print(f"bad throws caught: Allen {a.worthy_caught_pct:.1f}% vs league {q.loc[q.int_worthy == 1, 'interception'].mean() * 100:.1f}%")
print(f"Allen INTs 2022+: {a.ints} vs {a.xints:.1f} expected")
