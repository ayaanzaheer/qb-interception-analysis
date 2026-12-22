# Streamlit dashboard: interceptions over expected for any QB
import pandas as pd
import numpy as np
import altair as alt
import streamlit as st
from scipy import stats

st.set_page_config(page_title="QB Interceptions Over Expected", layout="wide")

# load the summary tables made in notebooks/02_model.ipynb
season = pd.read_csv("results/qb_season.csv")
depth = pd.read_csv("results/qb_depth.csv")

st.title("Is Josh Allen's Interception Problem Real?")
st.write("Expected interceptions come from a model trained on every NFL pass since 2018. "
         "It predicts how often an average QB gets intercepted on the same kind of throw "
         "(air yards, pressure, down, distance, score, time). "
         "Below zero means fewer INTs than expected.")

# sidebar filters
st.sidebar.header("Filters")
years = st.sidebar.slider("Seasons", 2018, 2026, (2018, 2026))
min_throws = st.sidebar.slider("Min throws (for rankings)", 200, 3000, 1500, step=100)

skip_low_cost = st.sidebar.checkbox("Leave out arm punts and end of half heaves", value=False,
    help="Arm punt: 3rd and 10+ on your own side, thrown 20+ yards. Heave: 10 seconds or less left in the half, thrown 25+ yards. "
         "INTs on these cost about as much as a punt.")

s = season[(season["season"] >= years[0]) & (season["season"] <= years[1])].copy()
if skip_low_cost:
    # subtract the low cost throws from each total
    for col in ["throws", "ints", "xints", "var"]:
        s[col] = s[col] - s["lc_" + col]

# one row per QB for the chosen seasons
qb = s.groupby("qb_id").agg(
    qb=("qb", "last"), team=("team", "last"), throws=("throws", "sum"),
    ints=("ints", "sum"), xints=("xints", "sum"), var=("var", "sum"),
    epa_sum=("epa_sum", "sum")).reset_index()
qb["int_over_exp"] = qb["ints"] - qb["xints"]
qb["ioe_per_100"] = qb["int_over_exp"] / qb["throws"] * 100
qb["epa_per_throw"] = qb["epa_sum"] / qb["throws"]
qb["p_value"] = 2 * stats.norm.sf(abs(qb["int_over_exp"] / np.sqrt(qb["var"])))
ranked = qb[qb["throws"] >= min_throws].sort_values("ioe_per_100").reset_index(drop=True)
ranked["rank"] = ranked.index + 1

# QB picker (Josh Allen first)
names = qb.sort_values("throws", ascending=False)
labels = names["qb"] + " (" + names["team"] + ")"
default = int(np.where(names["qb_id"] == "00-0034857")[0][0]) if (names["qb_id"] == "00-0034857").any() else 0
pick = st.selectbox("Quarterback", labels.tolist(), index=default)
pick_id = names.iloc[labels.tolist().index(pick)]["qb_id"]
row = qb[qb["qb_id"] == pick_id].iloc[0]

# headline numbers
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Throws", f"{int(row['throws']):,}")
c2.metric("Interceptions", int(row["ints"]))
c3.metric("Expected INTs", f"{row['xints']:.1f}")
c4.metric("INTs over expected", f"{row['int_over_exp']:+.1f}")
in_rank = ranked["qb_id"] == pick_id
c5.metric("Rank (1 = safest)", f"{int(ranked.loc[in_rank, 'rank'].iloc[0])} of {len(ranked)}" if in_rank.any() else "n/a")

if row["p_value"] < 0.05:
    st.write(f"The gap is statistically significant (p = {row['p_value']:.3f}).")
else:
    st.write(f"The gap is within normal luck (p = {row["p_value"]:.3f}), so it is not statistically significant.")

left, right = st.columns(2)

# by season
by_season = s[s["qb_id"] == pick_id].copy()
by_season["int_over_exp"] = by_season["ints"] - by_season["xints"]
with left:
    st.subheader("INTs over expected by season")
    chart = alt.Chart(by_season).mark_bar().encode(
        x=alt.X("season:O", title="Season"),
        y=alt.Y("int_over_exp:Q", title="INTs over expected"),
        color=alt.condition(alt.datum.int_over_exp > 0, alt.value("#c0392b"), alt.value("#2e86c1")),
        tooltip=["season", "throws", "ints", alt.Tooltip("xints:Q", format=".1f")])
    st.altair_chart(chart, width="stretch")

# by throw depth
d = depth[(depth["qb_id"] == pick_id) & (depth["season"].between(*years))]
d = d.groupby("depth", sort=False).agg(throws=("throws", "sum"), ints=("ints", "sum"), xints=("xints", "sum")).reset_index()
d["int_over_exp"] = d["ints"] - d["xints"]
with right:
    st.subheader("By throw depth")
    st.dataframe(d.rename(columns={"depth": "Depth", "throws": "Throws", "ints": "INTs",
                                   "xints": "Expected", "int_over_exp": "Over expected"}).round(1),
                 hide_index=True, width="stretch")

# risk vs reward
st.subheader("Risk vs reward")
st.caption(f"QBs with at least {min_throws} throws. Left = fewer INTs than expected, up = more value per throw (EPA).")
ranked["selected"] = ranked["qb_id"] == pick_id
scatter = alt.Chart(ranked).mark_circle().encode(
    x=alt.X("ioe_per_100:Q", title="INTs over expected per 100 throws"),
    y=alt.Y("epa_per_throw:Q", title="EPA per throw", scale=alt.Scale(zero=False)),
    size=alt.condition(alt.datum.selected, alt.value(250), alt.value(70)),
    color=alt.condition(alt.datum.selected, alt.value("#00338d"), alt.value("#999999")),
    tooltip=["qb", "team", "throws", "ints", alt.Tooltip("xints:Q", format=".1f"),
             alt.Tooltip("epa_per_throw:Q", format=".3f")])
st.altair_chart(scatter, width="stretch")

# bayesian rating (2018 to 2026, all QBs with 300+ throws, from notebooks/03_deep_dive.ipynb)
bayes = pd.read_csv("results/qb_bayes.csv")
st.subheader("Bayesian INT rating (2018 to 2026)")
st.caption("INT multiplier vs expected: 1.00 = exactly as expected, 0.80 = 20% fewer INTs. "
           "Small samples are pulled toward 1.00 so luck can't top the chart. Ignores the season filter.")
if (bayes["qb_id"] == pick_id).any():
    b = bayes[bayes["qb_id"] == pick_id].iloc[0]
    b1, b2, b3 = st.columns(3)
    b1.metric("INT multiplier", f"{b['multiplier']:.2f}", help="90% range: "
              f"{b['low_90']:.2f} to {b['high_90']:.2f}")
    b2.metric("90% range", f"{b['low_90']:.2f} to {b['high_90']:.2f}")
    b3.metric("Chance better than average", f"{b['prob_better_than_avg'] * 100:.0f}%")
else:
    st.write("Fewer than 300 throws since 2018, so no rating.")

# leaderboard
st.subheader("Leaderboard")
board = ranked[["rank", "qb", "team", "throws", "ints", "xints", "int_over_exp", "ioe_per_100", "epa_per_throw", "p_value"]].copy()
board = board.round({"xints": 1, "int_over_exp": 1, "ioe_per_100": 2, "epa_per_throw": 3, "p_value": 3})
board.columns = ["Rank", "QB", "Team", "Throws", "INTs", "Expected INTs", "INTs over expected",
                 "Over expected per 100 throws", "EPA per throw", "p-value"]
st.dataframe(board, hide_index=True, width="stretch")

st.caption("Data: nflverse play by play, 2018 to 2026. Sacks, spikes, and two point tries excluded. "
           "The model cannot see coverage, tipped balls, or drops.")
