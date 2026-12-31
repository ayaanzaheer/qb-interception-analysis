# QB Interceptions Over Expected: Streamlit dashboard
# data comes from results/ (made by the notebooks and src/export_dashboard_data.py)
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

st.set_page_config(page_title="QB Interceptions Over Expected", layout="wide")

# colors used in every chart: one accent for the selected QB, neutrals for everything else,
# and muted red / green only for more / fewer interceptions than expected
ACCENT = "#F0C43A"   # penalty flag yellow
COMPARE = "#C4C2BC"
EXPECTED = "#8B8A86"
GRAY = "#65645F"
BAD = "#E07F72"
GOOD = "#6CBF8B"
PANEL = "#2A2A2A"
SOURCE = "Source: nflverse play by play, 2018 to 2026 (through Dec 20, 2026)."
ALLEN_ID = "00-0034857"

# ---------- styling ----------
with open("assets/style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def card(label, value, sub="", tone="neutral"):
    # one cell of a stat strip
    return (f'<div class="card"><div class="label">{label}</div>'
                f'<div class="value {tone}">{value}</div><div class="sub">{sub}</div></div>')


def stats_row(*cards):
    # several stats in one panel, split by thin lines
    st.markdown(f'<div class="stats" style="--n:{len(cards)}">{"".join(cards)}</div>', unsafe_allow_html=True)


def style(fig, height=380):
    # shared chart look
    fig.update_layout(template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=12, b=10),
                      font=dict(size=13, color="#A3A29E",
                                family="Archivo, Helvetica, Arial, sans-serif"), legend=dict(orientation="h", y=-0.24, x=0))
    fig.update_xaxes(gridcolor="#353834", zerolinecolor="#353834")
    fig.update_yaxes(gridcolor="#353834", zerolinecolor="#353834")
    return fig


def plot_chart(fig, height=380, note=SOURCE):
    # plot a chart with the shared look, its title above (so it wraps on phones) and a source note under it
    title = fig.layout.title.text
    if title:
        st.markdown(f'<p class="chart-title">{title}</p>', unsafe_allow_html=True)
    if not fig.data:   # nothing to draw, the title already says why
        return
    fig.update_layout(title=None)
    st.plotly_chart(style(fig, height), width="stretch")
    st.caption(note)


# ---------- data ----------
@st.cache_data
def load():
    throws = pd.read_parquet("results/throws.parquet")
    bayes = pd.read_csv("results/qb_bayes.csv")
    metrics = pd.read_csv("results/model_metrics.csv")
    cal = pd.read_csv("results/calibration.csv")
    shap = pd.read_csv("results/shap_importance.csv")
    stab = pd.read_csv("results/stability.csv")
    holm = pd.read_csv("results/allen_tests_holm.csv")
    drop = pd.read_csv("results/dropbacks.csv", index_col=0)
    sens = pd.read_csv("results/sensitivity.csv")
    dqb = pd.read_csv("results/dropbacks_qb.csv", index_col=0)
    chart = pd.read_csv("results/charting_qb.csv")
    throws["depth"] = pd.cut(throws["air_yards"], [-99, 0, 9, 19, 29, 99],
                             labels=["Behind LOS", "1 to 9", "10 to 19", "20 to 29", "30+"])
    return throws, bayes, metrics, cal, shap, chart, stab, holm, drop, sens, dqb


throws, bayes, metrics, cal, shap, chart, stab, holm, drop, sens, dqb = load()


def summarize(d):
    # totals and rates for a set of throws
    n = len(d)
    ints = d["interception"].sum()
    xints = d["xint"].sum()
    var = (d["xint"] * (1 - d["xint"])).sum()
    ioe = ints - xints
    p = 2 * stats.norm.sf(abs(ioe / np.sqrt(var))) if var > 0 else np.nan
    return pd.Series({"throws": n, "ints": ints, "xints": xints, "ioe": ioe,
                      "ioe_per_100": ioe / n * 100 if n else np.nan, "p_value": p,
                      "int_rate": ints / n * 100 if n else np.nan,
                      "xint_rate": xints / n * 100 if n else np.nan,
                      "epa": d["epa"].mean(), "adot": d["air_yards"].mean()})


def per_qb(d):
    out = d.groupby("qb_id").apply(summarize, include_groups=False)
    names = d.groupby("qb_id").agg(qb=("qb", "last"), team=("team", "last"))
    return names.join(out)


# ---------- sidebar ----------
st.sidebar.markdown('<div class="side-title">QB Interceptions Over Expected</div>'
                    '<div class="side-label">Filters</div>', unsafe_allow_html=True)
qb_list = throws.groupby(["qb_id", "qb"]).size().reset_index(name="n").sort_values("n", ascending=False)
qb_list = qb_list[qb_list["n"] >= 100]
labels = qb_list["qb"].tolist()
default = labels.index("Josh Allen") if "Josh Allen" in labels else 0
qb_name = st.sidebar.selectbox("Quarterback", labels, index=default)
qb_id = qb_list[qb_list["qb"] == qb_name]["qb_id"].iloc[0]

years = st.sidebar.slider("Seasons", 2018, 2026, (2018, 2026))
min_throws = st.sidebar.slider("Min throws for rankings", 300, 3000, 1500, step=100)
skip_low = st.sidebar.checkbox("Leave out arm punts and end of half heaves", value=False,
                               help="Arm punt: 3rd and 10+ on your own side, thrown 20+ yards. "
                                    "Heave: 10 seconds or less left in the half, thrown 25+ yards.")
st.sidebar.markdown("---")
st.sidebar.caption("Data: nflverse play by play, 2018 to 2026 (through Dec 20, 2026). "
                   "Sacks, spikes, and two point tries excluded.")

# apply filters
d = throws[throws["season"].between(*years)]
if skip_low:
    d = d[~d["low_cost"]]
league = summarize(d)
qbs = per_qb(d)
ranked = qbs[qbs["throws"] >= min_throws].sort_values("ioe_per_100").copy()
ranked["rank"] = range(1, len(ranked) + 1)
me = d[d["qb_id"] == qb_id]
if me.empty:
    st.info(f"{qb_name} has no throws from {years[0]} to {years[1]}. Widen the Seasons filter to see him.")
    st.stop()
m = summarize(me)

# ---------- header: the question, the answer, then every interception on a field ----------
if m["p_value"] < 0.05:
    word = "fewer" if m["ioe"] < 0 else "more"
    verdict = (f"{qb_name} threw <b>{abs(m['ioe']):.1f} {word}</b> interceptions than an average QB "
               f"would on the same throws. That gap is statistically significant (p = {m['p_value']:.3f}).")
else:
    verdict = (f"{qb_name} threw <b>{int(m['ints'])} interceptions vs {m['xints']:.1f} expected</b>. "
               f"The gap is within normal luck (p = {m['p_value']:.3f}), so his interception total is "
               f"about what an average QB would throw in the same situations. The model can't judge throw quality; "
               f"see the charting check in the Overview tab.")
question = ("Is Josh Allen's Interception Problem Real?" if qb_id == ALLEN_ID
            else f"Does {qb_name} Throw More Interceptions Than Expected?")
st.markdown(f'<div class="head"><div><h1>{question}</h1><p class="verdict">{verdict}</p></div>'
            '<div class="props">'
            '<div class="row"><div class="k">Data</div><div class="v">nflverse play by play, 2018 to 2026</div></div>'
            '<div class="row"><div class="k">Model</div><div class="v">XGBoost, 5 fold cross validation</div></div>'
            '<div class="row"><div class="k">Built by</div><div class="v">Ayaan Zaheer</div></div>'
            '<div class="row"><div class="k">Code</div><div class="v">'
            '<a href="https://github.com/ayaanzaheer/qb-interception-analysis">GitHub repository</a></div></div>'
            '</div></div>', unsafe_allow_html=True)

LOW_CUT = 0.015   # under 1.5% = a low risk throw


def field_chart(picks):
    # one line per interception, from the line of scrimmage to where the pass ended
    picks = picks.sort_values(["season", "game_date"], ascending=[False, False]).copy()
    picks["start"] = 100 - picks["yardline_100"]
    picks["end"] = picks["start"] + picks["air_yards"]
    # one row per interception, with a small gap between seasons
    new_season = picks["season"].ne(picks["season"].shift()).cumsum()
    picks["row"] = np.arange(len(picks)) + 2.5 * new_season
    top = picks["row"].max() + 2.5

    fig = go.Figure()
    # turf: a stripe every 10 yards, darker end zones, yard lines and numbers
    for i, x0 in enumerate(range(0, 100, 10)):
        fig.add_shape(type="rect", x0=x0, x1=x0 + 10, y0=0, y1=top, layer="below", line_width=0,
                      fillcolor="#1F3D2D" if i % 2 else "#1B3728")
    for x0 in (-10, 100):
        fig.add_shape(type="rect", x0=x0, x1=x0 + 10, y0=0, y1=top, layer="below", line_width=0, fillcolor="#142A1F")
    for x in range(0, 101, 10):
        fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=top, layer="below",
                      line=dict(color="rgba(255,255,255,0.22)", width=2 if x in (0, 100) else 1))

    for low, color, name in [(False, "rgba(236,235,230,0.62)", "Higher risk throw"),
                             (True, ACCENT, "Low risk throw (under 1.5%)")]:
        p = picks[(picks["xint"] < LOW_CUT) == low]
        xs = np.column_stack([p["start"], p["end"], np.full(len(p), np.nan)]).ravel()
        ys = np.column_stack([p["row"], p["row"], np.full(len(p), np.nan)]).ravel()
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=1.6),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(
            x=p["end"], y=p["row"], mode="markers", name=name, marker=dict(color=color, size=6),
            customdata=np.column_stack([p["game_date"], p["opponent"], p["air_yards"], p["xint"] * 100]),
            hovertemplate="%{customdata[0]} vs %{customdata[1]}<br>%{customdata[2]:.0f} air yards, "
                          "%{customdata[3]:.1f}% INT risk<extra></extra>"))
    mid = picks.groupby("season")["row"].mean()
    style(fig, 520)
    fig.update_layout(margin=dict(l=0, r=0, t=34, b=0), hovermode="closest",
                      legend=dict(orientation="h", x=0, y=1.0, yanchor="bottom", font=dict(color="#ECEBE6")))
    fig.update_xaxes(range=[-10, 110], tickvals=list(range(10, 100, 10)), fixedrange=True,
                     ticktext=["10", "20", "30", "40", "50", "40", "30", "20", "10"],
                     showgrid=False, zeroline=False, tickfont=dict(size=15, color="#ECEBE6"))
    fig.update_yaxes(range=[0, top], tickvals=mid.tolist(), ticktext=[str(x) for x in mid.index], fixedrange=True,
                     showgrid=False, zeroline=False, tickfont=dict(size=13, color="#ECEBE6"))
    return fig


picks = me[me["interception"] == 1]
if len(picks):
    low_risk = int((picks["xint"] < LOW_CUT).sum())
    st.markdown(f'<h2 class="field-title">{low_risk} of his {len(picks)} interceptions came on low risk throws</h2>',
                unsafe_allow_html=True)
    st.plotly_chart(field_chart(picks), width="stretch", config={"displayModeBar": False})
    st.caption("Each line is one interception, from the line of scrimmage to the dot where the pass ended. "
               f"His offense moves left to right. Risk is the chance an average QB is intercepted on that throw, "
               f"from a model of {len(throws):,} NFL passes that uses depth, pressure, down, distance, score, and time. "
               + SOURCE)

tabs = st.tabs(["Overview", "Compare QBs", "Throw explorer", "Situations", "Risk map", "Leaderboard", "Methodology"])

# ---------- 1. overview ----------
with tabs[0]:
    in_rank = qb_id in ranked.index
    rank_txt = f"{int(ranked.loc[qb_id, 'rank'])} of {len(ranked)}" if in_rank else "Below min throws"
    epa_rank = int(ranked["epa"].rank(ascending=False)[qb_id]) if in_rank else None

    stats_row(
        card("Throws", f"{int(m['throws']):,}", f"{years[0]} to {years[1]}"),
        card("Interceptions", f"{int(m['ints'])}", f"{m['int_rate']:.2f}% of throws"),
        card("Expected INTs", f"{m['xints']:.1f}", f"{m['xint_rate']:.2f}% of throws"),
        card("INTs over expected", f"{m['ioe']:+.1f}", f"p = {m['p_value']:.3f}",
             "good" if m["ioe"] < 0 else "bad"),
        card("INT rank", rank_txt, "1 = fewest vs expected (rough)"),
        card("EPA per throw", f"{m['epa']:.3f}", f"rank {epa_rank} of {len(ranked)}" if epa_rank else ""))

    # where the INTs come from: deep throws vs everything else
    deep = me[me["air_yards"] >= 20]
    short = me[me["air_yards"] < 20]
    md, ms = summarize(deep), summarize(short)
    share = len(deep) / len(me) * 100 if len(me) else 0
    lg_share = (d["air_yards"] >= 20).mean() * 100
    stats_row(
        card("Deep throw share (20+ air yards)", f"{share:.1f}%", f"league {lg_share:.1f}%"),
        card("Deep throws: INTs over expected", f"{md['ioe']:+.1f}",
             f"{int(md['ints'])} vs {md['xints']:.1f} expected (p = {md['p_value']:.2f})",
             "good" if md["ioe"] < 0 else "bad"),
        card("Under 20 yards: INTs over expected", f"{ms['ioe']:+.1f}",
             f"{int(ms['ints'])} vs {ms['xints']:.1f} expected (p = {ms['p_value']:.2f})",
             "good" if ms["ioe"] < 0 else "bad"))
    st.write("")

    left, right = st.columns(2)
    s = me.groupby("season").apply(summarize, include_groups=False).reset_index()
    lg = d.groupby("season").apply(summarize, include_groups=False).reset_index()

    with left:
        fig = go.Figure(go.Bar(x=s["season"], y=s["ioe"],
                               marker_color=[BAD if v > 0 else GOOD for v in s["ioe"]],
                               customdata=np.stack([s["ints"], s["xints"]], axis=1),
                               hovertemplate="%{x}: %{customdata[0]:.0f} INTs vs %{customdata[1]:.1f} expected<extra></extra>"))
        fig.add_hline(y=0, line_color=GRAY)
        above = int((s["ioe"] > 0).sum())
        fig.update_layout(title=f"More INTs than expected in {above} of {len(s)} seasons",
                          yaxis_title="INTs over expected")
        plot_chart(fig, note="Red = more interceptions than expected, green = fewer. " + SOURCE)

    with right:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=s["season"], y=s["int_rate"], name=f"{qb_name} actual", mode="lines+markers", line=dict(color=ACCENT, width=3)))
        fig.add_trace(go.Scatter(x=s["season"], y=s["xint_rate"], name=f"{qb_name} expected", mode="lines+markers", line=dict(color=EXPECTED, dash="dash")))
        fig.add_trace(go.Scatter(x=lg["season"], y=lg["int_rate"], name="League", mode="lines", line=dict(color=GRAY)))
        fig.update_layout(title=f"INT rate {m['int_rate']:.2f}% vs {m['xint_rate']:.2f}% expected, {years[0]} to {years[1]}",
                          yaxis_title="INT rate (%)")
        plot_chart(fig)

    # risk vs reward: do the risky throws pay off, interceptions included?
    st.subheader("Risk vs reward: what do his risky throws produce?")
    st.caption("Every throw is put in one of 5 groups by its interception risk (each group is 20% of all NFL throws). "
               "EPA = expected points added: how much a throw changed the team's expected points. It includes interceptions, "
               "so a risky throw only shows positive value if its big gains outweigh its turnovers.")
    cuts = throws["xint"].quantile([0.2, 0.4, 0.6, 0.8]).tolist()
    band_names = ["Safest", "Low", "Medium", "High", "Riskiest"]

    def band(x):
        return pd.cut(x, [-1] + cuts + [2], labels=band_names)

    risky_me = me[me["xint"] >= cuts[3]]
    safe_me = me[me["xint"] < cuts[3]]
    risky_lg = d[d["xint"] >= cuts[3]]
    safe_lg = d[d["xint"] < cuts[3]]
    int_cost = me.loc[me["interception"] == 1, "epa"].mean()
    lg_int_cost = d.loc[d["interception"] == 1, "epa"].mean()
    stats_row(
        card("Riskiest 20% of throws", f"{len(risky_me) / max(len(me), 1) * 100:.1f}%",
             "share of his throws (league 20%)"),
        card("Value on riskiest throws", f"{risky_me['epa'].mean():+.3f}",
             f"EPA per throw, league {risky_lg['epa'].mean():+.3f}",
             "good" if risky_me["epa"].mean() > risky_lg["epa"].mean() else "bad"),
        card("Value on all other throws", f"{safe_me['epa'].mean():+.3f}",
             f"EPA per throw, league {safe_lg['epa'].mean():+.3f}",
             "good" if safe_me["epa"].mean() > safe_lg["epa"].mean() else "bad"),
        card("Cost of each interception", f"{int_cost:.2f}",
             f"EPA, league {lg_int_cost:.2f} (closer to 0 = cheaper)",
             "good" if int_cost > lg_int_cost else "bad"))

    bm = me.assign(b=band(me["xint"])).groupby("b", observed=True).agg(epa=("epa", "mean"), ir=("interception", "mean"), n=("epa", "size"))
    bl = d.assign(b=band(d["xint"])).groupby("b", observed=True).agg(epa=("epa", "mean"), ir=("interception", "mean"))
    fig = go.Figure()
    fig.add_trace(go.Bar(x=bm.index.astype(str), y=bm["epa"], name=f"{qb_name} value (EPA per throw)", marker_color=ACCENT,
                         customdata=np.stack([bm["ir"] * 100, bm["n"]], axis=1),
                         hovertemplate="%{x}: %{y:+.3f} EPA, %{customdata[0]:.1f}% INT rate on %{customdata[1]:,.0f} throws<extra></extra>"))
    fig.add_trace(go.Bar(x=bl.index.astype(str), y=bl["epa"], name="League value", marker_color=GRAY))
    fig.add_trace(go.Scatter(x=bm.index.astype(str), y=bm["ir"] * 100, name=f"{qb_name} INT rate (%)", yaxis="y2",
                             mode="lines+markers", line=dict(color=COMPARE, width=3)))
    riskiest_gap = bm["epa"].iloc[-1] - bl["epa"].iloc[-1]
    fig.update_layout(title=f"On his riskiest throws, {qb_name} adds {riskiest_gap:+.3f} EPA per throw vs the league",
                      barmode="group",
                      xaxis_title="Interception risk group", yaxis_title="EPA per throw (interceptions included)",
                      yaxis2=dict(title="INT rate (%)", overlaying="y", side="right", showgrid=False))
    plot_chart(fig, 400)
    if qb_id in dqb.index:
        q = dqb.loc[qb_id]
        lg = drop.loc["All dropbacks"]
        st.caption(f"Every dropback, 2018 to 2026 (sacks and scrambles included), {int(q['dropbacks']):,} dropbacks. All seasons, not affected by filters.")
        stats_row(
            card("Value per dropback", f"{q['epa']:+.3f}", f"EPA, league {lg['mean_league']:+.3f}",
                 "good" if q["epa"] > lg["mean_league"] else "bad"),
            card("Sack rate", f"{q['sack_rate']:.1f}%", f"league {drop.loc['Sack', 'share_league']:.1f}%",
                 "good" if q["sack_rate"] < drop.loc["Sack", "share_league"] else "bad"),
            card("Scramble rate", f"{q['scramble_rate']:.1f}%",
                 f"{q['scramble_epa']:+.3f} EPA each, league {drop.loc['Scramble', 'mean_league']:+.3f}"))
    st.write("")

    # charting check: throw quality from FTN charters (2022+)
    st.subheader("Charting check: were the throws bad? (2022 to 2026)")
    st.caption("FTN charters mark every throw that should have been intercepted (dropped INTs count, tips off a receiver's hands don't). "
               "Adjusted = compared with what's expected for throws that risky. 32 QBs with 1,000+ charted throws. All seasons, not affected by filters.")
    ch = chart[chart["qb_id"] == qb_id]
    if len(ch):
        ch = ch.iloc[0]
        lg_rate = chart["int_worthy"].sum() / chart["throws"].sum() * 100
        stats_row(
            card("INT worthy throws", f"{ch['int_worthy_rate']:.2f}%",
                 f"league {lg_rate:.2f}%, rank {int(ch['raw_rank'])} of {len(chart)} (p = {ch['raw_p_value']:.3f}, not risk adjusted)",
                 "good" if ch["int_worthy_rate"] < lg_rate else "bad"),
            card("Adjusted for throw risk", f"{ch['worthy_over_expected']:+.1f}",
                 f"{int(ch['int_worthy'])} vs {ch['expected_worthy']:.1f} expected, rank {int(ch['rank'])} (p = {ch['adj_p_value']:.2f})",
                 "good" if ch["worthy_over_expected"] < 0 else "bad"),
            card("Bad throws picked off", f"{ch['worthy_caught_pct']:.0f}%", "share of INT worthy throws that became INTs"),
            card("INTs vs expected (2022+)", f"{int(ch['ints'])} vs {ch['xints']:.1f}", "same seasons, from the model"))
    else:
        st.info("Fewer than 1,000 charted throws since 2022, so no charting check.")
    st.write("")

    # bayesian rating
    st.subheader("Bayesian INT rating")
    st.caption("True INT multiplier vs expected, with a 90% interval. 1.00 = exactly as expected. "
               "Small samples are pulled toward 1.00 so luck can't top the chart. Uses 2018 to 2026, all throws.")
    b = bayes[bayes["qb_id"] == qb_id]
    if len(b):
        b = b.iloc[0]
        stats_row(
            card("INT multiplier", f"{b['multiplier']:.2f}", "below 1 = safer than average",
                 "good" if b["high_90"] < 1 else ("bad" if b["low_90"] > 1 else "neutral")),
            card("90% interval", f"{b['low_90']:.2f} to {b['high_90']:.2f}"),
            card("Chance better than average", f"{b['prob_better_than_avg'] * 100:.0f}%"),
            card("Bayesian rank", f"{int(b['rank'])} of {len(bayes)}", "QBs with 300+ throws"))
    else:
        st.info("Fewer than 300 throws since 2018, so no Bayesian rating.")
    st.write("")
    with st.expander("Limitations"):
        st.markdown("""
1. **It can't see why a throw went wrong.** There's no public tracking data on how open the receiver was, where the ball was placed, or the play call. A bad read, a bad throw, a wrong route, and a great defensive play all look the same.
2. **"Interception worthy" charting is human judgment.** People watching film decide if a throw should have been picked. It's the best public measure of throw quality, but charters can disagree, and it only starts in 2022.
3. **"Expected" is based on the throws he chose to make.** Throw depth, direction, and getting hit are partly the QB's own choices, so "average for his throws" is not proof those were good choices.
4. **Single seasons are mostly noise.** Beating your expected INTs one year barely predicts the next (correlation 0.13). Trust multi season totals.
5. **Many splits are shown here.** After correcting for multiple tests, none of Josh Allen's results are statistically significant.
""")

# ---------- 2. compare ----------
with tabs[1]:
    others = [x for x in labels if x != qb_name]
    pick2 = st.selectbox("Compare with", others, index=others.index("Patrick Mahomes") if "Patrick Mahomes" in others else 0)
    id2 = qb_list[qb_list["qb"] == pick2]["qb_id"].iloc[0]
    m2 = summarize(d[d["qb_id"] == id2])

    rows = [("Throws", "throws", "{:,.0f}"), ("Interceptions", "ints", "{:.0f}"), ("Expected INTs", "xints", "{:.1f}"),
            ("INTs over expected", "ioe", "{:+.1f}"), ("Over expected per 100 throws", "ioe_per_100", "{:+.2f}"),
            ("INT rate (%)", "int_rate", "{:.2f}"), ("Expected INT rate (%)", "xint_rate", "{:.2f}"),
            ("EPA per throw", "epa", "{:.3f}"), ("Avg air yards", "adot", "{:.2f}"), ("p-value", "p_value", "{:.3f}")]
    table = pd.DataFrame({"Metric": [r[0] for r in rows],
                          qb_name: [r[2].format(m[r[1]]) for r in rows],
                          pick2: [r[2].format(m2[r[1]]) for r in rows],
                          "League": [r[2].format(league[r[1]]) if r[1] not in ("throws", "ints", "xints", "ioe", "p_value") else "" for r in rows]})
    left, right = st.columns([1.15, 1.2])
    with left:
        st.dataframe(table, hide_index=True, width="stretch", height=390)
    with right:
        fig = go.Figure()
        for name, qid, color in [(qb_name, qb_id, ACCENT), (pick2, id2, COMPARE)]:
            s = d[d["qb_id"] == qid].groupby("season").apply(summarize, include_groups=False).reset_index()
            fig.add_trace(go.Scatter(x=s["season"], y=s["ioe_per_100"], name=name, mode="lines+markers", line=dict(color=color, width=3)))
        fig.add_hline(y=0, line_color=GRAY)
        safer = qb_name if m["ioe_per_100"] < m2["ioe_per_100"] else pick2
        fig.update_layout(title=f"{safer} has fewer INTs than expected per 100 throws "
                                f"({m['ioe_per_100']:+.2f} vs {m2['ioe_per_100']:+.2f})",
                          yaxis_title="INTs over expected per 100 throws")
        plot_chart(fig, 390)

    # by depth
    fig = go.Figure()
    depth_rows = {}
    for name, qid, color in [(qb_name, qb_id, ACCENT), (pick2, id2, COMPARE)]:
        dd = d[d["qb_id"] == qid].groupby("depth", observed=True).apply(summarize, include_groups=False).reset_index()
        fig.add_trace(go.Bar(x=dd["depth"].astype(str), y=dd["ioe_per_100"], name=name, marker_color=color))
        depth_rows[name] = dd.set_index(dd["depth"].astype(str))["ioe_per_100"]
    fig.add_hline(y=0, line_color=GRAY)
    gaps = (depth_rows[qb_name] - depth_rows[pick2]).dropna()
    widest = gaps.abs().idxmax() if len(gaps) else None
    title = (f"The biggest difference is on {widest} yard throws ({gaps[widest]:+.2f} per 100 for {qb_name})"
             if widest else "INTs over expected per 100 throws, by throw depth")
    fig.update_layout(title=title, barmode="group", xaxis_title="Air yards", yaxis_title="INTs over expected per 100 throws")
    plot_chart(fig)

# ---------- 3. throw explorer ----------
with tabs[2]:
    ints = me[me["interception"] == 1].copy()
    st.caption("Each interception with the model's risk for that throw. Low risk INTs (routine throws that still got picked) "
               "are the ones most worth checking on film. This data can't say whether the cause was the read, the throw, a tip, or the receiver.")
    lg_ints = d[d["interception"] == 1]
    stats_row(
        card("Interceptions", f"{len(ints)}"),
        card("Low risk INTs", f"{(ints['xint'] < LOW_CUT).mean() * 100:.0f}%",
             f"league {(lg_ints['xint'] < LOW_CUT).mean() * 100:.0f}% (risk under 1.5%)"),
        card("Arm punts and heaves", f"{ints['low_cost'].mean() * 100:.0f}%", f"league {lg_ints['low_cost'].mean() * 100:.0f}%"),
        card("Avg risk on his INTs", f"{ints['xint'].mean() * 100:.1f}%", f"league {lg_ints['xint'].mean() * 100:.1f}%"))

    sort = st.radio("Sort", ["Most surprising (lowest risk) first", "Most expected (highest risk) first", "Most recent first"], horizontal=True)
    if sort.startswith("Most surprising"):
        ints = ints.sort_values("xint")
    elif sort.startswith("Most expected"):
        ints = ints.sort_values("xint", ascending=False)
    else:
        ints = ints.sort_values(["game_date"], ascending=False)

    def field_pos(y):
        return f"own {100 - int(y)}" if y > 50 else (f"opp {int(y)}" if y < 50 else "50")

    show = pd.DataFrame({
        "Date": ints["game_date"], "Opp": ints["opponent"],
        "Situation": [f"{int(dn)} & {int(yt)}, {field_pos(yl)}" for dn, yt, yl in zip(ints["down"], ints["ydstogo"], ints["yardline_100"])],
        "Air yards": ints["air_yards"].astype(int), "Location": ints["pass_location"],
        "Pressured": ints["was_pressure"].map({True: "Yes", False: "No"}).fillna("n/a"),
        "INT risk": (ints["xint"] * 100).round(1).astype(str) + "%",
        "Charted INT worthy": ints["int_worthy"].map({True: "Yes", False: "No (tip, drop, or great play)"}).fillna("n/a (before 2022)"),
        "Play": ints["play_desc"]})
    st.dataframe(show, hide_index=True, width="stretch", height=460)

    # risk distribution
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=lg_ints["xint"] * 100, histnorm="percent", name="League INTs", marker_color=GRAY, opacity=0.6, xbins=dict(size=1)))
    fig.add_trace(go.Histogram(x=me.loc[me["interception"] == 1, "xint"] * 100, histnorm="percent", name=qb_name, marker_color=ACCENT, opacity=0.75, xbins=dict(size=1)))
    low_share = (ints["xint"] < LOW_CUT).mean() * 100
    fig.update_layout(barmode="overlay",
                      title=f"{low_share:.0f}% of {qb_name}'s interceptions came on low risk throws "
                            f"(league {(lg_ints['xint'] < LOW_CUT).mean() * 100:.0f}%)",
                      xaxis_title="Model INT risk on the throw (%)", yaxis_title="% of interceptions")
    plot_chart(fig)

# ---------- 4. situations ----------
with tabs[3]:
    st.caption("Yellow = actual INT rate, gray = what the model expects for the same throws. "
               "Yellow taller than gray = more interceptions than expected in that situation.")

    def situation_chart(col, order, title):
        if me[col].notna().sum() == 0:   # e.g. rookies: pressure and coverage data stop in 2025
            return go.Figure().update_layout(title=f"{title}: no data for {qb_name} in these seasons")
        g = me.groupby(col, observed=True).apply(summarize, include_groups=False).reindex(order).dropna(subset=["throws"])
        fig = go.Figure()
        fig.add_trace(go.Bar(x=g.index.astype(str), y=g["int_rate"], name="Actual", marker_color=ACCENT,
                             customdata=g["throws"], hovertemplate="%{x}: %{y:.2f}% on %{customdata:,.0f} throws<extra></extra>"))
        fig.add_trace(go.Bar(x=g.index.astype(str), y=g["xint_rate"], name="Expected", marker_color=EXPECTED))
        gap = g["int_rate"] - g["xint_rate"]
        worst = gap.abs().idxmax() if len(gap) else None
        if worst is not None:
            title = f"{title}: biggest difference is {worst} ({gap[worst]:+.2f} points vs expected)"
        fig.update_layout(title=title, barmode="group", yaxis_title="INT rate (%)")
        return fig

    me = me.copy()
    me["down_lbl"] = me["down"].map({1: "1st", 2: "2nd", 3: "3rd", 4: "4th"})
    me["pressure_lbl"] = me["was_pressure"].map({True: "Pressured", False: "Clean pocket"})
    me["cov_lbl"] = me["man_zone"].map({"MAN_COVERAGE": "Man", "ZONE_COVERAGE": "Zone"})
    me["score_lbl"] = pd.cut(me["score_differential"], [-99, -9, -1, 0, 8, 99],
                             labels=["Down 9+", "Down 1 to 8", "Tied", "Up 1 to 8", "Up 9+"])
    me["time_lbl"] = np.where(me["half_seconds_remaining"] <= 120, "Last 2 min of half", "Rest of game")

    a, b2 = st.columns(2)
    with a: plot_chart(situation_chart("down_lbl", ["1st", "2nd", "3rd", "4th"], "By down"), 330)
    with b2: plot_chart(situation_chart("score_lbl", ["Down 9+", "Down 1 to 8", "Tied", "Up 1 to 8", "Up 9+"], "By score"), 330)
    a, b2 = st.columns(2)
    with a: plot_chart(situation_chart("pressure_lbl", ["Clean pocket", "Pressured"], "By pressure"), 330,
                 note="Pressure data covers 2018 to 2025. " + SOURCE)
    with b2: plot_chart(situation_chart("cov_lbl", ["Man", "Zone"], "By coverage"), 330,
                  note="Coverage data covers 2018 to 2025. " + SOURCE)
    plot_chart(situation_chart("time_lbl", ["Rest of game", "Last 2 min of half"], "By time"), 330)

# ---------- 5. risk map ----------
with tabs[4]:
    st.caption("The field from the QB's view: rows are how far the ball traveled, columns are where it went.")
    metric = st.radio("Show", ["INTs over expected per 100 throws", "INT rate (%)", "Share of throws (%)"], horizontal=True)
    depth_order = ["30+", "20 to 29", "10 to 19", "1 to 9", "Behind LOS"]
    loc_order = ["left", "middle", "right"]

    def grid(data):
        g = data.groupby(["depth", "pass_location"], observed=True).apply(summarize, include_groups=False)
        if metric.startswith("INTs over"):
            v = g["ioe_per_100"]
        elif metric.startswith("INT rate"):
            v = g["int_rate"]
        else:
            v = g["throws"] / g["throws"].sum() * 100
        z = v.unstack().reindex(index=depth_order, columns=loc_order)
        n = g["throws"].unstack().reindex(index=depth_order, columns=loc_order)
        return z, n

    zq, nq = grid(me)
    if metric.startswith("INTs over"):
        cell = zq.stack().idxmax()
        st.markdown(f"#### {qb_name}'s most interception prone zone: {cell[0]} air yards, {cell[1]} "
                    f"({zq.stack().max():+.2f} over expected per 100 throws)")
    left, right = st.columns(2)
    for col, data, title in [(left, me, qb_name), (right, d, "League")]:
        z, n = grid(data)
        diverging = metric.startswith("INTs over")
        lim = np.nanmax(np.abs(z.values)) if diverging else None
        fig = go.Figure(go.Heatmap(
            z=z.values, x=["Left", "Middle", "Right"], y=depth_order,
            colorscale=[[0, GOOD], [0.5, PANEL], [1, BAD]] if diverging else [[0, PANEL], [1, ACCENT]],
            zmid=0 if diverging else None, zmin=-lim if diverging else None, zmax=lim if diverging else None,
            text=[[f"{v:+.2f}" if diverging else f"{v:.1f}" for v in row] for row in z.values],
            texttemplate="%{text}", textfont=dict(size=15), customdata=n.values,
            hovertemplate="%{y}, %{x}: %{z:.2f} (%{customdata:,.0f} throws)<extra></extra>", showscale=False))
        fig.update_layout(title=title)
        fig.update_yaxes(title="Air yards", autorange="reversed")   # deep throws at the top
        with col:
            plot_chart(fig, 420, note="Green = fewer interceptions than expected, red = more. " + SOURCE
                 if diverging else SOURCE)

# ---------- 6. leaderboard ----------
with tabs[5]:
    st.caption(f"QBs with at least {min_throws:,} throws in the selected seasons.")
    r = ranked.copy()
    r["selected"] = r.index == qb_id
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r["ioe_per_100"], y=r["epa"], mode="markers+text",
                             text=[q.split(" ")[-1] for q in r["qb"]], textposition="top center",
                             textfont=dict(size=10, color="#A3A29E"),
                             marker=dict(size=[16 if s else 9 for s in r["selected"]],
                                         color=[ACCENT if s else COMPARE for s in r["selected"]], opacity=0.85),
                             customdata=np.stack([r["qb"], r["throws"], r["ints"], r["xints"]], axis=1),
                             hovertemplate="%{customdata[0]}<br>%{customdata[1]:,.0f} throws, %{customdata[2]:.0f} INTs vs %{customdata[3]:.1f} expected<extra></extra>"))
    fig.add_vline(x=0, line_color=GRAY, line_dash="dash")
    if qb_id in r.index:
        epa_rk = int(r["epa"].rank(ascending=False)[qb_id])
        lb_title = (f"{qb_name} ranks {int(r.loc[qb_id, 'rank'])} of {len(r)} in INTs over expected "
                    f"and {epa_rk} of {len(r)} in EPA per throw")
    else:
        lb_title = "Interceptions over expected vs value per throw"
    fig.update_layout(title=lb_title, xaxis_title="INTs over expected per 100 throws (left = safer)",
                      yaxis_title="EPA per throw (up = more value)", showlegend=False)
    plot_chart(fig, 520)

    # bayesian forest plot
    bb = bayes.sort_values("multiplier")
    pick = pd.concat([bb.head(12), bb.tail(8), bb[bb["qb_id"] == qb_id]]).drop_duplicates("qb_id").sort_values("multiplier", ascending=False)
    names_map = throws.drop_duplicates("qb_id").set_index("qb_id")["qb"]
    pick["name"] = pick["qb_id"].map(names_map).fillna(pick["qb"])
    fig = go.Figure(go.Scatter(
        x=pick["multiplier"], y=pick["name"], mode="markers",
        marker=dict(size=10, color=[ACCENT if i == qb_id else COMPARE for i in pick["qb_id"]]),
        error_x=dict(type="data", symmetric=False, array=pick["high_90"] - pick["multiplier"],
                     arrayminus=pick["multiplier"] - pick["low_90"], color="#6E6D69"),
        hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    fig.add_vline(x=1, line_color=GRAY, line_dash="dash")
    n_safer = int((bayes["high_90"] < 1).sum())
    n_worse = int((bayes["low_90"] > 1).sum())
    fig.update_layout(title=f"Only {n_safer} of {len(bayes)} QBs are clearly safer than expected and {n_worse} clearly worse "
                            f"(90% interval excludes 1.00)",
                      xaxis_title="INT multiplier vs expected (left = safer)")
    plot_chart(fig, 620, note="Best 12, worst 8 and the selected QB, with 90% intervals. " + SOURCE)

    st.subheader("Charting check leaderboard (2022 to 2026)")
    cb = chart[["rank", "qb", "throws", "int_worthy", "int_worthy_rate", "expected_worthy", "worthy_over_expected", "adj_p_value", "worthy_caught_pct"]].copy()
    cb = cb.round({"int_worthy_rate": 2, "expected_worthy": 1, "worthy_over_expected": 1, "adj_p_value": 3, "worthy_caught_pct": 1})
    cb.columns = ["Rank", "QB", "Charted throws", "INT worthy", "INT worthy %", "Expected (risk adjusted)",
                  "Over expected", "p-value", "% picked off"]
    st.dataframe(cb, hide_index=True, width="stretch")

    st.subheader("Expected interceptions leaderboard")
    board = r[["rank", "qb", "team", "throws", "ints", "xints", "ioe", "ioe_per_100", "epa", "p_value"]].copy()
    board = board.round({"xints": 1, "ioe": 1, "ioe_per_100": 2, "epa": 3, "p_value": 3})
    board.columns = ["Rank", "QB", "Team", "Throws", "INTs", "Expected INTs", "INTs over expected",
                     "Over expected per 100", "EPA per throw", "p-value"]
    st.dataframe(board, hide_index=True, width="stretch")

# ---------- 7. how the model works ----------
with tabs[6]:
    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("""
#### The idea
Raw interception counts punish QBs who throw a lot or throw deep. This model asks a fairer question:
**how often would an average QB be intercepted on the exact same throw?** Summing that probability over
a QB's throws gives his **expected interceptions**. Actual minus expected is **interceptions over expected**.

#### The data
- Every NFL pass from 2018 to 2026 from nflverse play by play, cleaned with SQL in DuckDB
- Sacks, spikes, and two point tries removed
- Pressure and coverage data (2018 to 2025) joined in for the deep dive model

#### The model
- **Features:** air yards, pass location, QB hit, shotgun, no huddle, down, distance, field position,
  score, time left, win probability. No QB identity, so it describes an average QB.
- **Models:** logistic regression baseline and XGBoost, trained on 2018 to 2024 and tested on 2025 and 2026
- **No leakage:** every throw is scored by a model that never saw its game (5 fold cross validation grouped by game)
- **Significance:** a z test on actual minus expected, using the variance of the summed probabilities
- **Bayesian ratings:** Poisson likelihood with a Gamma prior fit across 94 QBs, so small samples shrink toward average

#### Limitations
- No player tracking: the model can't see receiver separation or ball placement
- The model measures interceptions given the situation, not decision quality: it can't tell a bad read from a bad break
- Tipped passes and drops that become interceptions count the same as bad throws (the charting check on the Overview tab separates them, from 2022 on)
- An AUC near 0.72 is normal here: much of an interception is unpredictable from public data
- Air yards, pass location, and QB hits are partly the QB's own choices, so "expected" means expected for the throws he chose to make
- Many splits are tested on this dashboard, so a few results near p = 0.05 will show up by chance
- Adding weather, home field, and opponent defense strength barely changes anything (Allen: 114.1 to 114.9 expected, same rank; rank correlation 0.993)
""")
    with right:
        mt = metrics.copy()
        mt["auc"] = mt["auc"].map(lambda v: "n/a" if v == 0.5 else f"{v:.3f}")
        mt.columns = ["Model", "AUC", "Brier score", "Expected INTs", "Actual INTs"]
        st.markdown("#### Test set results (2025 and 2026)")
        st.dataframe(mt.round({"Brier score": 4, "Expected INTs": 1, "Actual INTs": 0}), hide_index=True, width="stretch")

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 8], y=[0, 8], mode="lines", line=dict(color=GRAY, dash="dash"), name="Perfect"))
        fig.add_trace(go.Scatter(x=cal["pred"], y=cal["actual"], mode="lines+markers", line=dict(color=ACCENT, width=3), name="XGBoost"))
        top_bin = cal.iloc[-1]
        cal_title = ("Well calibrated; the riskiest throws are slightly overpredicted"
                     if top_bin["actual"] < top_bin["pred"] else "Well calibrated across risk levels")
        fig.update_layout(title=cal_title, xaxis_title="Predicted INT rate (%)", yaxis_title="Actual INT rate (%)")
        plot_chart(fig, 330, note="Test seasons 2025 and 2026. " + SOURCE)

        nice = {"air_yards": "Air yards", "air_sq": "Air yards (squared)", "loc_middle": "Thrown to middle",
                "down": "Down", "time_to_throw": "Time to throw", "pressure": "Pressure", "ydstogo": "Yards to go",
                "wp": "Win probability", "score_differential": "Score", "half_seconds_remaining": "Time left in half",
                "yardline_100": "Field position", "qb_hit": "QB hit", "shotgun": "Shotgun", "box": "Defenders in box",
                "rushers": "Pass rushers", "man": "Man coverage", "loc_left": "Thrown left", "loc_right": "Thrown right",
                "no_huddle": "No huddle"}
        st.markdown("#### Is it a skill or luck? (year to year correlation)")
        stt = stab[["metric", "year_to_year_r", "p_value", "pairs"]].round(3)
        stt["p_value"] = [("<0.001" if v < 0.001 else f"{v:.3f}") for v in stab["p_value"]]
        stt.columns = ["Metric", "Correlation (r)", "p-value", "QB season pairs"]
        st.dataframe(stt, hide_index=True, width="stretch")
        st.caption("INTs over expected barely repeats from season to season, so single seasons are mostly luck. "
                   "How risky a QB's throws are does repeat.")

        st.markdown("#### Does the answer depend on modeling choices? (Josh Allen)")
        sn = sens[["check", "allen_expected", "ints_over_expected", "p_value"]].round(2)
        sn.columns = ["Check", "Expected INTs (actual 114)", "Over expected", "p-value"]
        st.dataframe(sn, hide_index=True, width="stretch")
        st.caption("Compared only with starters he looks slightly worse (+4.6), but no version is close to significant.")

        st.markdown("#### Josh Allen tests after a Holm correction")
        ht = holm[["test", "p_value", "holm_p"]].round(3)
        ht.columns = ["Test", "p-value", "Corrected p-value"]
        st.dataframe(ht, hide_index=True, width="stretch", height=300)
        st.caption("Running 16 tests makes a few look significant by chance. After correcting, none are.")

        sh = shap.head(10).iloc[::-1]
        fig = go.Figure(go.Bar(x=sh["mean_abs_shap"], y=[nice.get(f, f.replace("cov_", "Coverage: ")) for f in sh.iloc[:, 0]],
                               orientation="h", marker_color=ACCENT))
        top_feat = nice.get(shap.iloc[0, 0], shap.iloc[0, 0])
        fig.update_layout(title=f"{top_feat} drives interception risk the most", xaxis_title="Mean |SHAP value|")
        plot_chart(fig, 380, note="Pressure and coverage model, 2018 to 2025. " + SOURCE)

st.divider()
st.caption("Data: nflverse play by play, 2018 to 2026, with FTN charting from 2022. "
           "Model: XGBoost expected interception probability, 5 fold cross validation grouped by game. "
           "Built by Ayaan Zaheer. [Source code on GitHub](https://github.com/ayaanzaheer/qb-interception-analysis)")
