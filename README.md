# Is Josh Allen's Interception Problem Real?

[![Live demo](https://img.shields.io/badge/Live_demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://qb-interceptions.streamlit.app/) ![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![SQL](https://img.shields.io/badge/SQL_%28DuckDB%29-FFF000?logo=duckdb&logoColor=black) ![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![XGBoost](https://img.shields.io/badge/XGBoost-337AB7) ![Tableau](https://img.shields.io/badge/Tableau-E97627?logo=tableau&logoColor=white)

Josh Allen has a reputation for risky throws and turnovers. This project asks a fairer question: **given the kinds of throws he attempts, does Allen throw more or fewer interceptions than an average NFL quarterback would?**

To answer it, I built an interception probability model on every NFL pass from 2018 to 2026 and ranked 41 quarterbacks by **interceptions over expected**. The Streamlit dashboard works for any QB.

**Live dashboard:** [qb-interceptions.streamlit.app](https://qb-interceptions.streamlit.app/)

**Tech stack:** Python, SQL (DuckDB), pandas, scikit-learn, XGBoost, SHAP, SciPy, Streamlit, Tableau

## The answer

**About average, leaning slightly worse, and the data cannot say why.** Every check below points the same way, and none of the differences are statistically significant. Two independent measures:

| Measure | Josh Allen | What it says |
| --- | --- | --- |
| Interceptions vs model expectation (2018 to 2026) | 114 vs 114.1 expected | Exactly average for his situations |
| Bayesian INT rating (shrinks noisy rankings) | 1.00, 90% interval 0.87 to 1.13 | Average; his true rank could be anywhere in the middle |
| Throws charters marked "interception worthy" (2022 to 2026) | 4.13% vs 3.45% league, 27th of 32 (p = 0.049) | More bad balls than most starters, but not significant after correcting for multiple tests |
| Same, adjusted for how risky each throw was | 116 vs 107.2 expected, 28th of 32 (p = 0.38) | Leans worse, but within normal variation |

The charting data answers a question the model can't: are his interceptions bad throws, or just bad luck? Defenders caught 50.9% of his interception worthy throws (league 50.4%), so his total is not inflated or hidden by luck. He does throw more interception worthy balls than most QBs, but most of that gap comes from attempting riskier throws; after adjusting for throw risk the difference is no longer statistically significant. See the [charting check](#charting-check-ftn-2022-to-2026) below.

**A pattern worth noting (not proof):** Allen throws 20+ yards downfield more than all but 4 of 41 QBs. On those deep throws he is slightly above expected (45 vs 40.6), and on throws under 20 yards he is slightly below (69 vs 73.5), which cancels out. Neither gap is statistically significant (p = 0.47 and 0.60). The model controls for the situation, not for receiver separation or ball placement, so it can say his interceptions are about average for the throws he attempts, but it cannot judge his decision making.

| | Josh Allen (2018 to 2026) |
| --- | --- |
| Throws | 5,028 |
| Actual interceptions | 114 |
| Expected interceptions | 114.1 |
| Interceptions over expected | -0.1 (rank 26 of 41) |
| p-value | 0.996 (no real difference from average) |
| EPA per throw | 0.192 (rank 10 of 41) |

- **Volume explains part of the reputation.** Allen throws a lot, so his raw total is high, but his interception rate (2.27%) matches the league rate (2.28%).
- **He throws deep more often than most** (14.2% of throws are 20+ air yards vs 11.7% league wide, 5th of 41). On intermediate throws (10 to 19 yards) he is clearly safer than expected (32 vs 37.1).
- **His aggressiveness also creates value.** His EPA per throw ranks 10th of 41 QBs, interceptions included.
- **Season to season it swings.** His 2024 MVP season was his best (6 interceptions vs 12.4 expected, p = 0.06). This season he is running hot again (14 vs 9.5 expected through Dec 20, p = 0.13). Neither is outside normal luck.

### What this project can and can't tell you

These limits come from the public data, not from the code, and no model can get around them.

1. **It can't see why a throw went wrong.** Public data has no player tracking, so there is no record of how open the receiver was, where the ball was placed, or what the play call was. A bad read, a bad throw, a receiver running the wrong route, and a great play by the defender all look the same. So this project can say how often Allen is intercepted, but not whether it's because of his decisions.
2. **The "interception worthy" charting is human judgment.** People watching film decide whether each throw should have been intercepted. It's the best public measure of throw quality, but two charters can disagree on the same throw, and it only exists from 2022 on.
3. **"Expected" is based on the throws he chose to make.** The model knows how deep each throw went, where it went, and whether he got hit. Those are partly his own choices: throwing deep is a decision, and holding the ball too long gets you hit. So "average for his throws" means average given the throws he decided to attempt, not proof that those were good choices.

### Robustness check: weather, home field, and opponent defense

The main model only knows the game situation. Buffalo plays more outdoor, cold, and windy games than most teams (Allen: 86% of throws outdoors vs 70% league, average wind 7.7 vs 5.3 mph, 56 vs 63 degrees), and opponents differ in how often they intercept passes. `src/robustness_check.py` refits the model with temperature, wind, outdoors, home or away, and the opponent's interception rate in its other games that season.

| | Main model | With weather, home, opponent |
| --- | --- | --- |
| AUC (out of fold, all seasons) | 0.727 | 0.731 |
| Josh Allen expected INTs | 114.1 | 114.9 |
| Josh Allen rank | 26th of 41 (p = 0.996) | 26th of 41 (p = 0.93) |
| Rank correlation across all 41 QBs | | 0.993 |

The answer does not change. Weather and opponent strength barely move anyone's ranking.

### Sensitivity checks: do modeling choices change the answer?

`src/sensitivity_checks.py` reruns the key number with different choices:

| Check | Allen expected INTs (actual: 114) | Over expected | p-value |
| --- | --- | --- | --- |
| Main model | 114.1 | -0.1 | 1.00 |
| Allen left out of his own baseline | 113.5 | +0.5 | 0.96 |
| Season added to the model (league trends) | 113.7 | +0.3 | 0.98 |
| Baseline built only from starters (200+ throws that season) | 109.4 | +4.6 | 0.66 |
| Resampling whole games instead of single throws (5,000 bootstrap samples) | 90% interval -16.7 to +16.6 | -0.1 | 1.00 |

- **Compared only with starters, Allen looks slightly worse** (about 5 more INTs than expected over 9 seasons), because backups throw riskier passes than their situations suggest. Still well within normal variation.
- **The model is accurate across throw depths** (within 1.2% of actual at every depth) **and seasons** (within 5.4% every season), so the deep vs short splits and early seasons are not distorted.
- **Throws in the same game share a defense, weather, and score,** so I resampled whole games. The uncertainty is about the same as the simple test, so the p-values hold up.

### Is beating your expected INTs a real skill?

If a QB who beats his expected interceptions one season also does it the next, it's a skill. If not, it's mostly luck. I checked every QB with 300+ throws in back to back seasons (163 pairs):

| Year to year correlation | r | p-value |
| --- | --- | --- |
| INTs over expected per 100 throws | 0.13 | 0.09 |
| Raw interception rate | 0.14 | 0.07 |
| Expected interception rate (how risky his throws are) | 0.36 | < 0.001 |
| Interception worthy throw rate (charting, 76 pairs) | 0.21 | 0.07 |

**One season of interceptions over expected says very little about the next.** What QBs do repeat is how risky their throws are (r = 0.36). That explains why Allen swings from 6 INTs vs 12.4 expected in 2024 to 14 vs 9.5 in 2026, and why multi season totals and the Bayesian ratings are the numbers to trust, not single seasons.

### Correcting for multiple tests

Running many tests makes a few look significant by chance. I applied a Holm correction to the 16 Allen tests in this project (career, deep, short, arm punts removed, weather model, both charting tests, and each season). **None are significant after the correction.** The closest, the raw charting result (p = 0.049), becomes p = 0.78. The full table is in `results/allen_tests_holm.csv`.

### Risk vs reward

Every throw was split into 5 equal groups by its interception risk. Value is EPA (expected points added), which includes the points lost on interceptions.

| 2018 to 2026 | Josh Allen | League |
| --- | --- | --- |
| Share of throws in the riskiest 20% | 20.4% | 20% |
| EPA per throw, riskiest 20% | +0.314 | +0.280 |
| EPA per throw, all other throws | +0.161 | +0.087 |
| EPA lost per interception | -3.17 | -3.63 |

- **His riskiest throws gained more value on average than his other throws, interceptions included,** and slightly more than the league's riskiest throws (24th of 41, so middle of the pack).
- **His biggest edge is on his routine throws** (+0.161 vs +0.087), not on his gambles.
- **His interceptions cost less than average,** partly because more of them are arm punts and end of half heaves.
- This describes what happened on these throws; it does not show what would have happened if he had thrown somewhere else.

**Every dropback, not just throws.** Playing it safe can also mean taking a sack or scrambling, so I compared all of his dropbacks (`results/dropbacks.csv`):

| Dropback outcome, 2018 to 2026 | Allen share | Allen EPA | League share | League EPA |
| --- | --- | --- | --- | --- |
| Riskiest 20% of throws | 17.9% | +0.314 | 17.8% | +0.280 |
| All other throws | 69.6% | +0.161 | 71.2% | +0.087 |
| Scramble | 7.6% | +0.629 | 4.7% | +0.410 |
| Sack | 5.0% | -1.324 | 6.4% | -1.440 |
| **All dropbacks** | | **+0.150** | | **+0.039** |

He takes fewer sacks than average and scrambles more often and better, so his value per dropback (+0.150) is almost 4 times the league's.

### What about arm punts?

Some interceptions barely hurt the team. On 3rd and 10+ from your own side of the field, a deep incompletion means a punt anyway, so an interception there costs about as much as a punt (an "arm punt"). End of half heaves work the same way.

| | Josh Allen | League |
| --- | --- | --- |
| 3rd and 10+ on own side, thrown 20+ yards | 31.5% | 18.2% |
| Share of INTs that were arm punts or heaves | 7.0% (8 of 114) | 4.6% |

Allen arm punts far more often than most QBs, so some of his reputation comes from interceptions that cost very little. With those throws removed, he threw **106 interceptions vs 109.3 expected** (p = 0.75). The answer doesn't change: his interceptions are about average for the throws he makes. The dashboard has a checkbox to leave these throws out for any QB.

![Allen by season](images/allen_by_season.png)

![Risk vs reward](images/risk_vs_reward.png)

## Going deeper

### Pressure and coverage

I joined play by play with pressure, time to throw, pass rushers, and defensive coverage data (2018 to 2025).

| 2018 to 2025 | Josh Allen | League |
| --- | --- | --- |
| Pressured on | 27.1% of throws | 27.4% |
| INT rate when pressured | 2.88% | 3.18% |
| INT rate vs zone coverage | 2.17% | 2.35% |
| Tight window throws (NGS aggressiveness), 2025 | 11.3% | 15.2% |

- **Allen is better than average under pressure and against zone.**
- **He throws deep, but not into tight windows more than most.** His intended air yards are above average almost every season, but Next Gen Stats shows his share of throws into tight coverage is usually at or below league average.
- **Adding pressure and coverage barely improved the model** (AUC 0.720 to 0.725 on 2024 and 2025). Situation already captures most of what is predictable; the rest of an interception comes down to ball placement, the defender, and tips. With the richer model, Allen threw 100 INTs vs 102.3 expected from 2018 to 2025.

### Which INTs were most surprising? (SHAP)

SHAP breaks each prediction into how much each feature pushed the risk up or down. Air yards dominate, followed by throwing to the middle of the field, down, time to throw, and pressure.

![SHAP importance](images/shap_importance.png)

Allen's most "unexpected" interceptions were short, clean pocket throws the model rated under 1% risk: the ones most worth checking on film. His most "expected" ones were deep shots under pressure or end of half heaves. The notebook lists both with play descriptions, so they can be checked against film.

![SHAP example](images/shap_allen_example.png)

### Bayesian QB ratings

Raw rankings let small samples win by luck. A Bayesian model (Poisson likelihood with a Gamma prior, fit to 94 QBs with 300+ throws) estimates each QB's true **INT multiplier** with a 90% interval:

- Real QB differences exist but are small: true multipliers vary by about 0.14 around 1.0.
- **Josh Allen: 1.00 (90% interval 0.87 to 1.13).** A 51% chance he is better than average. As average as it gets.
- Only a handful of QBs are clearly different from average (90% interval entirely above or below 1.0). Better: Aaron Rodgers (0.71), Russell Wilson (0.80), Tom Brady (0.85), Patrick Mahomes (0.87). Worse: Jameis Winston (1.24), Sam Darnold (1.17).

![Bayesian ratings](images/bayes_ratings.png)

### Charting check (FTN, 2022 to 2026)

The model only sees the situation, not how open the receiver was or where the ball was thrown. To get closer to throw quality, I joined [FTN charting data](https://github.com/nflverse/nflverse-data) (via nflverse), where charters watch every throw and mark ones that should have been intercepted. Dropped interceptions count; tipped balls off a receiver's hands don't.

| 2022 to 2026, 32 QBs with 1,000+ charted throws | Josh Allen | League |
| --- | --- | --- |
| Interception worthy throws | 116 of 2,806 (4.13%) | 3.45% |
| Rank (1 = fewest) | 27th of 32, p = 0.049 | |
| Expected, given how risky each throw was | 107.2 | |
| Situation adjusted rank | 28th of 32, p = 0.38 | |
| Interception worthy throws actually picked off | 50.9% | 50.4% |
| Interceptions vs model expectation | 67 vs 62.3 | |

- **Raw, he throws more interception worthy balls than almost every starter,** and that gap is statistically significant.
- **Adjusted for throw risk, the gap shrinks to about 9 throws over 5 seasons and is no longer significant.** Riskier throws are more often interception worthy for everyone, so part of the raw gap is the kind of throws he attempts.
- **Season to season:** his 2024 MVP season was clean (2.66% vs 3.06% league); 2022 was his worst (5.72% vs 4.63%).
- Charting is human judgment, so it measures throw quality more directly than the model but is not perfect either.

## Data

- Source: [nflverse](https://github.com/nflverse/nflverse-data) play by play, participation (pressure and coverage), and Next Gen Stats data (free, public)
- 164,719 pass attempts from 2018 to 2026 (2026 through Dec 20), regular season and playoffs
- FTN charting data (2022 to 2026) for interception worthy throws, via nflverse (CC BY SA 4.0)
- Temperature, wind, roof, and home team from play by play for the robustness check
- Removed sacks, spikes, and two point tries
- Cleaned with SQL in DuckDB (`src/build_dataset.py`)

## Method

1. **Features:** only things known before the ball lands: air yards, QB hit, shotgun, no huddle, down, distance, field position, score, time left, win probability, and pass location. No QB identity, so the model describes an average QB making the same throw.
2. **Models:** logistic regression baseline and XGBoost, trained on 2018 to 2024 and tested on 2025 and 2026.
3. **Expected interceptions:** every throw gets a probability from a model that never saw its game (5 fold cross validation grouped by game). A QB's expected total is the sum of those probabilities.
4. **Significance:** the gap between actual and expected is tested with a z test, using the variance of the sum of the throw probabilities.

| Model | AUC (2025 to 2026 test) | Brier score |
| --- | --- | --- |
| Baseline (league average) | n/a | 0.02203 |
| Logistic regression | 0.712 | 0.02168 |
| XGBoost | 0.716 | 0.02173 |

Both models predict well calibrated totals: 755.5 expected vs 738 actual interceptions in the test seasons. An AUC around 0.71 is normal here, because most interceptions depend on things play by play data cannot see.

![Calibration](images/calibration.png)

## Dashboard

[Live here](https://qb-interceptions.streamlit.app/). Pick any QB and season range:

- **Overview:** actual vs expected interceptions, deep vs short throws, risk vs reward, the charting check, season trends, and the Bayesian rating
- **Compare QBs:** two QBs side by side on every metric, by season and by throw depth
- **Throw explorer:** every interception with its model risk, whether charters marked it interception worthy, and the play description, from most surprising to most expected
- **Situations:** actual vs expected by down, score, pressure, coverage, and time
- **Risk map:** where on the field a QB's interceptions come from, vs the league
- **Leaderboard:** risk vs reward, Bayesian ratings with 90% intervals, and full rankings
- **How the model works:** methods, test results, calibration, and SHAP

```
streamlit run app.py
```

## Project structure

```
src/                 data download and SQL cleaning scripts
notebooks/
  01_explore.ipynb   what makes interceptions more likely
  02_model.ipynb     models, expected INTs, QB rankings, arm punts
  03_deep_dive.ipynb pressure and coverage model, SHAP, Bayesian ratings
app.py               Streamlit dashboard (7 tabs)
results/             model outputs and the throw level table used by the dashboard
tableau/             data exported for the Tableau dashboard
images/              charts used in this README
```

## Run it yourself

```
pip install -r requirements.txt jupyter
python src/download_data.py
python src/build_dataset.py
python src/export_dashboard_data.py   # after running notebook 02
python src/charting_check.py
python src/robustness_check.py
python src/extra_checks.py
python src/sensitivity_checks.py
```

Then run `notebooks/01_explore.ipynb`, `notebooks/02_model.ipynb`, and `notebooks/03_deep_dive.ipynb` in order.

## Limitations

- No player tracking, so the model cannot see how open a receiver was or where the ball was placed
- The model measures interceptions given the situation, not decision quality. It cannot tell a bad read from a bad break
- Tipped passes and receiver drops that become interceptions count the same as bad throws in the model (the charting check separates them, from 2022 on)
- Interception worthy charting is human judgment and only exists from 2022 on
- **Several features are partly the QB's own choices** (air yards, where he throws, getting hit when he holds the ball). So "expected" means expected for the throws he chose to make; adjusting for them also adjusts away some of his decision making
- **Many comparisons were tested.** After a Holm correction across the 16 Allen tests, none are significant, so every split in this project should be read as description, not proof
- **Single seasons are mostly noise.** INTs over expected barely carries over from one season to the next (r = 0.13)
- **Rankings of noisy numbers are rough.** A rank like 26th of 41 with p = 0.996 means his true rank could be anywhere in the middle; the Bayesian intervals show the real uncertainty
- No adjustment for receivers (drops and tips that become interceptions differ by receiving corps); the charting check covers this from 2022 on
- Pressure and coverage data is not available yet for 2026, so the main model does not use it

## What I'd add next

- Check whether interceptions over expected is a stable skill year to year
- Win probability lost on each interception, to measure how costly they were
- Separate models for each throw depth
