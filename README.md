# Is Josh Allen's Interception Problem Real?

[![Live demo](https://img.shields.io/badge/Live_demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://qb-interceptions.streamlit.app/) ![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![SQL](https://img.shields.io/badge/SQL_%28DuckDB%29-FFF000?logo=duckdb&logoColor=black) ![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![XGBoost](https://img.shields.io/badge/XGBoost-337AB7) ![Tableau](https://img.shields.io/badge/Tableau-E97627?logo=tableau&logoColor=white)

Josh Allen has a reputation for risky throws. This project asks a fairer question: **given the throws he attempts, does he throw more interceptions than an average NFL quarterback would?** I built an interception probability model on all 164,719 NFL passes from 2018 to 2026 and ranked 41 quarterbacks by **interceptions over expected**.

**Live dashboard (works for any QB):** [qb-interceptions.streamlit.app](https://qb-interceptions.streamlit.app/)

## The answer

**About average, leaning slightly worse, and the data can't say why.** None of the differences are statistically significant.

| Measure | Josh Allen | What it says |
| --- | --- | --- |
| Interceptions vs expected (2018 to 2026) | 114 vs 114.1 | Exactly average for his throws |
| Bayesian INT rating | 1.00 (90% interval 0.87 to 1.13) | Average |
| "Interception worthy" throws, adjusted for risk (2022 to 2026) | 116 vs 107.2 expected, p = 0.38 | Leans worse, within normal variation |
| EPA per throw | 0.192, 10th of 41 | His aggressiveness creates value |

![Josh Allen interceptions vs expected by season](images/allen_by_season.png)

## What I built

- **Data pipeline:** nflverse play by play cleaned with SQL in DuckDB, plus pressure, coverage and FTN charting data
- **Model:** XGBoost vs a logistic regression baseline, with every throw scored out of fold (5 fold cross validation grouped by game). AUC 0.72 and well calibrated: 755.5 expected vs 738 actual interceptions in the 2025 to 2026 test seasons
- **Uncertainty:** z tests on actual minus expected, Bayesian QB ratings that shrink small samples, a game level bootstrap, and a Holm correction across 16 tests
- **Robustness:** reruns with weather, home field and opponent strength, a starters only baseline, and SHAP to explain what drives risk
- **Dashboard:** a 7 tab Streamlit app to compare any QBs, explore every interception, and see risk by situation and field zone

**Biggest limitation:** public data has no player tracking, so the model can't tell a bad read from a bad break, and "expected" reflects the throws he chose to make.

Full methods, every robustness check and the complete limitations are in [docs/methodology.md](docs/methodology.md).

## Run it

```
pip install -r requirements.txt jupyter
python src/download_data.py && python src/build_dataset.py
# run notebooks/01_explore, 02_model, 03_deep_dive in order, then:
python src/export_dashboard_data.py
streamlit run app.py
```

`src/` holds the data and check scripts, `notebooks/` the analysis, `results/` the model outputs, and `tableau/` the exported data for the Tableau version.
