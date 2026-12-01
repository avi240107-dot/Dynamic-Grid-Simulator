# IOE 5.0 – Dynamic Grid Power Management Simulator

Research-focused prototype retaining the Dash/Plotly dashboard while adding XGBoost forecasting, constrained dispatch and a reproducible research experiment pipeline.

## Stage 1–2 features
- Hourly solar, wind and dispatchable generation simulation.
- XGBoost next-hour demand forecast trained on a clearly identified synthetic fallback profile for the live simulator.
- Linear-programming dispatch with generator ramp/output bounds, battery SOC and power limits, unmet-load penalty and renewable curtailment.
- Battery charge/discharge efficiencies and SOC limits.
- Pre-/post-dispatch balance, unmet demand, curtailment, operating-cost proxy and emissions proxy metrics.
- Dash dashboard with live operations, forecast analytics, strategy benchmarking, workflow diagram and CSV export.

## Stage 3 research experiments
- `data_pipeline.py`: loads UCI household power TXT or timestamp/load CSV and aggregates readings to hourly mean kW without compressing missing time intervals.
- `research_experiments.py`: chronological 70/15/15 comparison of Persistence, Seasonal Naive (24h), Linear Regression, Random Forest and XGBoost.
- Reports MAE, RMSE, R² and MAPE on validation and held-out test partitions.
- Saves test predictions, experiment summary, plots and fitted model artifacts under `outputs/research/`.
- `STAGE3_RESEARCH_GUIDE.md`: dataset instructions, methodology, attribution and research caveats.

## Install
Python 3.10–3.12 is recommended. In the folder containing `requirements.txt`:

```powershell
python -m pip install -r requirements.txt
```

## Run dashboard
```powershell
python dashboard.py
```
Open http://127.0.0.1:8050 and press **Start / Reset**.

## Run Stage 3 synthetic smoke test
```powershell
python research_experiments.py --demo-synthetic
```
This is only a software test. **Do not report synthetic demo metrics as real-world experimental results.**

## Run Stage 3 on UCI real data
1. Download `household_power_consumption.txt` from the official UCI page: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
2. Place it at `data/raw/household_power_consumption.txt`.
3. Run:

```powershell
python research_experiments.py --data data/raw/household_power_consumption.txt
```

Outputs:
- `outputs/research/model_comparison.csv`
- `outputs/research/test_predictions.csv`
- `outputs/research/experiment_summary.json`
- `outputs/research/actual_vs_predicted.png`
- `outputs/research/test_rmse_comparison.png`
- fitted `.joblib` models

## Dataset citation and limitation
Hebrail, G., & Berard, A. (2006). *Individual Household Electric Power Consumption* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C58K54. CC BY 4.0.

The dataset contains minute-resolution measurements from one household in Sceaux, France (December 2006–November 2010). It supports household load forecasting experiments, **not regional or utility-scale grid validation**. For claims about grid dispatch improvement, obtain multi-site or utility-level load data and preferably matching renewable generation/weather measurements.

## Research methodology safeguards
- Target: next-hour mean active power (kW).
- Features contain only information available at forecast origin; calendar features refer to the known next-hour timestamp.
- Chronological train/validation/test partitions prevent training on future observations.
- Models are fitted on training data; validation is reported; held-out test is used for final model comparison.
- Baselines are included. Do not claim XGBoost is superior unless it beats relevant baselines on the same held-out timestamps.
- MAPE may be unstable near zero; interpret it with MAE and RMSE.
- Current grid model remains a simplified single-bus simulation. It does not model voltage, frequency, transmission constraints, reactive power or AC power flow.

## Run tests
```powershell
python -m pytest -q
```


## Stage 4: Receding-horizon optimization

Run the dashboard with:

```bash
python dashboard.py
```

Run a 24-hour command-line simulation:

```bash
python main.py
```

The predictive strategy uses a six-hour receding-horizon linear program. It optimizes generator output, battery charge/discharge, unmet demand, renewable curtailment and excess-energy spill while respecting generator ramp rates and battery SOC bounds. Only the first interval is applied; the optimization is solved again at the next interval.

Run tests:

```bash
python -m pytest -q
```

See `CHANGELOG_STAGE4.md` for implementation details and assumptions. The live grid scenario still uses the synthetic grid forecaster. The separate UCI household XGBoost results are household-level evidence and must not be described as grid-level validation.

Run a separate research-scenario dispatch using the Stage 3 held-out UCI XGBoost predictions:

```bash
python main.py --research-scenario
```

This uses the `XGBoost` prediction and `actual_kw` columns in `outputs/research/test_predictions.csv`. The first 24-hour household mean is scaled to a 300 MW illustrative mean load. This makes a scaled scenario for testing dispatch logic; it does not establish that a household model forecasts a real utility grid.
