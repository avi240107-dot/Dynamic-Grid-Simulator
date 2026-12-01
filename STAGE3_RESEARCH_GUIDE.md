# Stage 3 – Research experimentation

## What this stage adds

- A real-data ingestion pipeline for the UCI Individual Household Electric Power Consumption file.
- Hourly mean active-power target in kW.
- Next-hour feature engineering using current load, 24-hour/168-hour lags, rolling statistics and calendar features.
- Strict chronological 70% train / 15% validation / 15% test split.
- Comparisons against persistence, seasonal-naive, Linear Regression, Random Forest and XGBoost.
- MAE, RMSE, R² and MAPE metrics, test predictions, model files, summary JSON and plots.

## Dataset download

1. Open the official UCI page: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
2. Download `household_power_consumption.txt`.
3. Place it in `data/raw/household_power_consumption.txt`.
4. Keep the original file unchanged and record its source and download date in your research notes.

The UCI dataset contains minute-resolution measurements from one household in Sceaux, France (December 2006–November 2010). It is useful for demonstrating household load forecasting methodology, but it is not a regional or utility-scale grid dataset. Do not scale its household kW readings and present them as measured grid demand.

Dataset citation:

Hebrail, G., & Berard, A. (2006). *Individual Household Electric Power Consumption* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C58K54. Licensed under CC BY 4.0.

## Run a synthetic smoke test first

From the folder containing `research_experiments.py`:

```powershell
python -m pip install -r requirements.txt
python research_experiments.py --demo-synthetic
```

This checks that the pipeline, models and output generation run. The synthetic results are only a software smoke test and must not be used as empirical claims in a paper.

## Run on the UCI dataset

```powershell
python research_experiments.py --data data/raw/household_power_consumption.txt
```

Outputs are written to `outputs/research/`:

- `model_comparison.csv`
- `test_predictions.csv`
- `experiment_summary.json`
- `actual_vs_predicted.png`
- `test_rmse_comparison.png`
- fitted `.joblib` model files

## Methodology and safeguards

- The prediction target is the next hourly mean active power (kW).
- Features use information available at the forecast origin only; future target values are not used as predictors.
- Rows are split chronologically, never randomly, to avoid training on future observations.
- The models are fitted on the training partition. Validation metrics are reported; the held-out test partition is used for final comparison.
- Persistence and 24-hour seasonal-naive baselines are included. A complex model should not be claimed as better unless it beats relevant baselines on the same test timestamps.
- MAPE can be unstable when actual load approaches zero; interpret it alongside MAE and RMSE.
- The current evaluation is a one-step-ahead household forecasting experiment. It does not yet validate grid dispatch improvements.

## Research extension needed for the IOE 5.0 grid claim

To evaluate the complete grid-management contribution, obtain a multi-site or utility-level load dataset with matching renewable generation/weather data. Then connect the forecasts to the dispatch simulator and compare dispatch outcomes on identical scenarios: unmet energy, operating cost, renewable curtailment, battery throughput and emissions proxy. Report the proxy assumptions explicitly.
