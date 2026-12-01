# Stage 3 changelog

- Added `data_pipeline.py` for UCI and generic timestamp/load data ingestion, hourly aggregation and next-hour leakage-safe feature engineering.
- Added `research_experiments.py` for chronological model comparison: persistence, seasonal naive, Linear Regression, Random Forest and XGBoost.
- Added MAE, RMSE, R² and MAPE reporting, test predictions, model serialization, JSON summary and plots.
- Added a synthetic smoke-test mode that explicitly warns that its results are not empirical evidence.
- Added Stage 3 research methodology and dataset attribution guide.
- Preserved the Stage 2 Dash dashboard and simulation modules.
