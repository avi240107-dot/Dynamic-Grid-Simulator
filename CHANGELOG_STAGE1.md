# Stage 1 change log

## Replaced / added
- Replaced `battery.py` with an SOC- and efficiency-constrained battery model.
- Replaced `powersource.py` with bounded dispatchable generation and renewable source models.
- Replaced `weather.py` with a reproducible 24-hour weather profile that does not require OpenSimplex.
- Replaced `forecaster.py` with an XGBoost regressor trained on synthetic hourly demand data, chronological holdout metrics (MAE/RMSE), and a fallback estimator if XGBoost is unavailable.
- Replaced `strategy.py` with LP dispatch, explicit generator/battery constraints, unmet-load and curtailment variables, plus three selectable strategy cost profiles.
- Replaced `grid_controller.py` and added `simulation.py` so dashboard and CLI use the same simulation engine.
- Replaced `dashboard.py` while retaining the Dash/Plotly layout style and adding forecast, pre/post balance, battery SOC and research metrics views.
- Replaced `main.py` with a working CLI experiment.
- Improved `consumer.py` satisfaction/reduction bounds.
- Added `requirements.txt`, `README.md`, `.gitignore`, and basic tests.

## Verification performed
- Python syntax compilation passed for all project `.py` files.
- A 24-hour run completed for Simple, Prioritize Renewables and Predictive Optimization.
- Tests verified 24 simulation steps, battery SOC bounds, non-negative unmet demand/curtailment and zero post-dispatch mismatch against served load.

## Research caveat
This is a prototype simulation using synthetic demand and weather. The forecast model's holdout metrics are internal synthetic-data metrics, not evidence of real-world forecasting performance. The LP is a simplified single-bus energy dispatch model, not a full AC power-flow or frequency-stability simulator.
