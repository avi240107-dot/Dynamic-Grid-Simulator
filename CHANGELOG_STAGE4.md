# Stage 4 – Receding-Horizon Grid Optimization

## Added
- `dispatch_optimizer.py`: six-period receding-horizon linear-programming dispatch.
- Multi-period power-balance and battery state-of-charge equations.
- Dispatchable generator ramp-rate constraints across the optimization horizon.
- Explicit unmet-demand, renewable-curtailment and spill variables.
- The live simulation now supplies recursively generated demand forecasts to the optimizer.
- The predictive strategy applies only the first control action, then re-optimizes at the next simulation interval.
- Added `python main.py --research-scenario` to dispatch against the Stage 3 held-out UCI XGBoost prediction series after transparent household-kW to illustrative-grid-MW scaling.
- Additional optimizer feasibility tests.

## Preserved
- Existing Dash dashboard layout and tab structure.
- Existing simulation interfaces and strategy names.
- Stage 3 forecasting experiment, dataset pipeline, model artifacts and research outputs.
- Existing battery, consumer, weather and power-source modules.

## Assumptions and limitations
- The current dashboard's live 24-hour grid scenario still uses the synthetic grid forecaster. The command-line `--research-scenario` mode uses the Stage 3 UCI XGBoost held-out predictions as a scaled household-load scenario.
- The UCI XGBoost experiment predicts household active power in kW. It is not automatically converted into regional/grid MW forecasts; such transfer requires a defensible calibration and separate validation.
- The optimizer uses a six-hour demand forecast and persistence for short-horizon renewable availability.
- Single-bus grid, deterministic simulation, and proxy cost/emissions remain simplifications, not field validation.
