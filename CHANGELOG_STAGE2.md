# Stage 2 changelog — dashboard and research analytics

## Preserved
- Stage 1 `GridSimulation` engine and existing simulation modules.
- Existing strategy names and dispatch behavior.
- Existing live simulation flow and hourly history structure.

## Added / improved
- Replaced the dashboard presentation with a responsive IOE 5.0 research interface.
- Added consistent chart typography, gridlines, colors, KPI cards and mobile layout styling.
- Added forecast analytics with forecast values plotted at their target hour (one hour after the forecast origin).
- Added hourly energy component and cumulative cost / CO2 proxy charts.
- Added reproducible strategy comparison for Simple, Prioritize Renewables and Predictive Optimization using seed 7.
- Added CSV export of the active simulation history.
- Added vector system architecture diagram at `assets/workflow.svg`.
- Added explicit research limitations and assumptions in the workflow tab and README.

## Files changed
- `dashboard.py` — complete replacement.
- `assets/style.css` — new responsive theme.
- `assets/workflow.svg` — new vector architecture diagram.
- `README.md` — Stage 2 usage and interpretation notes.

## Validation
- Python syntax compilation: passed.
- Existing Stage 1 automated tests: 3 passed.
- Full Dash browser launch was not executed in the packaging environment because Dash packages were not installed and package download access was unavailable. Install using `pip install -r requirements.txt` in the user's local virtual environment before launching.

## Research caveats
- Synthetic data only; no field validation.
- Single-bus power system abstraction; no AC power flow, voltage or frequency dynamics.
- Cost and emissions are proxies.
- Strategy benchmark is one-seed preliminary comparison, not statistically conclusive.
