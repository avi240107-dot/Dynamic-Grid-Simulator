import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from battery import BatteryStorage
from powersource import PowerPlant
from dispatch_optimizer import RecedingHorizonOptimizer


def test_receding_horizon_returns_feasible_first_action():
    plant = PowerPlant(initial_output=80, min_output_mw=10, max_output_mw=250,
                       ramp_rate_mw_per_hour=40)
    battery = BatteryStorage(capacity_mwh=100, max_rate_mw=25, initial_soc=0.6)
    optimizer = RecedingHorizonOptimizer(horizon=4)
    plan = optimizer.optimize(
        demand_forecast_mw=[300, 320, 340, 310],
        renewable_forecast_mw=[100, 110, 120, 105],
        plant=plant, battery=battery,
    )
    assert 40 <= plan.plant_mw <= 120
    assert 0 <= plan.charge_mw <= battery.max_rate_mw
    assert 0 <= plan.discharge_mw <= battery.max_rate_mw
    assert not (plan.charge_mw > 1e-7 and plan.discharge_mw > 1e-7)
    assert plan.unmet_mw >= 0
    assert plan.curtailed_mw >= 0


def test_optimizer_enforces_battery_soc_limits_after_dispatch():
    plant = PowerPlant(initial_output=100, min_output_mw=0, max_output_mw=250,
                       ramp_rate_mw_per_hour=100)
    battery = BatteryStorage(capacity_mwh=20, max_rate_mw=10, initial_soc=0.11)
    optimizer = RecedingHorizonOptimizer(horizon=3)
    plan = optimizer.optimize([350, 360, 340], [100, 100, 100], plant, battery)
    battery.apply_dispatch(plan.charge_mw, plan.discharge_mw)
    assert battery.min_soc - 1e-9 <= battery.soc <= battery.max_soc + 1e-9


def test_research_scenario_uses_uci_xgboost_predictions_as_scaled_demand(tmp_path):
    import pandas as pd
    from simulation import GridSimulation

    idx = pd.date_range("2010-04-13 03:00:00", periods=40, freq="h")
    frame = pd.DataFrame({
        "timestamp": idx,
        "actual_kw": [1.0 + 0.1 * (i % 4) for i in range(40)],
        "XGBoost": [1.05 + 0.1 * (i % 4) for i in range(40)],
    })
    path = tmp_path / "test_predictions.csv"
    frame.to_csv(path, index=False)
    sim = GridSimulation(research_scenario=True, research_predictions_path=path)
    row = sim.step()
    assert row["Demand_Source"] == "UCI XGBoost test profile (scaled)"
    assert abs(sim.research_frame.iloc[:24]["actual_kw"].mean() * sim.research_scale - 300.0) < 1e-6
    assert row["Demand_MW"] > 0
