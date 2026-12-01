import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from battery import BatteryStorage
from simulation import GridSimulation


def test_battery_respects_soc_and_efficiency():
    battery = BatteryStorage(capacity_mwh=100, max_rate_mw=25, initial_soc=0.5)
    battery.apply_dispatch(charge_mw=25, duration_hours=1)
    assert 0.5 < battery.soc <= battery.max_soc
    battery.apply_dispatch(discharge_mw=25, duration_hours=1)
    assert battery.min_soc <= battery.soc <= battery.max_soc


def test_full_day_dispatch_balances_served_load():
    simulation = GridSimulation("Predictive Optimization")
    results = simulation.run()
    assert len(results) == 24
    assert results["Battery_SOC_pct"].between(10, 95).all()
    assert (results["Unmet_Demand_MW"] >= 0).all()
    assert (results["Curtailed_MW"] >= 0).all()
    assert (results["Post_Dispatch_Balance_MW"].abs() < 1e-5).all()


def test_all_three_strategies_complete_a_day():
    for name in ("Simple", "Prioritize Renewables", "Predictive Optimization"):
        result = GridSimulation(name).run()
        assert len(result) == 24
