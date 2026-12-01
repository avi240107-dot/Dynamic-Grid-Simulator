from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional


@dataclass
class GridState:
    hour: int
    demand_mw: float
    renewable_mw: float
    plant_mw: float
    battery_soc_pct: float
    unmet_demand_mw: float = 0.0
    curtailed_mw: float = 0.0


class DigitalTwin:
    """
    Lightweight simulation-based digital twin.

    It stores the current grid state, predicts the next demand,
    compares predicted and actual demand, and detects anomalies.
    """

    def __init__(
        self,
        demand_threshold_mw: float = 25.0,
        voltage_threshold_mw: Optional[float] = None,
    ):
        self.demand_threshold_mw = demand_threshold_mw
        self.voltage_threshold_mw = voltage_threshold_mw
        self.current_state: Optional[GridState] = None
        self.history = []

    def update_state(
        self,
        hour: int,
        demand_mw: float,
        renewable_mw: float,
        plant_mw: float,
        battery_soc_pct: float,
        unmet_demand_mw: float = 0.0,
        curtailed_mw: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Update the virtual grid with the latest simulation values.
        """
        self.current_state = GridState(
            hour=int(hour),
            demand_mw=float(demand_mw),
            renewable_mw=float(renewable_mw),
            plant_mw=float(plant_mw),
            battery_soc_pct=float(battery_soc_pct),
            unmet_demand_mw=float(unmet_demand_mw),
            curtailed_mw=float(curtailed_mw),
        )

        state_record = asdict(self.current_state)
        self.history.append(state_record)
        return state_record

    def predict_next_state(self, forecast_demand_mw: float) -> Dict[str, Any]:
        """
        Create a simple next-hour prediction using the forecast demand.
        """
        if self.current_state is None:
            raise ValueError("Update the digital twin state before predicting.")

        available_supply_mw = (
            self.current_state.renewable_mw
            + self.current_state.plant_mw
        )

        predicted_unmet_demand_mw = max(
            0.0,
            float(forecast_demand_mw) - available_supply_mw,
        )

        return {
            "current_hour": self.current_state.hour,
            "forecast_demand_mw": float(forecast_demand_mw),
            "available_supply_mw": available_supply_mw,
            "predicted_unmet_demand_mw": predicted_unmet_demand_mw,
        }

    def detect_anomaly(
        self,
        forecast_demand_mw: float,
        actual_demand_mw: float,
    ) -> Dict[str, Any]:
        """
        Detect a demand anomaly when forecast error exceeds the threshold.
        """
        error_mw = float(actual_demand_mw) - float(forecast_demand_mw)
        absolute_error_mw = abs(error_mw)

        return {
            "forecast_demand_mw": float(forecast_demand_mw),
            "actual_demand_mw": float(actual_demand_mw),
            "forecast_error_mw": error_mw,
            "absolute_error_mw": absolute_error_mw,
            "anomaly": absolute_error_mw > self.demand_threshold_mw,
            "threshold_mw": self.demand_threshold_mw,
        }

    def get_history(self):
        """
        Return all recorded virtual-grid states.
        """
        return list(self.history)