"""Shared simulation engine used by the dashboard and command-line runner."""
import pandas as pd
from pathlib import Path
from battery import BatteryStorage
from consumer import EnergyConsumer
from forecaster import PredictiveForecaster
from grid_controller import GridController
from powersource import PowerPlant, SolarPanel, WindTurbine
from strategy import PredictiveOptimizationStrategy, SimpleBalancingStrategy, PrioritizeRenewablesStrategy
from weather import WeatherSimulator

class GridSimulation:
    def __init__(
            self,
            strategy_name="Predictive Optimization",
            seed=7,
            scenario="normal",
            research_scenario=False,
            research_predictions_path="outputs/research/test_predictions.csv",
                 research_target_mean_mw=300.0):
        self.hour = 0
        self.scenario = scenario
        self.research_scenario = bool(research_scenario)
        self.research_frame = None
        self.research_scale = 1.0
        if self.research_scenario:
            prediction_path = Path(research_predictions_path)
            if not prediction_path.exists():
                raise FileNotFoundError(
                    f"Research prediction file not found: {prediction_path}. "
                    "Run research_experiments.py on the UCI dataset first."
                )
            frame = pd.read_csv(prediction_path, parse_dates=["timestamp"])
            required = {"timestamp", "actual_kw", "XGBoost"}
            if not required.issubset(frame.columns):
                raise ValueError(f"Research predictions must contain columns: {sorted(required)}")
            frame = frame.dropna(subset=["actual_kw", "XGBoost"]).sort_values("timestamp").reset_index(drop=True)
            if len(frame) < 30:
                raise ValueError("At least 30 consecutive test predictions are required for a research scenario.")
            self.research_frame = frame
            calibration_window = frame.iloc[:24]["actual_kw"].clip(lower=0)
            mean_kw = float(calibration_window.mean())
            if mean_kw <= 0:
                raise ValueError("Cannot calibrate grid scaling from a zero-mean household load window.")
            # Transparent scenario scaling: map the first 24-hour household mean
            # to a 300 MW-class illustrative grid demand level.
            self.research_scale = float(research_target_mean_mw) / mean_kw
        self.weather = WeatherSimulator(seed=seed)
        self.consumers = [
            EnergyConsumer("City Residents", 200, price_sensitivity=0.8, comfort_preference=0.3),
            EnergyConsumer("Industrial Park", 100, price_sensitivity=0.2, comfort_preference=0.8)
        ]
        strategies = {"Predictive Optimization": PredictiveOptimizationStrategy(),
                      "Simple": SimpleBalancingStrategy(),
                      "Prioritize Renewables": PrioritizeRenewablesStrategy()}
        strategy = strategies.get(strategy_name, PredictiveOptimizationStrategy())
        self.controller = GridController(
            [SolarPanel(200, self.weather), WindTurbine(150, self.weather),
             PowerPlant(initial_output=50, min_output_mw=10, max_output_mw=250, ramp_rate_mw_per_hour=100)],
            self.consumers, strategy, BatteryStorage(capacity_mwh=100, max_rate_mw=25)
        )
        self.normal_plant_min_output_mw = (
            self.controller.controllable_plant.min_output_mw
        )

        self.normal_plant_max_output_mw = (
            self.controller.controllable_plant.max_output_mw
        )
        for consumer in self.consumers:
            self.controller.attach(consumer)
        self.forecaster = PredictiveForecaster().train_synthetic()
        self.history = []
        self.logs = []

    def step(self):
        if self.hour >= 24:
            return None
        hour = self.hour
        self.weather.update(hour)
        # Demand observed at this time step; forecast is for the next hour.
        actual_demand = sum(c.get_current_demand_mw(hour) for c in self.consumers)
        recent = [r["Demand_MW"] for r in self.history][-24:]
        if self.research_scenario:
            # Use the Stage 3 held-out predictions from the real UCI-trained
            # XGBoost model. Household kW is scaled to an illustrative MW grid
            # profile; this is a scenario transfer, not grid-level validation.
            row = self.research_frame.iloc[hour]
            actual_demand = max(0.0, float(row["actual_kw"]) * self.research_scale)
            future = self.research_frame.iloc[hour + 1:hour + 6]
            predicted_values = (future["XGBoost"].clip(lower=0).to_numpy(dtype=float)
                                * self.research_scale).tolist()
            demand_horizon = [actual_demand] + predicted_values
            while len(demand_horizon) < 6:
                demand_horizon.append(demand_horizon[-1])
            forecast = demand_horizon[1]
        else:
            forecast = self.forecaster.predict((hour + 1) % 24, recent_loads=recent)
            # Build a six-hour receding-horizon demand forecast. Future steps are
            # recursively forecast, never populated with future observed demand.
            demand_horizon = [actual_demand]
            rolling_history = (recent + [actual_demand])[-24:]
            for offset in range(1, 6):
                predicted = self.forecaster.predict((hour + offset) % 24, recent_loads=rolling_history)
                demand_horizon.append(predicted)
                rolling_history = (rolling_history + [predicted])[-24:]
                # Apply the selected experimental scenario.
                if self.scenario == "peak_demand" and 17 <= hour <= 20:
                    actual_demand *= 1.20
        renewable = self.controller.get_renewable_output(hour)
        if self.scenario == "solar_drop":
            renewable *= 0.75
        plant = self.controller.controllable_plant

        if self.scenario == "generator_outage" and 17 <= hour <= 20:
            plant.min_output_mw = 0.0
            plant.max_output_mw = 0.0
            plant.adjust_output(0.0)
        else:
            plant.min_output_mw = self.normal_plant_min_output_mw
            plant.max_output_mw = self.normal_plant_max_output_mw

        pre_supply = renewable + self.controller.controllable_plant.get_current_output_mw(hour)
        pre_balance = pre_supply - actual_demand
        if pre_balance < -100:
            self.controller.notify({"type": "HIGH_PRICE_ALERT", "target_reduction": 0.15})
            actual_demand = sum(c.get_current_demand_mw(hour) for c in self.consumers)
        else:
            self.controller.notify({"type": "ALL_CLEAR"})
        action = self.controller.strategy.execute({
            "hour": hour, "demand_mw": actual_demand, "renewable_mw": renewable,
            "controllable_plant": self.controller.controllable_plant,
            "battery": self.controller.battery, "duration_hours": 1.0,
            "forecast_demand_mw": forecast,
            "demand_forecast_horizon_mw": demand_horizon,
            # Short-horizon renewable forecast uses persistence; a weather model
            # can replace this assumption in a later research extension.
            "renewable_forecast_horizon_mw": [renewable] * len(demand_horizon)
        })
        result = self.controller.strategy.last_result
        row = {
            "Hour": hour, "Supply_MW": result["actual_supply_mw"],
            "Demand_Source": "UCI XGBoost test profile (scaled)" if self.research_scenario else "Synthetic grid profile",
            "Demand_MW": actual_demand, "Renewable_MW": renewable,
            "Plant_MW": result["plant_mw"], "Battery_SOC_pct": result["battery_soc"] * 100,
            "Battery_Charge_MW": result["battery_charge_mw"],
            "Battery_Discharge_MW": result["battery_discharge_mw"],
            "Pre_Dispatch_Balance_MW": pre_balance,
            "Post_Dispatch_Balance_MW": result["post_balance_mw"],
            "Unmet_Demand_MW": result["unmet_demand_mw"],
            "Curtailed_MW": result["curtailed_mw"],
            "Spilled_MW": result.get("spill_mw", 0.0),
            "Optimization_Objective": result.get("optimization_objective", 0.0),
            "Forecast_Next_Hour_MW": forecast,
            "Forecast_MAE_MW": self.forecaster.validation_mae,
            "Forecast_RMSE_MW": self.forecaster.validation_rmse,
            "CO2_Proxy_t": result["co2_proxy"],
            "Operating_Cost_Proxy": result["operating_cost_proxy"],
            "Satisfaction_pct": 100 * sum(c.satisfaction for c in self.consumers) / len(self.consumers)
        }
        self.history.append(row)
        self.logs.insert(0, {"Time": f"{hour:02d}:00", "Status": "DEFICIT" if pre_balance < 0 else "SURPLUS",
                             "Balance (MW)": f"{pre_balance:.1f}", "Action": action})
        self.hour += 1
        return row

    def run(self):
        while self.hour < 24:
            self.step()
        return pd.DataFrame(self.history)
