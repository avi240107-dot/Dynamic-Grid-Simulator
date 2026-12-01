"""Grid dispatch strategies backed by constrained linear optimization."""
from __future__ import annotations
from abc import ABC, abstractmethod
from dispatch_optimizer import RecedingHorizonOptimizer


class IGridBalancingStrategy(ABC):
    @abstractmethod
    def execute(self, grid_data):
        raise NotImplementedError


class PredictiveOptimizationStrategy(IGridBalancingStrategy):
    """Receding-horizon predictive dispatch (XGBoost forecast + LP optimizer)."""
    def __init__(self, unmet_load_penalty=10000.0, curtailment_penalty=25.0,
                 battery_throughput_cost=8.0, carbon_price=20.0, horizon=6):
        self.optimizer = RecedingHorizonOptimizer(
            unmet_penalty=unmet_load_penalty,
            curtailment_penalty=curtailment_penalty,
            battery_throughput_cost=battery_throughput_cost,
            carbon_price=carbon_price, horizon=horizon,
        )
        self.last_result = None

    def execute(self, grid_data):
        plant = grid_data["controllable_plant"]
        battery = grid_data["battery"]
        renewable = max(0.0, float(grid_data["renewable_mw"]))
        demand = max(0.0, float(grid_data["demand_mw"]))
        dt = float(grid_data.get("duration_hours", 1.0))
        demand_horizon = grid_data.get("demand_forecast_horizon_mw")
        renewable_horizon = grid_data.get("renewable_forecast_horizon_mw")
        if demand_horizon is None:
            demand_horizon = [demand, max(0.0, float(grid_data.get("forecast_demand_mw", demand)))]
        if renewable_horizon is None:
            renewable_horizon = [renewable] * len(demand_horizon)

        # The first optimization interval must represent the current measured state.
        demand_horizon = list(demand_horizon)
        renewable_horizon = list(renewable_horizon)
        if not demand_horizon:
            demand_horizon = [demand]
        if not renewable_horizon:
            renewable_horizon = [renewable]
        demand_horizon[0] = demand
        renewable_horizon[0] = renewable

        plan = self.optimizer.optimize(
            demand_horizon, renewable_horizon, plant, battery, duration_hours=dt
        )
        plant.adjust_output(plan.plant_mw)
        battery_result = battery.apply_dispatch(
            charge_mw=plan.charge_mw, discharge_mw=plan.discharge_mw,
            duration_hours=dt,
        )
        served = max(0.0, demand - plan.unmet_mw)
        actual_supply = renewable + plan.plant_mw + plan.discharge_mw - plan.charge_mw - plan.curtailed_mw - plan.spill_mw
        post_balance = actual_supply - served
        action = (
            f"MPC dispatch: plant {plan.plant_mw:.1f} MW; "
            f"battery +{plan.charge_mw:.1f}/-{plan.discharge_mw:.1f} MW; "
            f"unserved {plan.unmet_mw:.1f} MW; renewable curtailment "
            f"{plan.curtailed_mw:.1f} MW."
        )
        self.last_result = {
            "plant_mw": plan.plant_mw,
            "battery_charge_mw": plan.charge_mw,
            "battery_discharge_mw": plan.discharge_mw,
            "unmet_demand_mw": plan.unmet_mw,
            "curtailed_mw": plan.curtailed_mw,
            "spill_mw": plan.spill_mw,
            "served_demand_mw": served,
            "actual_supply_mw": actual_supply,
            "post_balance_mw": post_balance,
            "battery_soc": float(battery_result["soc"]),
            "action": action,
            "operating_cost_proxy": float(plan.plant_mw * plant.marginal_cost * dt),
            "co2_proxy": float(plan.plant_mw * plant.emission_factor * dt),
            "optimization_objective": plan.predicted_cost,
            "optimizer_status": plan.solver_message,
        }
        return action


class SimpleBalancingStrategy(PredictiveOptimizationStrategy):
    """Conventional baseline: strongly penalize battery throughput."""
    def __init__(self):
        super().__init__(battery_throughput_cost=1500.0, curtailment_penalty=25.0,
                         carbon_price=0.0, horizon=1)


class PrioritizeRenewablesStrategy(PredictiveOptimizationStrategy):
    """Renewable-first baseline: lower battery cycling cost, one-step dispatch."""
    def __init__(self):
        super().__init__(battery_throughput_cost=8.0, curtailment_penalty=25.0,
                         carbon_price=0.0, horizon=1)
