"""Receding-horizon linear-programming dispatch for IOE 5.0.

The optimizer solves a multi-period LP at every simulation step and applies only
the first control action (model-predictive control / receding-horizon dispatch).
All power variables are MW and stored energy is MWh.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog


@dataclass
class DispatchPlan:
    plant_mw: float
    discharge_mw: float
    charge_mw: float
    unmet_mw: float
    curtailed_mw: float
    spill_mw: float
    predicted_cost: float
    solver_message: str


class RecedingHorizonOptimizer:
    """Cost-minimizing LP with plant ramp, battery SOC and power-balance limits."""

    def __init__(self, unmet_penalty=10000.0, curtailment_penalty=25.0,
                 battery_throughput_cost=8.0, spill_penalty=500.0,
                 carbon_price=20.0, horizon=6):
        self.unmet_penalty = float(unmet_penalty)
        self.curtailment_penalty = float(curtailment_penalty)
        self.battery_throughput_cost = float(battery_throughput_cost)
        self.spill_penalty = float(spill_penalty)
        self.carbon_price = float(carbon_price)
        self.horizon = max(1, int(horizon))
        self.last_plan = None

    def optimize(self, demand_forecast_mw, renewable_forecast_mw, plant, battery,
                 duration_hours=1.0):
        demand = np.maximum(0.0, np.asarray(demand_forecast_mw, dtype=float).reshape(-1))
        renewable = np.maximum(0.0, np.asarray(renewable_forecast_mw, dtype=float).reshape(-1))
        if demand.size == 0 or renewable.size == 0:
            raise ValueError("Demand and renewable forecasts must not be empty.")
        n = min(self.horizon, len(demand), len(renewable))
        demand, renewable = demand[:n], renewable[:n]
        dt = float(duration_hours)
        if dt <= 0:
            raise ValueError("duration_hours must be positive.")

        # Per-period variables: plant, discharge, charge, unmet, curtailment, spill, SOC.
        width = 7
        idx = lambda t, j: t * width + j
        total = n * width
        c = np.zeros(total)
        bounds = []
        p_initial = plant.get_current_output_mw(0)
        pmin_global, pmax_global = plant.min_output_mw, plant.max_output_mw
        for t in range(n):
            if t == 0:
                p_lo = max(pmin_global, p_initial - plant.ramp_rate_mw_per_hour * dt)
                p_hi = min(pmax_global, p_initial + plant.ramp_rate_mw_per_hour * dt)
            else:
                p_lo, p_hi = pmin_global, pmax_global
            bounds.extend([
                (p_lo, p_hi),
                (0.0, battery.max_rate_mw),
                (0.0, battery.max_rate_mw),
                (0.0, float(demand[t])),
                (0.0, float(renewable[t])),
                (0.0, None),
                (battery.capacity_mwh * battery.min_soc,
                 battery.capacity_mwh * battery.max_soc),
            ])
            c[idx(t, 0)] = (plant.marginal_cost + self.carbon_price * plant.emission_factor) * dt
            c[idx(t, 1)] = self.battery_throughput_cost * dt
            c[idx(t, 2)] = self.battery_throughput_cost * dt
            c[idx(t, 3)] = self.unmet_penalty * dt
            c[idx(t, 4)] = self.curtailment_penalty * dt
            c[idx(t, 5)] = self.spill_penalty * dt
            # Small terminal SOC incentive discourages emptying the battery at horizon end.
            if t == n - 1:
                c[idx(t, 6)] = -0.01

        A_eq, b_eq = [], []
        A_ub, b_ub = [], []
        ramp = plant.ramp_rate_mw_per_hour * dt
        for t in range(1, n):
            # -ramp <= Pplant[t] - Pplant[t-1] <= ramp
            row_up = np.zeros(total)
            row_up[idx(t, 0)] = 1.0
            row_up[idx(t - 1, 0)] = -1.0
            A_ub.append(row_up)
            b_ub.append(ramp)
            row_down = -row_up
            A_ub.append(row_down)
            b_ub.append(ramp)

        for t in range(n):
            # Power balance: Pplant + Pdis - Pchg + unmet - curtail - spill = demand - renewable.
            row = np.zeros(total)
            for j, value in [(0, 1), (1, 1), (2, -1), (3, 1), (4, -1), (5, -1)]:
                row[idx(t, j)] = value
            A_eq.append(row)
            b_eq.append(float(demand[t] - renewable[t]))

            # SOC(t+1) = SOC(t) + eta_c*charge*dt - discharge*dt/eta_d.
            row = np.zeros(total)
            row[idx(t, 6)] = 1.0
            row[idx(t, 2)] = -battery.charge_efficiency * dt
            row[idx(t, 1)] = dt / battery.discharge_efficiency
            if t == 0:
                rhs = battery.current_charge_mwh
            else:
                row[idx(t - 1, 6)] = -1.0
                rhs = 0.0
            A_eq.append(row)
            b_eq.append(rhs)

        result = linprog(c, A_eq=np.asarray(A_eq), b_eq=np.asarray(b_eq),
                         A_ub=np.asarray(A_ub) if A_ub else None,
                         b_ub=np.asarray(b_ub) if b_ub else None,
                         bounds=bounds, method="highs")
        if not result.success:
            raise RuntimeError(f"Receding-horizon dispatch failed: {result.message}")

        x = result.x
        plan = DispatchPlan(
            plant_mw=float(x[idx(0, 0)]),
            discharge_mw=float(x[idx(0, 1)]),
            charge_mw=float(x[idx(0, 2)]),
            unmet_mw=float(x[idx(0, 3)]),
            curtailed_mw=float(x[idx(0, 4)]),
            spill_mw=float(x[idx(0, 5)]),
            predicted_cost=float(result.fun),
            solver_message=str(result.message),
        )
        # Numerical safety: the battery API rejects simultaneous charge/discharge.
        if plan.discharge_mw > 1e-7 and plan.charge_mw > 1e-7:
            if plan.discharge_mw >= plan.charge_mw:
                plan.charge_mw = 0.0
            else:
                plan.discharge_mw = 0.0
        self.last_plan = plan
        return plan
