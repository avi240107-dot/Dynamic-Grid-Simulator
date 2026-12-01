"""Physically constrained battery energy-storage model."""

class BatteryStorage:
    def __init__(self, capacity_mwh=100.0, max_rate_mw=25.0,
                 initial_soc=0.50, min_soc=0.10, max_soc=0.95,
                 charge_efficiency=0.95, discharge_efficiency=0.95):
        if capacity_mwh <= 0 or max_rate_mw < 0:
            raise ValueError("Battery capacity must be positive and rate non-negative.")
        if not 0 <= min_soc < initial_soc < max_soc <= 1:
            raise ValueError("Require 0 <= min_soc < initial_soc < max_soc <= 1.")
        if not 0 < charge_efficiency <= 1 or not 0 < discharge_efficiency <= 1:
            raise ValueError("Battery efficiencies must be in (0, 1].")
        self.capacity_mwh = float(capacity_mwh)
        self.max_rate_mw = float(max_rate_mw)
        self.min_soc = float(min_soc)
        self.max_soc = float(max_soc)
        self.charge_efficiency = float(charge_efficiency)
        self.discharge_efficiency = float(discharge_efficiency)
        self.current_charge_mwh = self.capacity_mwh * float(initial_soc)
        self.activity_mw = 0.0
        self.state = "Idle"
        self.last_energy_change_mwh = 0.0

    @property
    def soc(self):
        return self.current_charge_mwh / self.capacity_mwh

    @property
    def available_discharge_mw(self):
        usable = max(0.0, self.current_charge_mwh - self.capacity_mwh * self.min_soc)
        return min(self.max_rate_mw, usable * self.discharge_efficiency)

    @property
    def available_charge_mw(self):
        room = max(0.0, self.capacity_mwh * self.max_soc - self.current_charge_mwh)
        return min(self.max_rate_mw, room / self.charge_efficiency)

    def apply_dispatch(self, charge_mw=0.0, discharge_mw=0.0, duration_hours=1.0):
        """Apply one dispatch interval; charge and discharge cannot occur together."""
        if charge_mw > 1e-8 and discharge_mw > 1e-8:
            raise ValueError("Simultaneous battery charging and discharging is prohibited.")
        if duration_hours <= 0:
            raise ValueError("duration_hours must be positive.")
        charge = min(max(0.0, float(charge_mw)), self.available_charge_mw)
        discharge = min(max(0.0, float(discharge_mw)), self.available_discharge_mw)
        before = self.current_charge_mwh
        self.current_charge_mwh += charge * duration_hours * self.charge_efficiency
        self.current_charge_mwh -= discharge * duration_hours / self.discharge_efficiency
        self.current_charge_mwh = min(self.capacity_mwh * self.max_soc,
                                      max(self.capacity_mwh * self.min_soc, self.current_charge_mwh))
        self.last_energy_change_mwh = self.current_charge_mwh - before
        self.activity_mw = charge if charge else discharge
        self.state = "Charging" if charge else "Discharging" if discharge else "Idle"
        return {"charge_mw": charge, "discharge_mw": discharge,
                "soc": self.soc, "state": self.state}

    # Backwards-compatible convenience methods used by older code.
    def charge(self, power_mw):
        self.apply_dispatch(charge_mw=power_mw)

    def discharge(self, power_mw):
        self.apply_dispatch(discharge_mw=power_mw)

    def standby(self):
        self.activity_mw = 0.0
        self.state = "Idle"

    def update(self, time_delta_hours=1.0):
        """Retained for compatibility; energy is now updated atomically by apply_dispatch."""
        return self.soc

    def get_charge_percentage(self):
        return self.soc * 100.0

    def get_status(self):
        return self.state
