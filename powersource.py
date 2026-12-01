"""Power-source models for renewable and dispatchable generation."""
from abc import ABC, abstractmethod

class PowerSource(ABC):
    @abstractmethod
    def get_current_output_mw(self, hour):
        raise NotImplementedError

class PowerPlant(PowerSource):
    def __init__(self, initial_output=50.0, min_output_mw=0.0, max_output_mw=250.0,
                 ramp_rate_mw_per_hour=100.0, marginal_cost=70.0, emission_factor=0.75):
        self.min_output_mw = float(min_output_mw)
        self.max_output_mw = float(max_output_mw)
        self.ramp_rate_mw_per_hour = float(ramp_rate_mw_per_hour)
        self.marginal_cost = float(marginal_cost)
        self.emission_factor = float(emission_factor)
        self._output = min(self.max_output_mw, max(self.min_output_mw, float(initial_output)))

    def get_current_output_mw(self, hour):
        return self._output

    def adjust_output(self, new_output):
        self._output = min(self.max_output_mw, max(self.min_output_mw, float(new_output)))
        return self._output

    def dispatch_bounds(self):
        return (max(self.min_output_mw, self._output - self.ramp_rate_mw_per_hour),
                min(self.max_output_mw, self._output + self.ramp_rate_mw_per_hour))

class SolarPanel(PowerSource):
    def __init__(self, capacity_mw, weather_simulator):
        self.capacity = float(capacity_mw)
        self.weather_sim = weather_simulator

    def get_current_output_mw(self, hour):
        return self.capacity * min(1.0, max(0.0, self.weather_sim.get_solar_irradiance() / 1000.0))

class WindTurbine(PowerSource):
    def __init__(self, capacity_mw, weather_simulator):
        self.capacity = float(capacity_mw)
        self.weather_sim = weather_simulator

    def get_current_output_mw(self, hour):
        speed = self.weather_sim.get_wind_speed()
        if speed < 3 or speed > 25:
            return 0.0
        if speed >= 15:
            return self.capacity
        return self.capacity * (speed - 3.0) / 12.0
