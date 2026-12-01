"""Deterministic, reproducible weather profiles for prototype experiments."""
import math
import numpy as np

class WeatherSimulator:
    def __init__(self, seed=7):
        self.solar_irradiance = 0.0
        self.wind_speed = 8.0
        self._rng = np.random.default_rng(seed)
        self._wind_profile = self._rng.normal(0, 1.8, 24)

    def update(self, hour):
        h = int(hour) % 24
        daylight = max(0.0, math.sin(math.pi * (h - 6) / 12.0)) if 6 <= h <= 18 else 0.0
        cloud_factor = 0.82 + 0.12 * math.sin(2 * math.pi * h / 24.0 + 0.7)
        self.solar_irradiance = max(0.0, min(1000.0, 1000.0 * daylight * cloud_factor))
        self.wind_speed = max(0.0, min(25.0, 8.5 + 2.2 * math.sin(2 * math.pi * h / 24.0) + self._wind_profile[h]))

    def get_solar_irradiance(self):
        return self.solar_irradiance

    def get_wind_speed(self):
        return self.wind_speed
