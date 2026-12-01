from observer import IObserver

class EnergyConsumer(IObserver):
    """Human-Centric Digital Twin (HCDT) with bounded comfort satisfaction."""
    def __init__(self, consumer_id, base_demand_mw, price_sensitivity=0.7, comfort_preference=0.5):
        self.consumer_id = consumer_id
        self.base_demand = float(base_demand_mw)
        self.price_sensitivity = min(1.0, max(0.0, float(price_sensitivity)))
        self.comfort_preference = min(1.0, max(0.0, float(comfort_preference)))
        self.satisfaction = 1.0
        self._current_reduction_factor = 0.0

    def _calculate_base_demand(self, hour):
        if 7 <= hour % 24 < 10:
            return self.base_demand * 1.5
        if 18 <= hour % 24 < 22:
            return self.base_demand * 1.8
        return self.base_demand

    def get_current_demand_mw(self, hour, ignore_reduction=False):
        base = self._calculate_base_demand(hour)
        return base if ignore_reduction else base * (1.0 - self._current_reduction_factor)

    def update(self, event: dict):
        if event.get("type") == "HIGH_PRICE_ALERT":
            reduction = min(0.35, max(0.0, float(event.get("target_reduction", 0.0))
                                      * self.price_sensitivity * (1 - self.comfort_preference)))
            if reduction > self._current_reduction_factor:
                self._current_reduction_factor = reduction
                self.satisfaction = max(0.0, self.satisfaction - 0.05)
                return f"HCDT '{self.consumer_id}' reduced demand by {reduction:.1%}."
        elif event.get("type") == "ALL_CLEAR" and self._current_reduction_factor > 0:
            self._current_reduction_factor = 0.0
            self.satisfaction = min(1.0, self.satisfaction + 0.02)
            return f"HCDT '{self.consumer_id}' returned to normal demand."
        return None
