"""Grid controller with a single-step dispatch interface."""
from observer import ISubject, IObserver

class GridController(ISubject):
    def __init__(self, power_sources, consumers, strategy, battery):
        self.power_sources = list(power_sources)
        self.consumers = list(consumers)
        self.strategy = strategy
        self.battery = battery
        self.controllable_plant = self._find_controllable_plant()
        self._observers = []

    def attach(self, observer: IObserver):
        if observer not in self._observers:
            self._observers.append(observer)

    def detach(self, observer: IObserver):
        if observer in self._observers:
            self._observers.remove(observer)

    def notify(self, event: dict):
        messages = []
        for observer in self._observers:
            message = observer.update(event)
            if message:
                messages.append(message)
        return messages

    def _find_controllable_plant(self):
        return next((s for s in self.power_sources if hasattr(s, "adjust_output")), None)

    def get_renewable_output(self, hour):
        return sum(s.get_current_output_mw(hour) for s in self.power_sources
                   if not hasattr(s, "adjust_output"))

    def get_total_supply(self, hour):
        return sum(s.get_current_output_mw(hour) for s in self.power_sources)
