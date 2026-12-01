from abc import ABC, abstractmethod

class IObserver(ABC):
    """The Observer interface declares the update method, used by subjects."""
    @abstractmethod
    def update(self, event: dict):
        pass

class ISubject(ABC):
    """The Subject interface declares a set of methods for managing subscribers."""
    @abstractmethod
    def attach(self, observer: IObserver):
        pass

    @abstractmethod
    def detach(self, observer: IObserver):
        pass

    @abstractmethod
    def notify(self, event: dict):
        pass
