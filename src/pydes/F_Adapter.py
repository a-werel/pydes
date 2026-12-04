from abc import ABC, abstractmethod


class F_Adapter(ABC):
    def __init__(self, package):
        self.package = package

    @abstractmethod
    def adapt(self) -> float:
        """
        Validates whether the provided package contains all necessary information to use the method.
        Returns adapted F.
        """
        ...
