from abc import ABC, abstractmethod


class F_Adapter(ABC):
    def setup(self, n_dims: int, mu_eff: float) -> None:
        """Called once by DES with the problem size, before the first adapt()."""

    def reset(self) -> None:
        """Called by DES on (re)initialization; clears the adapter's memory."""

    @abstractmethod
    def adapt(self, **kwargs) -> float:
        """
        Validates whether the provided package contains all necessary information to use the method.
        Returns adapted F.
        """
        ...
