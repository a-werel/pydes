from collections import deque
from dataclasses import dataclass
from math import floor, sqrt

import numpy as np

from pydes.F_Adapter import F_Adapter


@dataclass(frozen=True)
class ConstantStepAdapterConfig:
    step: float = 0.01  # F changes by +- step per generation
    # |r - 1| <= tolerance counts as r ~ 1 (no change). None: one standard deviation of r for
    # random directions, sqrt(2 (h - 1) / (h n)), so pure noise mostly leaves F alone
    tolerance: float | None = None
    # H, default as in SphereAdapter: max{2, round((2 - c_s) / c_s)}
    history_size: int | None = None


class ConstantStepAdapter(F_Adapter):
    """The simplest step-size rule, a baseline for SphereAdapter.

    r = H a², a = ||1/H sum u|| the length of the mean of the last H shift directions
    u = Δ / ||Δ||. For random directions E[r] = 1; r > 1 (shifts keep pointing the same way)
    means the steps are too short, r < 1 (shifts cancel out) that they are too long. So:
        r > 1 + tolerance -> F += step
        r < 1 - tolerance -> F -= step (but F stays >= step)
        otherwise         -> F unchanged
    """

    def __init__(self, config: ConstantStepAdapterConfig | None = None):
        config = config if config is not None else ConstantStepAdapterConfig()
        self.step = float(config.step)
        self.tolerance = config.tolerance
        self.config = config  # setup() for another n starts from the config again
        self.history_size = config.history_size
        self.n_dims = None
        self.reset()

    def setup(self, n_dims: int, mu_eff: float) -> None:
        self.n_dims = n_dims
        self.history_size = self.config.history_size
        if self.history_size is None:
            c_sigma = (mu_eff + 2) / (n_dims + mu_eff + 5)
            self.history_size = max(2, floor((2 - c_sigma) / c_sigma + 0.5))
        self.reset()

    def reset(self) -> None:
        self.directions = deque(maxlen=self.history_size)

    def _tolerance(self, h: int) -> float:
        if self.tolerance is not None:
            return float(self.tolerance)
        return sqrt(2 * (h - 1) / (h * self.n_dims))

    def adapt(self, **kwargs) -> float:
        """shift: Δ(t) = m(t+1) - m(t); sigma: the current F. Returns the next F."""
        if self.n_dims is None:
            raise RuntimeError("ConstantStepAdapter.setup(n_dims, mu_eff) must be called first")
        shift = np.asarray(kwargs["shift"])
        sigma = float(kwargs["sigma"])
        norm = np.linalg.norm(shift)
        if norm > 0:
            self.directions.append(shift / norm)
        h = len(self.directions)
        if h < 2:  # r = 1 for a single direction: nothing to decide yet
            return sigma
        a = np.linalg.norm(np.mean(self.directions, axis=0))
        r = h * a**2
        tolerance = self._tolerance(h)
        if r > 1 + tolerance:
            return sigma + self.step
        if r < 1 - tolerance:
            return max(sigma - self.step, self.step)
        return sigma
