from collections import deque
from math import exp, floor

import numpy as np

from pydes.F_Adapter import F_Adapter
from pydes.SphereAdapterConfig import SphereAdapterConfig


class SphereAdapter(F_Adapter):
    """Spherical CSA: matrix-free step-size (σ = F) adaptation, see sferyczne_csa.pdf.

    Known limitation (open question): under random ranking σ drifts slowly downwards in DES
    (it halves every few hundred generations for n >= 30). With constant σ the PDF's noise
    reference E[r] = E[q] = 1 holds; the drift appears only when σ adapts, through the
    coupling with the DES archive, so a fixed reference correction does not remove it.
    """

    REQUIRED_KWARGS = ("shift", "population", "midpoint", "sigma")

    def __init__(self, config: SphereAdapterConfig | None = None):
        config = config if config is not None else SphereAdapterConfig()

        self.alpha = config.alpha if config.alpha is not None else 0.17

        self.delta_max = config.delta_max if config.delta_max is not None else 1.0

        # μ_eff and H depend on n and μ, so unless given explicitly they are set in setup().
        # The config values are kept apart, so that setup() for another n starts from them again
        self.config = config
        self.mu_eff = config.mu_eff
        self.history_size = config.history_size
        self.reset()

    def setup(self, n_dims: int, mu_eff: float) -> None:
        self.mu_eff = float(self.config.mu_eff if self.config.mu_eff is not None else mu_eff)
        c_sigma = (self.mu_eff + 2) / (n_dims + self.mu_eff + 5)
        self.history_size = self.config.history_size
        if self.history_size is None:
            # round half up, as in the PDF (Python's round() rounds half to even)
            self.history_size = max(2, floor((2 - c_sigma) / c_sigma + 0.5))
        self.reset()

    def reset(self) -> None:
        # U and Q from the algorithm: last H directions and relative lengths (lines 4, 12)
        self.sphere_shift_history = deque(maxlen=self.history_size)
        self.compared_lengths = deque(maxlen=self.history_size)

    def adapt(self, **kwargs) -> float:
        """
        shift:      d(t) = m(t+1) - m(t), NOT divided by σ
        population: the λ points x_k of generation t
        midpoint:   m(t), the centre the population was sampled around (not its mean!)
        sigma:      σ(t), the step size used to sample the population
        Returns σ(t+1).
        """
        d = np.asarray(kwargs["shift"], dtype=float)
        population = np.asarray(kwargs["population"], dtype=float)
        midpoint = np.asarray(kwargs["midpoint"], dtype=float)
        sigma = float(kwargs["sigma"])

        S = np.mean(np.sum((population - midpoint) ** 2, axis=1))  # 1/λ Σ_k ||x_k - m||²
        if S <= 0:
            return sigma

        q = self.mu_eff * np.dot(d, d) / S
        norm_d = np.linalg.norm(d)
        u = d / norm_d if norm_d > 0 else np.zeros_like(d)

        self.sphere_shift_history.append(u)
        self.compared_lengths.append(q)

        vectors = [
            np.sqrt(q_j) * u_j
            for u_j, q_j in zip(self.sphere_shift_history, self.compared_lengths, strict=True)
        ]

        path = np.sum(vectors, axis=0)
        T = np.dot(path, path) / len(vectors)

        change = np.clip(self.alpha * (T - 1), -self.delta_max, self.delta_max)
        return sigma * exp(float(change))
