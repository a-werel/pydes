from collections import deque
from math import exp, floor

import numpy as np
from numpy.typing import NDArray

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

        # μ_eff and H depend on n and μ, so unless given explicitly they are set in setup()
        self.mu_eff = config.mu_eff

        self.history_size = config.history_size

        self.stagnation_generations = config.stagnation_generations
        self.reenable_on_progress = config.reenable_on_progress

        self.reset()

    def setup(self, n_dims: int, mu_eff: float) -> None:
        if self.mu_eff is None:
            self.mu_eff = float(mu_eff)
        c_sigma = (self.mu_eff + 2) / (n_dims + self.mu_eff + 5)
        if self.history_size is None:
            # round half up, as in the PDF (Python's round() rounds half to even)
            self.history_size = max(2, floor((2 - c_sigma) / c_sigma + 0.5))
        self.reset()

    def reset(self) -> None:
        # U and Q from the algorithm: last H directions and relative lengths (lines 4, 12)
        self.sphere_shift_history = deque(maxlen=self.history_size)
        self.compared_lengths = deque(maxlen=self.history_size)
        # stagnation detector state
        self.best_seen = np.inf
        self.stagnant_generations = 0
        self.frozen = False

    def _update_stagnation(self, best_fitness: float) -> None:
        """Freeze σ after K generations without improvement; optionally unfreeze on progress."""
        assert self.stagnation_generations is not None
        if best_fitness < self.best_seen:
            self.best_seen = best_fitness
            self.stagnant_generations = 0
            if self.frozen and self.reenable_on_progress:
                self.frozen = False
        else:
            self.stagnant_generations += 1
            if self.stagnant_generations >= self.stagnation_generations:
                self.frozen = True

    @staticmethod
    def _project_vector_onto_sphere(vector: NDArray):
        return vector / np.linalg.norm(vector)

    def _calculate_length_compared_with_d_pop(self, vector, population, population_midpoint):
        """q(t), formula (2): μ_eff ||d||² / (1/λ Σ_k ||x_k - m||²)."""
        d, pop, m = vector, population, population_midpoint
        norm_length = self.mu_eff * np.linalg.norm(d) ** 2
        mean_spread = np.mean(np.sum((pop - m) ** 2, axis=1))
        return norm_length / mean_spread

    def _calculate_mean_vector_norm(self):
        """r(t), formula (3): h ||1/h Σ u||², h = number of stored directions."""
        h = len(self.sphere_shift_history)
        norm = np.linalg.norm(np.mean(self.sphere_shift_history, axis=0))
        return h * (norm**2)

    def _normalize_compared_lengths(self):
        """L(t), formula (3): sqrt(1/h Σ q)."""
        return np.sqrt(np.mean(self.compared_lengths))

    def _calculate_signal(self, mean_vector_norm, normalized_lengths):
        """s(t), formula (4)."""
        r, L = mean_vector_norm, normalized_lengths
        if r > 1:
            signal = self.alpha * (r - 1) * L
        elif r < 1:
            signal = self.alpha * (r - 1) / L
        else:
            signal = 0.0
        return signal

    def adapt(self, **kwargs) -> float:
        """
        shift:      d(t) = m(t+1) - m(t), NOT divided by σ
        population: the λ points x_k of generation t
        midpoint:   m(t), the centre the population was sampled around (not its mean!)
        sigma:      σ(t), the step size used to sample the population
        best_fitness: best fitness found so far (needed only with stagnation_generations)
        Returns σ(t+1).
        """
        required = self.REQUIRED_KWARGS
        if self.stagnation_generations is not None:
            required = required + ("best_fitness",)
        missing = [key for key in required if key not in kwargs]
        if missing:
            raise ValueError(f"SphereAdapter.adapt() is missing arguments: {missing}")
        if self.mu_eff is None or self.history_size is None:
            raise RuntimeError("SphereAdapter.setup(n_dims, mu_eff) must be called first")

        d = np.asarray(kwargs["shift"])
        sigma = float(kwargs["sigma"])

        # lines 9-12: store direction and relative length only for a non-zero shift
        if np.linalg.norm(d) > 0:
            self.sphere_shift_history.append(self._project_vector_onto_sphere(d))
            self.compared_lengths.append(
                self._calculate_length_compared_with_d_pop(
                    d, np.asarray(kwargs["population"]), np.asarray(kwargs["midpoint"])
                )
            )
        # U and Q keep being updated while frozen, so adaptation resumes on fresh data
        if self.stagnation_generations is not None:
            self._update_stagnation(float(kwargs["best_fitness"]))
        if not self.sphere_shift_history or self.frozen:
            return sigma

        r = self._calculate_mean_vector_norm()
        L = self._normalize_compared_lengths()
        s = self._calculate_signal(r, L)
        # formula (5)
        return sigma * exp(min(self.delta_max, max(-self.delta_max, s)))
