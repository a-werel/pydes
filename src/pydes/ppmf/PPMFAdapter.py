from collections.abc import Callable
from dataclasses import dataclass
from math import exp, inf

import numpy as np
from numpy.typing import NDArray

from pydes.F_Adapter import F_Adapter


@dataclass(frozen=True)
class PPMFConfig:
    # Defaults of the authors' code (README.md): exponent damps * (p - p_target) / (1 - p_target)
    damps: float = 2.0
    p_target: float = 0.1


class PPMFAdapter(F_Adapter):
    """Previous Population Midpoint Fitness (Warchulski & Arabas, CEC 2021), see README.md.

    Each generation t, after X(t) is evaluated:
        mean(t)  = arithmetic mean of the whole population X(t)  (lambda points, repaired)
        f(mean(t)) is evaluated - one extra evaluation per generation, counted in the budget
        p        = |{i : q(x_i(t)) < f(mean(t-1))}| / lambda   (q: fitness used for selection)
        F        = F * exp(damps * (p - p_target) / (1 - p_target))
    f(mean(0)) = +inf, as in the authors' code, so the first generation always increases F.

    fitness_fn: (k, n) -> (k,) batch evaluation; it must count towards the budget (in the
    experiments it is the CheckpointRecorder, so the extra evaluation shows up in the ECDF).
    """

    def __init__(self, fitness_fn: Callable[[NDArray], NDArray], config: PPMFConfig | None = None):
        config = config if config is not None else PPMFConfig()
        self.fitness_fn = fitness_fn
        self.damps = float(config.damps)
        self.p_target = float(config.p_target)
        self.reset()

    def reset(self) -> None:
        self.prev_midpoint_fitness = inf

    def adapt(self, **kwargs) -> float:
        """sigma: the current F; fitness: (lambda,) fitness of the population used for selection;
        population_repaired: (lambda, n) the population inside the bounds. Returns the next F."""
        sigma = float(kwargs["sigma"])
        fitness = np.asarray(kwargs["fitness"])
        population = np.asarray(kwargs["population_repaired"])

        midpoint = population.mean(axis=0)  # inside the bounds: the box is convex
        midpoint_fitness = float(np.asarray(self.fitness_fn(midpoint[np.newaxis, :]))[0])

        p_success = np.count_nonzero(fitness < self.prev_midpoint_fitness) / len(fitness)
        self.prev_midpoint_fitness = midpoint_fitness
        return sigma * exp(self.damps * (p_success - self.p_target) / (1 - self.p_target))
