import numpy as np
from numpy.typing import NDArray

from pydes.ConstraintHandlerConfig import ConstraintHandlerConfig


class ConstraintHandler:
    def __init__(
        self,
        config: ConstraintHandlerConfig,
        lower_bounds: NDArray,
        upper_bounds: NDArray,
        population_size: int,
        selection_size: int,
    ):
        self.config = config

        # Population sizes - needed to decide whether a repair is necessary
        self.population_size = int(population_size)
        self.selection_size = int(selection_size)
        if not 0 < self.selection_size <= self.population_size:
            raise ValueError("0 < selection_size <= population_size is required")

        # Box constraints
        self.lower = np.asarray(lower_bounds)
        self.upper = np.asarray(upper_bounds)
        if self.lower.shape != self.upper.shape:
            raise ValueError("lower_bounds and upper_bounds must have the same shape")
        if not np.all(self.lower < self.upper):
            raise ValueError("lower < upper is required in every dimension")
        self.span = self.upper - self.lower

        # Method and its parameters
        self.method = config.method
        self.reflection_mode = config.reflection_mode
        self.reference = config.reference
        self.reinit_scope = config.reinit_scope
        self.max_attempts = int(config.max_attempts)
        self.fallback = config.fallback
        self.repaired_detect_mode = config.repaired_detect_mode
        self.penalty_coef = float(config.penalty_coef)
        self.repair_lt_half = bool(config.repair_lt_half)

    def _delete_infs_nans(self, x: NDArray) -> NDArray:
        return np.where(np.isnan(x) | np.isinf(x), np.finfo(np.float32).max, x)

    def repair(self, population: NDArray) -> NDArray:
        return self.bounce_back_boundary(population, None)

    def penalize(
        self, raw_fitness: NDArray, population: NDArray, repaired: NDArray, worst_fitness
    ) -> NDArray:
        """Non-Lamarckian penalty for repaired individuals.

        Args:
            raw_fitness: (lambda,) - fitness of the unrepaired population.
            population: (lambda, N) - population before repair.
            repaired: (lambda, N) - population after repair.
            worst_fitness: worst fitness seen so far.

        Returns:
            (lambda,) - fitness used for selection.
        """
        changed = population != repaired
        if self.repaired_detect_mode == "all":
            repaired_individual = np.all(changed, axis=1)
        else:
            repaired_individual = np.any(changed, axis=1)
        difference = population - repaired
        squared_distance = np.sum(difference**2, axis=1)
        penalized_fitness = worst_fitness + self.penalty_coef * squared_distance
        fitness = np.where(repaired_individual, penalized_fitness, raw_fitness)
        fitness = self._delete_infs_nans(fitness)
        return fitness

    def bounce_back_boundary(self, population: NDArray, fitness: NDArray | None = None) -> NDArray:
        """Repairs out-of-bounds points with reflection.

        Args:
            population: (lambda, N) - population, may be out of bounds.
            fitness: (lambda,) - population fitness values.

        Returns:
            (lambda, N) - repaired population.
        """
        lower = self.lower
        upper = self.upper
        span = self.upper - self.lower

        def one_pass(v):
            # fast path: the float modulo over the whole population is the expensive part and
            # is a no-op when every point is feasible (the usual case once the run converges)
            if not (np.any(v < lower) or np.any(v > upper)):
                return v
            v = np.where(v < lower, lower + np.abs(lower - v) % span, v)
            v = np.where(v > upper, upper - np.abs(upper - v) % span, v)
            return v

        population = self._delete_infs_nans(population)
        population = one_pass(population)
        population = self._delete_infs_nans(population)
        population = one_pass(population)
        return population

    def _infeasible_mask(self, population: NDArray) -> NDArray:
        """(lambda,) - True for points violating at least one bound."""
        lower = self.lower
        upper = self.upper
        return np.any((population < lower) | (population > upper), axis=1)

    def _needs_repair(self, population: NDArray) -> bool:
        """Whether the population has to be repaired.

        Repair is never needed when every point is feasible. Otherwise, with
        repair_lt_half=False, repair is skipped as long as there are enough
        feasible points to fill the whole selection (selection_size).
        """
        n_infeasible = int(np.sum(self._infeasible_mask(population)))
        if n_infeasible == 0:
            return False
        if self.repair_lt_half:
            return True
        n_feasible = population.shape[0] - n_infeasible
        return n_feasible < self.selection_size
