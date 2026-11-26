import dataclasses

import numpy as np
from numpy.typing import NDArray

from pydes.ConstraintHandlerConfig import ConstraintHandlerConfig
from pydes.DESState import DESState


class ConstraintHandler:
    def __init__(
        self,
        config: ConstraintHandlerConfig,
        lower_bounds: NDArray,
        upper_bounds: NDArray,
        population_size: int,
        selection_size: int,
        max_x: float | None = None,
        lamarckism: bool = False,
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

        # Value used in place of NaN/Inf and as fitness of non-evaluated points
        self.max_x = float(max_x) if max_x is not None else float(np.finfo(np.float32).max)
        self.lamarckism = bool(lamarckism)

        # Method and its parameters
        self.method = config.method
        self.reflection_mode = config.reflection_mode
        self.reference = config.reference
        self.reinit_scope = config.reinit_scope
        self.max_attempts = int(config.max_attempts)
        self.fallback = config.fallback
        if config.repaired_detect_mode not in ("any", "all"):
            raise ValueError("repaired_detect_mode must be 'any' or 'all'")
        self.repaired_detect_mode = config.repaired_detect_mode
        self.penalty_coef = float(config.penalty_coef)
        self.repair_lt_half = bool(config.repair_lt_half)

    def _delete_infs_nans(self, x: NDArray) -> NDArray:
        return np.where(np.isnan(x) | np.isinf(x), self.max_x, x)

    def repair(self, population: NDArray) -> NDArray:
        return self.bounce_back_boundary(population)

    def penalize(self, state: DESState, raw_fitness: NDArray) -> DESState:
        """Non-Lamarckian penalty and best/worst update (des_jax._process_eval).

        Args:
            state: state whose population / population_repaired were just evaluated.
            raw_fitness: (lambda,) - fitness of the evaluated points, without penalty.

        Returns:
            State with `fitness` set to the selection fitness (with penalty) and
            best/worst updated from the raw fitness.
        """
        raw = np.asarray(raw_fitness)
        if self.lamarckism:
            penalized = raw
        else:
            # Penalty uses worst_fitness from BEFORE this update
            changed = state.population != state.population_repaired
            if self.repaired_detect_mode == "all":
                repaired = np.all(changed, axis=1)
            else:
                repaired = np.any(changed, axis=1)
            dist = np.sum((state.population - state.population_repaired) ** 2, axis=1)
            penalized = np.where(
                repaired, state.worst_fitness + self.penalty_coef * dist, raw
            )
            penalized = self._delete_infs_nans(penalized).astype(raw.dtype)

        # Best from RAW fitness; the evaluated point is the repaired one
        wb = int(np.argmin(raw))
        best_fitness, best_individual = state.best_fitness, state.best_individual
        if raw[wb] < state.best_fitness:
            best_fitness = np.asarray(raw[wb])
            best_individual = state.population_repaired[wb].copy()

        worst_fitness = np.maximum(state.worst_fitness, np.max(raw))

        return dataclasses.replace(
            state,
            fitness=penalized,
            best_fitness=best_fitness,
            best_individual=best_individual,
            worst_fitness=worst_fitness,
        )

    def bounce_back_boundary(self, population: NDArray) -> NDArray:
        """Repairs out-of-bounds points with (modulo) reflection.

        Args:
            population: (lambda, N) or (N,) - points, may be out of bounds.

        Returns:
            Repaired points, same shape as the input.
        """
        lower = self.lower
        upper = self.upper
        span = self.span

        def one_pass(v):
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
        return np.any((population < self.lower) | (population > self.upper), axis=1)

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
