import dataclasses
import math
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from pydes.ConstraintHandler import ConstraintHandler
from pydes.DESConfig import DESConfig
from pydes.DESState import DESState


class DES:
    """Canonical Differential Evolution Strategy, row layout: population is (lambda, N).

    fitness_fn contract: a single point (N,) -> float, minimized.
    """

    def __init__(self, config: DESConfig):
        self.config = config
        N = int(config.n_dims)

        lower_bounds = np.asarray(config.lower_bounds)
        upper_bounds = np.asarray(config.upper_bounds)
        dtype = np.result_type(lower_bounds.dtype, upper_bounds.dtype, np.float32)
        self.dtype = dtype
        self.lower = lower_bounds.astype(dtype)
        self.upper = upper_bounds.astype(dtype)
        self.n_dims = N
        self.max_x = np.finfo(dtype).max

        # Config parameters
        self.population_size = (
            int(config.population_size) if config.population_size is not None else 4 * N
        )
        self.selection_size = (
            int(config.selection_size)
            if config.selection_size is not None
            else self.population_size // 2
        )
        self.shift_learning_rate = (
            float(config.shift_learning_rate)
            if config.shift_learning_rate is not None
            else 4.0 / (N + 4)
        )
        self.history_size = (
            int(config.history_size)
            if config.history_size is not None
            else int(math.ceil(6 + math.ceil(3 * math.sqrt(N))))
        )
        self.budget = int(config.budget) if config.budget is not None else 10000 * N
        self.max_iter = (
            int(config.max_iter)
            if config.max_iter is not None
            else self.budget // (self.population_size + 1)
        )

        self.initial_ft = float(config.initial_ft)
        self.tol = float(config.tol)
        self.stop_fitness = float(config.stop_fitness)
        self.lamarckism = bool(config.lamarckism)
        self.bchm_config = config.bchm_config

        # Canonical DES constants
        # E||N(0, I)|| = sqrt(2) * Gamma((N+1)/2) / Gamma(N/2)
        self.expected_norm = math.sqrt(2) * math.exp(math.lgamma((N + 1) / 2) - math.lgamma(N / 2))
        self.mutation_scale = (
            float(config.mutation_scale) if config.mutation_scale is not None else 1 / math.sqrt(2)
        )
        self.noise_scale = (
            float(config.noise_scale)
            if config.noise_scale is not None
            else 1e-8 / self.expected_norm
        )

        # Boundary constraint handling (also validates lower < upper)
        self.constraint_handler = ConstraintHandler(
            self.bchm_config,
            self.lower,
            self.upper,
            self.population_size,
            self.selection_size,
            max_x=self.max_x,
            lamarckism=self.lamarckism,
        )

        # Starting point for new_mean. Default: interval midpoint.
        if config.init_point is not None:
            self.init_point = np.asarray(config.init_point).astype(dtype)
        else:
            self.init_point = (self.upper + self.lower) / 2

        # Random generator. Created once here and reseeded in initialize*(seed),
        # so every run is reproducible and every iteration draws fresh numbers.
        self.rng = np.random.default_rng()

        # Diagnostic logging
        self.log_ft = bool(config.log_ft or config.log_all)
        self.log_value = bool(config.log_value or config.log_all)
        self.log_mean = bool(config.log_mean or config.log_all)
        self.log_best_val = bool(config.log_best_val or config.log_all)
        self.log_worst_val = bool(config.log_worst_val or config.log_all)

    # ------------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------------

    def _in_bounds_mask(self, population: NDArray) -> NDArray:
        return ~self.constraint_handler._infeasible_mask(population)

    def _evaluate_population(
        self, population: NDArray, n_evals: int, fitness_fn: Callable
    ) -> tuple[NDArray, int]:
        """Evaluates in-bounds rows while budget remains; the rest get max_x."""
        in_bounds = self._in_bounds_mask(population)
        budget_left = self.budget - n_evals
        row_idx = np.arange(population.shape[0])
        eval_mask = in_bounds & (row_idx < budget_left)

        fitness = np.full(population.shape[0], self.max_x, dtype=self.dtype)
        for i in np.flatnonzero(eval_mask):
            fitness[i] = fitness_fn(population[i])
        fitness = self.constraint_handler._delete_infs_nans(fitness).astype(self.dtype)

        return fitness, int(np.sum(eval_mask))

    def _evaluate_single_specimen(
        self, specimen: NDArray, n_evals: int, fitness_fn: Callable
    ) -> tuple[float, int]:
        in_bounds = bool(np.all((specimen >= self.lower) & (specimen <= self.upper)))
        do_eval = in_bounds and n_evals < self.budget
        val = fitness_fn(specimen) if do_eval else self.max_x
        return val, int(do_eval)

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def _make_logs(self):
        m = self.max_iter
        ft_log = np.zeros((m,), self.dtype) if self.log_ft else None
        value_log = np.zeros((m, self.population_size), self.dtype) if self.log_value else None
        mean_log = np.zeros((m,), self.dtype) if self.log_mean else None
        best_val_log = np.full((m,), np.inf, self.dtype) if self.log_best_val else None
        worst_val_log = np.full((m,), -np.inf, self.dtype) if self.log_worst_val else None
        return ft_log, value_log, mean_log, best_val_log, worst_val_log

    def _random_population(self) -> NDArray:
        """(lambda, N) - uniform in [0.8 * lower, 0.8 * upper] (R L202)."""
        return self.rng.uniform(
            0.8 * self.lower, 0.8 * self.upper, size=(self.population_size, self.n_dims)
        ).astype(self.dtype)

    def _prepare_population(self, population: NDArray | None) -> NDArray:
        if population is None:
            return self._random_population()
        population = np.asarray(population, dtype=self.dtype)
        expected_shape = (self.population_size, self.n_dims)
        if population.shape != expected_shape:
            raise ValueError(
                f"population must have shape (population_size, n_dims) = {expected_shape}, "
                f"got {population.shape}"
            )
        if not np.all((population >= self.lower) & (population <= self.upper)):
            raise ValueError(
                "provided initial population is out of bounds; "
                f"lower bound: {self.lower}, upper bound: {self.upper}"
            )
        return population

    def _initial_state_fields(self, seed: int, population: NDArray) -> dict:
        population_repaired = self.constraint_handler.repair(population)
        if self.lamarckism:
            population = population_repaired
        return dict(
            population=population,
            population_repaired=population_repaired,
            new_mean=self.init_point,
            cum_mean=(self.upper + self.lower) / 2,
            pop_mean=np.mean(population, axis=0),
            history=np.zeros((self.history_size, self.selection_size, self.n_dims), self.dtype),
            shift=np.zeros(self.n_dims, self.dtype),  # Δ(0) = 0
            ft_history=np.zeros(self.history_size, self.dtype),
            ft=np.asarray(self.initial_ft, self.dtype),
            hist_head=np.asarray(0, np.int32),
            diffs=np.zeros((self.population_size, self.n_dims), self.dtype),
            counter_repaired=np.asarray(0, np.int32),
            seed=seed,
        )

    def initialize(
        self,
        seed: int,
        population: NDArray | None,
        fitness_fn: Callable,
        n_evals: int = 0,
    ) -> DESState:
        """Initializes and evaluates the initial population (random if None).

        Like R/des_jax, best is NOT updated from the initial population.
        """
        self.rng = np.random.default_rng(seed)
        population = self._prepare_population(population)
        fields = self._initial_state_fields(seed, population)
        fitness, num_evaluated = self._evaluate_population(
            fields["population_repaired"], n_evals, fitness_fn
        )
        ft_log, value_log, mean_log, best_val_log, worst_val_log = self._make_logs()
        return DESState(
            fitness=fitness,
            best_fitness=np.asarray(np.inf, self.dtype),
            best_individual=np.zeros(self.n_dims, self.dtype),
            worst_fitness=np.max(fitness),
            iteration=np.asarray(0, np.int32),
            n_evals=n_evals + num_evaluated,
            restarts=np.asarray(0, np.int32),
            evaluated=np.asarray(True),
            stop_reached=np.asarray(False),
            ft_log=ft_log,
            value_log=value_log,
            mean_log=mean_log,
            best_val_log=best_val_log,
            worst_val_log=worst_val_log,
            **fields,
        )

    def initialize_for_ask_tell(self, seed: int, population: NDArray | None = None) -> DESState:
        self.rng = np.random.default_rng(seed)
        population = self._prepare_population(population)
        fields = self._initial_state_fields(seed, population)
        ft_log, value_log, mean_log, best_val_log, worst_val_log = self._make_logs()
        return DESState(
            fitness=np.full(self.population_size, np.inf, self.dtype),
            best_fitness=np.asarray(np.inf, self.dtype),
            best_individual=np.zeros(self.n_dims, self.dtype),
            worst_fitness=np.asarray(np.inf, self.dtype),
            iteration=np.asarray(0, np.int32),
            n_evals=0,
            restarts=np.asarray(0, np.int32),
            evaluated=np.asarray(False),
            stop_reached=np.asarray(False),
            ft_log=ft_log,
            value_log=value_log,
            mean_log=mean_log,
            best_val_log=best_val_log,
            worst_val_log=worst_val_log,
            **fields,
        )

    # ------------------------------------------------------------------
    # Diagnostic logs
    # ------------------------------------------------------------------

    def _update_logs(self, state: DESState, fitness_fn: Callable) -> DESState:
        any_logging = any(
            (self.log_ft, self.log_value, self.log_mean, self.log_best_val, self.log_worst_val)
        )
        if not any_logging:
            return state

        # buffer index: iteration, clipped to the buffer size
        idx = min(int(state.iteration), self.max_iter - 1)
        if self.log_ft:
            assert state.ft_log is not None
            ft_log = state.ft_log.copy()
            ft_log[idx] = state.ft
            state = dataclasses.replace(state, ft_log=ft_log)

        if self.log_value:
            assert state.value_log is not None
            value_log = state.value_log.copy()
            value_log[idx] = state.fitness
            state = dataclasses.replace(state, value_log=value_log)

        if self.log_mean:
            val, num_evaluated = self._evaluate_single_specimen(
                self.constraint_handler.repair(state.new_mean),
                state.n_evals,
                fitness_fn,
            )
            assert state.mean_log is not None
            mean_log = state.mean_log.copy()
            mean_log[idx] = val
            state = dataclasses.replace(
                state, mean_log=mean_log, n_evals=state.n_evals + num_evaluated
            )

        if self.log_best_val:
            assert state.best_val_log is not None
            prev = state.best_val_log[idx - 1] if idx > 0 else np.inf
            best_val_log = state.best_val_log.copy()
            best_val_log[idx] = min(prev, np.min(state.fitness))
            state = dataclasses.replace(state, best_val_log=best_val_log)

        if self.log_worst_val:
            assert state.worst_val_log is not None
            prev = state.worst_val_log[idx - 1] if idx > 0 else -np.inf
            worst_val_log = state.worst_val_log.copy()
            worst_val_log[idx] = max(prev, np.max(state.fitness))
            state = dataclasses.replace(state, worst_val_log=worst_val_log)

        return state

    # ------------------------------------------------------------------
    # New population generation
    # ------------------------------------------------------------------

    def _generate_new_population(self, state: DESState) -> DESState:
        iteration = state.iteration + 1
        head = int(state.hist_head) % self.history_size

        # Selection of the mu best
        selection = np.argsort(state.fitness, kind="stable")[: self.selection_size]
        selected_points = state.population[selection]

        # Write to the history buffer (normalized by the current ft)
        history = state.history.copy()
        history[head] = selected_points / state.ft

        # Selection mean s(t)
        new_mean = np.mean(selected_points, axis=0)

        # Shift: Δ(t+1) = (1 - c) * Δ(t) + c * (s(t) - m(t))
        c = self.shift_learning_rate
        shift = (1 - c) * state.shift + c * (new_mean - state.pop_mean)

        ft_history = state.ft_history.copy()
        ft_history[head] = state.ft

        # Sampling from history (only already-written slots)
        limit = min(int(iteration), self.history_size)
        rng = self.rng
        lam = self.population_size
        history_sample = rng.integers(0, limit, size=lam)
        x1sample = rng.integers(0, self.selection_size, size=lam)
        x2sample = rng.integers(0, self.selection_size, size=lam)
        shift_noise = rng.standard_normal(lam)  # N(0,1) per individual
        noise = rng.standard_normal((lam, self.n_dims))  # N(0,I) per individual

        # d = F * (x1 - x2) + E||N(0,I)|| * Δ * N(0,1) + ε * N(0,I)
        x1 = history[history_sample, x1sample]
        x2 = history[history_sample, x2sample]
        diffs = (
            self.mutation_scale * state.ft * (x1 - x2)
            + self.expected_norm * shift_noise[:, None] * shift
        )
        population = new_mean + diffs + self.noise_scale * noise
        population = self.constraint_handler._delete_infs_nans(population).astype(self.dtype)

        repaired_population = self.constraint_handler.repair(population)
        counter_repaired = np.int32(np.sum(np.any(population != repaired_population, axis=1)))

        if self.lamarckism:
            population = repaired_population

        pop_mean = np.mean(population, axis=0)

        return dataclasses.replace(
            state,
            population=population,
            population_repaired=repaired_population,
            new_mean=new_mean,
            pop_mean=pop_mean,
            shift=shift,
            history=history,
            ft_history=ft_history,
            hist_head=state.hist_head + 1,
            iteration=iteration,
            counter_repaired=counter_repaired,
            diffs=diffs,
        )

    # ------------------------------------------------------------------
    # Main iteration and ask/tell
    # ------------------------------------------------------------------

    def step(self, state: DESState, fitness_fn: Callable) -> DESState:
        state = self._update_logs(state, fitness_fn)
        state = self._generate_new_population(state)
        # The repaired points are evaluated; non-Lamarckian mode adds a penalty
        raw_fitness, num_evaled = self._evaluate_population(
            state.population_repaired, state.n_evals, fitness_fn
        )
        state = dataclasses.replace(state, n_evals=state.n_evals + num_evaled)
        state = self.constraint_handler.penalize(state, raw_fitness)
        stop = bool(state.fitness[0] <= self.stop_fitness)
        return dataclasses.replace(state, stop_reached=np.asarray(stop))

    def ask(self, state: DESState) -> tuple[NDArray, DESState]:
        """Returns the (repaired, always in-bounds) points to evaluate, (lambda, N)."""
        return state.population_repaired, state

    def tell(self, state: DESState, fitness: NDArray) -> DESState:
        """Registers fitness of the points returned by ask and generates a new population."""
        fitness = np.asarray(fitness, self.dtype)
        if fitness.shape != (self.population_size,):
            raise ValueError(
                f"fitness must have shape ({self.population_size},), got {fitness.shape}"
            )
        in_bounds = self._in_bounds_mask(state.population_repaired)
        masked = np.where(
            in_bounds, self.constraint_handler._delete_infs_nans(fitness), self.max_x
        ).astype(self.dtype)
        budget_left = max(self.budget - state.n_evals, 0)
        num_evaluated = min(int(np.sum(in_bounds)), budget_left)
        was_evaluated = bool(state.evaluated)
        state = dataclasses.replace(state, n_evals=state.n_evals + num_evaluated)

        if was_evaluated:
            state = self.constraint_handler.penalize(state, masked)
        else:
            # First evaluation: only worst is set (no penalty, no best update)
            state = dataclasses.replace(
                state, fitness=masked, worst_fitness=np.max(masked), evaluated=np.asarray(True)
            )

        stop = was_evaluated and bool(state.fitness[0] <= self.stop_fitness)
        state = dataclasses.replace(state, stop_reached=np.asarray(stop))
        return self._generate_new_population(state)

    def optimize(
        self,
        seed: int,
        population: NDArray | None,
        fitness_fn: Callable,
        max_iter: int | None = None,
    ) -> tuple[NDArray, NDArray, DESState]:
        """Full optimization with restarts until the budget is exhausted."""
        state = self.initialize(seed, population, fitness_fn)
        total_steps = 0
        while int(state.n_evals) < self.budget:
            if max_iter is not None and total_steps >= max_iter:
                break
            state = self.step(state, fitness_fn)
            total_steps += 1
            if bool(state.stop_reached) and state.n_evals < self.budget:
                best_fitness = state.best_fitness
                best_individual = state.best_individual
                restarts = state.restarts
                new_seed = int(self.rng.integers(2**32))
                state = self.initialize(new_seed, None, fitness_fn, state.n_evals)
                state = dataclasses.replace(
                    state,
                    best_fitness=best_fitness,
                    best_individual=best_individual,
                    restarts=restarts + 1,
                )
        return state.best_individual, state.best_fitness, state


def create_des_optimizer(
    n_dims: int,
    lower_bounds: NDArray,
    upper_bounds: NDArray,
    **kwargs,
) -> DES:
    """Convenience function creating a DES optimizer."""
    config = DESConfig(
        n_dims=n_dims,
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
        **kwargs,
    )
    return DES(config)
