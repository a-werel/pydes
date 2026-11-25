import dataclasses
import math
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from pydes.ConstraintHandler import ConstraintHandler
from pydes.DESConfig import DESConfig
from pydes.DESState import DESState


class DES:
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

        # Config paremeters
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

        # Boundary constraint handling (also validates lower < upper)
        self.constraint_handler = ConstraintHandler(
            self.bchm_config,
            self.lower,
            self.upper,
            self.population_size,
            self.selection_size,
        )

        # Starting point for new_mean. Default: interval midpoint.
        if config.init_point is not None:
            self.init_point = np.asarray(config.init_point).astype(dtype)
        else:
            self.init_point = (self.upper + self.lower) / 2

        ## do we need cc and cp in canonical implementation?

        # Random generator. Created once here and reseeded in initialize*(seed),
        # so every run is reproducible and every iteration draws fresh numbers.
        self.rng = np.random.default_rng()

        # Diagnostic logging
        self.log_ft = bool(config.log_ft or config.log_all)
        self.log_value = bool(config.log_value or config.log_all)
        self.log_mean = bool(config.log_mean or config.log_all)
        self.log_best_val = bool(config.log_best_val or config.log_all)
        self.log_worst_val = bool(config.log_worst_val or config.log_all)

        # weights - mechanism adapted from CMAES, do we need it in canonical implementation?

    def _evaluate_population(
        self, population: NDArray, n_evals: int, fitness_fn: Callable
    ) -> tuple[NDArray, int]:
        in_bounds = ~self.constraint_handler._infeasible_mask(population)
        budget_left = self.budget - n_evals
        col_idx = np.arange(population.shape[1])
        eval_mask = in_bounds & (col_idx < budget_left)

        fitness = np.full(population.shape[0], self.max_x, dtype=population.dtype)
        if np.any(eval_mask):
            # apply_along_axis fails on 0 columns - hence the guard
            fitness[eval_mask] = np.apply_along_axis(fitness_fn, 1, population[eval_mask])

        num_evaled = int(np.sum(eval_mask))
        return fitness, num_evaled

    def _evaluate_single_specimen(
        self, specimen: NDArray, n_evals: int, fitness_fn: Callable
    ) -> tuple[NDArray, NDArray]:
        in_bounds = np.all((specimen >= self.lower) & (specimen <= self.upper))
        do_eval = in_bounds & (n_evals < self.budget)
        val = fitness_fn(specimen)
        val = fitness_fn(specimen) if do_eval else self.max_x
        return val

    def _make_logs(self):
        m = self.max_iter
        ft_log = np.zeros((m,), self.dtype) if self.log_ft else None
        value_log = np.zeros((m, self.population_size), self.dtype) if self.log_value else None
        mean_log = np.zeros((m,), self.dtype) if self.log_mean else None
        best_val_log = np.full((m,), np.inf, self.dtype) if self.log_best_val else None
        worst_val_log = np.full((m,), -np.inf, self.dtype) if self.log_worst_val else None
        return ft_log, value_log, mean_log, best_val_log, worst_val_log

    def _initial_state_fields(self, seed):
        return dict(
            new_mean=self.init_point,
            cum_mean=(self.upper + self.lower) / 2,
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
        population: NDArray,
        fitness_fn: Callable,
        n_evals: int = 0,
    ) -> DESState:
        population = np.asarray(population, dtype=self.dtype)
        expected_shape = (self.population_size, self.n_dims)
        if population.shape != expected_shape:
            raise ValueError(
                f"population must have shape (population_size, n_dims) = {expected_shape}, "
                f"got {population.shape}"
            )

        asrt = np.all(population >= self.lower and population <= self.upper)
        if not asrt:
            raise ValueError(
                "provided initial population is out of bounds"
                f"lower bound: {self.lower}"
                f"upper bound: {self.upper}"
            )

        self.rng = np.random.default_rng(seed)
        fields = self._initial_state_fields(seed)
        fitness, num_evaluated = self._evaluate_population(population, n_evals, fitness_fn)
        n_evals += num_evaluated
        ft_log, value_log, mean_log, best_val_log, worst_val_log = self._make_logs()
        return DESState(
            fitness=fitness,
            best_fitness=np.asarray(np.inf, self.dtype),
            best_individual=np.zeros(self.n_dims, self.dtype),
            iteration=np.asarray(0, np.int32),
            n_evals=n_evals,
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

    def initialize_for_ask_tell(self, seed: int) -> DESState:
        self.rng = np.random.default_rng(seed)
        fields = self._initial_state_fields(seed)
        ft_log, value_log, mean_log, best_val_log, worst_val_log = self._make_logs()
        return DESState(
            fitness=np.full((self.population_size), np.inf, self.dtype),
            best_fitness=np.asarray(np.inf, self.dtype),
            best_individual=np.zeros(self.n_dims, self.dtype),
            worst_fitness=np.asarray(np.inf, self.dtype),
            iteration=np.asarray(0, np.int32),
            n_evals=0,
            restarts=np.asarray(0, np.int32),
            evaluated=False,
            stop_reached=False,
            ft_log=ft_log,
            value_log=value_log,
            mean_log=mean_log,
            best_val_log=best_val_log,
            worst_val_log=worst_val_log,
            **fields,
        )

    def _update_logs(self, state: DESState, fitness_fn: Callable) -> DESState:
        any_logging = any(
            (self.log_ft, self.log_value, self.log_mean, self.log_best_val, self.log_worst_val)
        )
        if not any_logging:
            return state

        # buffer index is iteration - 1, clipped to the buffer size
        idx = np.minimum(state.iteration, self.max_iter - 1)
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
                self.constraint_handler.bounce_back_boundary(state.new_mean, state.fitness),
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
            prev = np.where(
                idx > 0, state.best_val_log[np.maximum(idx - 1, 0)], np.asarray(np.inf, self.dtype)
            )
            best_val_log = state.best_val_log.copy()
            best_val_log[idx] = np.minimum(prev, np.min(state.fitness))
            state = dataclasses.replace(state, best_val_log=best_val_log)

        if self.log_worst_val:
            assert state.worst_val_log is not None
            prev = np.where(
                idx > 0,
                state.worst_val_log[np.maximum(idx - 1, 0)],
                np.asarray(-np.inf, self.dtype),
            )
            worst_val_log = state.worst_val_log.copy()
            worst_val_log[idx] = np.maximum(prev, np.max(state.fitness))
            state = dataclasses.replace(state, worst_val_log=worst_val_log)

        return state

    def _generate_new_population(self, state: DESState) -> DESState:
        # Where should Ft adaptaion happen?
        
        iteration = state.iteration + 1
        head = state.hist_head % self.history_size

        # Selection
        selection = np.argsort(state.fitness)[: self.selection_size]
        selected_points = state.population[selection]

        # Write to the history buffer
        history = state.history.copy()
        history[head] = selected_points / state.ft

        # Calculate selection mean s(t)
        new_mean = np.mean(selected_points, axis=0)

        # Shift: Δ(t+1) = (1 - c) * Δ(t) + c * (s(t) - m(t))
        c = self.shift_learning_rate
        shift = (1 - c) * state.shift + c * (new_mean - state.pop_mean)

        # FtHistory, definitelly before this step, we don't want to save the old ft twice
        ft_history = state.ft_history.copy()
        ft_history[head] = state.ft
        
        # Skip the evolution path as it is not included in the canonical version
        
        # Sampling from history
        limit = np.minimum(iteration, self.history_size)
        rng = self.rng
        history_sample = rng.integers(0, limit, size=self.population_size)
        x1sample = rng.integers(0, self.selection_size, size=self.population_size)
        x2sample = rng.integers(0, self.selection_size, size=self.population_size)
        shift_noise = rng.standard_normal(self.population_size)  # N(0,1) per individual
        noise = rng.standard_normal((self.population_size, self.n_dims))  # ε·N(0,I) term

        # Differences
        x1 = history[history_sample, x1sample]
        x2 = history[history_sample, x2sample]
        # TODO: δ scaling of the shift term (from the paper) - for now δ = 1
        diffs = state.ft * (x1 - x2) + shift_noise[:, None] * shift
        population = new_mean + diffs + noise
        # we really need a handle method that will do it automatically
        repaired_population = self.constraint_handler.repair(population)
        
        counter_repaired = np.sum(np.any(population != repaired_population), axis=1).astype(np.int32)
        
        if self.lamarckism:
            population = repaired_population
            
        pop_mean = np.mean(population)
        
        return dataclasses.replace(state,
            population=population,
            population_repaired=repaired_population,
            new_mean=new_mean,
            pop_mean=pop_mean,
            history=history,
            ft_history=ft_history,
            hist_head=state.hist_head + 1,
            iteration=iteration,
            counter_repaired=counter_repaired,
            diffs=diffs,
        )
    
    # Penalize should take a DES-state and penalize the repaired population
    
    
            
        