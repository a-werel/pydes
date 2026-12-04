import dataclasses
import math
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from pydes.ConstraintHandler import ConstraintHandler
from pydes.DESConfig import DESConfig
from pydes.DESState import DESState
from pydes.F_Adapter import F_Adapter


class DES:
    def __init__(self, config: DESConfig, seed: int, f_adapter: F_Adapter | None = None):
        self.rng = np.random.default_rng(seed)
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
        # c_c, c_d, ε, c_ε from Fig. 4 of the DES paper (defaults as in DES.R)
        self.path_learning_rate = (
            float(config.path_learning_rate)
            if config.path_learning_rate is not None
            else 1.0 / math.sqrt(N)
        )
        self.diff_weight = (
            float(config.diff_weight)
            if config.diff_weight is not None
            else self.selection_size / (self.selection_size + 2)
        )
        self.epsilon = float(config.epsilon)
        self.epsilon_decay = (
            float(config.epsilon_decay) if config.epsilon_decay is not None else 2.0 / N**2
        )
        self.history_size = (
            int(config.history_size)
            if config.history_size is not None
            else int(math.ceil(6 + math.ceil(3 * math.sqrt(N))))
        )
        self.budget = int(config.budget) if config.budget is not None else 10000 * N
        self.log_buffer_size = (
            int(config.log_buffer_size)
            if config.log_buffer_size is not None
            else self.budget // (self.population_size + 1)
        )

        self.initial_ft = float(config.initial_ft)
        self.min_ft = float(config.min_ft)
        self.max_ft = float(config.max_ft)
        self.max_stalled_generations = int(config.max_stalled_generations)
        self.stop_fitness = float(config.stop_fitness)
        self.vectorized = bool(config.vectorized)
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

        # Optional F (σ) adaptation; None keeps F constant as in canonical DES
        self.f_adapter = f_adapter
        if self.f_adapter is not None:
            # DES uses equal weights, so μ_eff = μ
            self.f_adapter.setup(n_dims=N, mu_eff=self.selection_size)

        # m(1). None: the mean of the initial population, set in initialize*() (Fig. 4 line 3)
        self.init_point = (
            np.asarray(config.init_point).astype(dtype) if config.init_point is not None else None
        )
        self.evaluate_midpoint = bool(config.evaluate_midpoint)

        # Random generator. Created once here and reseeded in initialize*(seed),
        # so every run is reproducible and every iteration draws fresh numbers.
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
        # individuals are rows: (lambda, N); only the first budget_left rows can be evaluated
        row_idx = np.arange(population.shape[0])
        eval_mask = in_bounds & (row_idx < budget_left)

        fitness = np.full(population.shape[0], self.max_x, dtype=population.dtype)
        if np.any(eval_mask):
            if self.vectorized:
                # one call for all evaluated rows, shape (k, N) -> (k,)
                fitness[eval_mask] = np.asarray(fitness_fn(population[eval_mask]))
            else:
                # axis=1 -> fitness_fn receives each row (one individual, shape (N,))
                # apply_along_axis fails on 0 rows - hence the guard
                fitness[eval_mask] = np.apply_along_axis(fitness_fn, 1, population[eval_mask])

        num_evaled = int(np.sum(eval_mask))
        return fitness, num_evaled

    def _evaluate_single_specimen(
        self, specimen: NDArray, n_evals: int, fitness_fn: Callable
    ) -> tuple[NDArray, NDArray]:
        in_bounds = np.all((specimen >= self.lower) & (specimen <= self.upper))
        do_eval = in_bounds & (n_evals < self.budget)
        if not do_eval:
            val = self.max_x
        elif self.vectorized:
            val = np.asarray(fitness_fn(specimen[np.newaxis, :]))[0]
        else:
            val = fitness_fn(specimen)
        return val

    def _make_logs(self):
        m = self.log_buffer_size
        ft_log = np.zeros((m,), self.dtype) if self.log_ft else None
        value_log = np.zeros((m, self.population_size), self.dtype) if self.log_value else None
        mean_log = np.zeros((m,), self.dtype) if self.log_mean else None
        best_val_log = np.full((m,), np.inf, self.dtype) if self.log_best_val else None
        worst_val_log = np.full((m,), -np.inf, self.dtype) if self.log_worst_val else None
        return ft_log, value_log, mean_log, best_val_log, worst_val_log

    def _initial_state_fields(self, seed):
        return dict(
            new_mean=self.init_point,  # None -> replaced by the population mean in initialize*()
            cum_mean=(self.upper + self.lower) / 2,
            history=np.zeros((self.history_size, self.selection_size, self.n_dims), self.dtype),
            shift_history=np.zeros((self.history_size, self.n_dims), self.dtype),
            path_history=np.zeros((self.history_size, self.n_dims), self.dtype),
            ft_history=np.zeros(self.history_size, self.dtype),
            ft=np.asarray(self.initial_ft, self.dtype),
            hist_head=np.asarray(0, np.int32),
            diffs=np.zeros((self.population_size, self.n_dims), self.dtype),
            counter_repaired=np.asarray(0, np.int32),
            seed=seed,
        )

    def _validate_population(self, population: NDArray) -> NDArray:
        population = np.asarray(population, dtype=self.dtype)
        expected_shape = (self.population_size, self.n_dims)
        if population.shape != expected_shape:
            raise ValueError(
                f"population must have shape (population_size, n_dims) = {expected_shape}, "
                f"got {population.shape}"
            )

        population_in_bounds = np.all((population >= self.lower) & (population <= self.upper))
        if not population_in_bounds:
            raise ValueError(
                "provided initial population is out of bounds"
                f"lower bound: {self.lower}"
                f"upper bound: {self.upper}"
            )
        return population

    def initialize(
        self,
        seed: int,
        population: NDArray,
        fitness_fn: Callable,
        n_evals: int = 0,
    ) -> DESState:
        population = self._validate_population(population)
        # why do we need to use it inside initialize and initialize for ask tell if we are already doing it
        # in the constructor?
        self.rng = np.random.default_rng(seed)
        if self.f_adapter is not None:
            self.f_adapter.reset()  # fresh memory on every (re)start
        fields = self._initial_state_fields(seed)
        if fields["new_mean"] is None:
            fields["new_mean"] = np.mean(population, axis=0)  # m(1) (Fig. 4 line 3)
        fitness, num_evaluated = self._evaluate_population(population, n_evals, fitness_fn)
        n_evals += num_evaluated
        ft_log, value_log, mean_log, best_val_log, worst_val_log = self._make_logs()
        return DESState(
            population=population,
            population_repaired=population,  # validated above: already in bounds
            fitness=fitness,
            best_fitness=np.asarray(np.inf, self.dtype),
            best_individual=np.zeros(self.n_dims, self.dtype),
            worst_fitness=np.max(fitness),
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

    def initialize_for_ask_tell(self, seed: int, population: NDArray) -> DESState:
        self.rng = np.random.default_rng(seed)
        if self.f_adapter is not None:
            self.f_adapter.reset()
        fields = self._initial_state_fields(seed)
        if fields["new_mean"] is None:
            fields["new_mean"] = np.mean(np.asarray(population, self.dtype), axis=0)
        ft_log, value_log, mean_log, best_val_log, worst_val_log = self._make_logs()
        return DESState(
            fitness=np.full((self.population_size), np.inf, self.dtype),
            best_fitness=np.asarray(np.inf, self.dtype),
            best_individual=np.zeros(self.n_dims, self.dtype),
            worst_fitness=np.asarray(-np.inf, self.dtype),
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
            population=population,
            population_repaired=population,
            **fields,
        )

    def _update_logs(self, state: DESState, fitness_fn: Callable) -> DESState:
        any_logging = any(
            (self.log_ft, self.log_value, self.log_mean, self.log_best_val, self.log_worst_val)
        )
        if not any_logging:
            return state

        # buffer index is iteration - 1, clipped to the buffer size
        idx = np.minimum(state.iteration, self.log_buffer_size - 1)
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
            best_val_log[idx] = np.minimum(prev, np.min(state.fitness))
            state = dataclasses.replace(state, best_val_log=best_val_log)

        if self.log_worst_val:
            assert state.worst_val_log is not None
            prev = state.worst_val_log[idx - 1] if idx > 0 else np.inf
            worst_val_log = state.worst_val_log.copy()
            worst_val_log[idx] = np.maximum(prev, np.max(state.fitness))
            state = dataclasses.replace(state, worst_val_log=worst_val_log)

        return state

    def _generate_new_population(self, state: DESState, next_ft: float | None = None) -> DESState:
        # Where should Ft adaptaion happen?

        mu, lam, H = self.selection_size, self.population_size, self.history_size
        cc, cd = self.path_learning_rate, self.diff_weight

        iteration = state.iteration + 1  # t
        head = state.hist_head % H

        # Selection of the mu best points x^(t)
        selection = np.argsort(state.fitness)[:mu]
        selected_points = state.population[selection]

        # F that was used to sample state.population (σ(t) in sferyczne_csa.pdf)
        sampling_ft = state.ft

        # Write to the history buffer.
        # Points are stored divided by the F of their generation (PDF, note 3): diffs are
        # multiplied by the current F below, so F must not act twice. With constant F = 1
        # this is identical to canonical DES (only differences of stored points are used).
        history = state.history.copy()
        history[head] = selected_points / sampling_ft

        # m(t+1) - unweighted mean of the mu best (Fig. 4, line 6)
        old_mean = state.new_mean  # m(t): centre state.population was sampled around
        new_mean = np.mean(selected_points, axis=0)

        # Δ(t) = m(t+1) - m(t) (line 7); stored divided by F like the points
        shift = new_mean - old_mean
        shift_history = state.shift_history.copy()
        shift_history[head] = shift / sampling_ft

        # Evolution path p(t) (lines 8-12); previous path sits in the previous slot
        path_history = state.path_history.copy()
        if iteration == 1:
            path_history[head] = shift_history[head]
        else:
            prev_path = state.path_history[(head - 1) % H]
            path_history[head] = (1 - cc) * prev_path + math.sqrt(
                mu * cc * (2 - cc)
            ) * shift_history[head]

        ft_history = state.ft_history.copy()
        ft_history[head] = sampling_ft

        # F for the next generation: given from outside (ask/tell), adapted, or constant
        if next_ft is not None:
            ft_for_offspring = next_ft
        elif self.f_adapter is not None:
            ft_for_offspring = self.f_adapter.adapt(
                shift=shift,  # raw d(t); formula (2) removes the scale itself
                population=state.population,
                midpoint=old_mean,
                sigma=sampling_ft,
                best_fitness=state.best_fitness,
                fitness=state.fitness,  # selection fitness of state.population (PPMF)
                population_repaired=state.population_repaired,  # inside the bounds (PPMF)
            )
        else:
            ft_for_offspring = sampling_ft
        # Safeguard: an adapted F must stay finite and within [min_ft, max_ft]
        if not math.isfinite(float(ft_for_offspring)):
            ft_for_offspring = sampling_ft
        ft_for_offspring = min(self.max_ft, max(self.min_ft, float(ft_for_offspring)))

        # Sampling from history (lines 14-15): τ1, τ2, τ3 independent.
        # As in DES.R, the slot written in this iteration can also be drawn.
        limit = min(int(iteration), H)
        rng = self.rng
        tau1 = rng.integers(0, limit, size=lam)  # x^(t-τ1)
        tau2 = rng.integers(0, limit, size=lam)  # Δ^(t-τ2)
        tau3 = rng.integers(0, limit, size=lam)  # p^(t-τ3)
        j = rng.integers(0, mu, size=lam)
        k = rng.integers(0, mu, size=lam)
        shift_noise = rng.standard_normal(lam)  # N(0,1) per individual
        path_noise = rng.standard_normal(lam)  # N(0,1) per individual
        noise = rng.standard_normal((lam, self.n_dims))  # N(0, I)

        # Difference vectors d (lines 16-18)
        diffs = (
            math.sqrt(cd / 2) * (history[tau1, j] - history[tau1, k])
            + math.sqrt(cd) * shift_noise[:, np.newaxis] * shift_history[tau2]
            + math.sqrt(1 - cd) * path_noise[:, np.newaxis] * path_history[tau3]
        )

        # New population (lines 19-20)
        epsilon_t = self.epsilon * (1 - self.epsilon_decay) ** (iteration / 2)
        population = new_mean + ft_for_offspring * diffs + epsilon_t * noise

        # we really need a handle method that will do it automatically
        repaired_population = self.constraint_handler.repair(population)

        counter_repaired = np.sum(np.any(population != repaired_population, axis=1)).astype(
            np.int32
        )

        if self.lamarckism:
            population = repaired_population

        return dataclasses.replace(
            state,
            population=population,
            population_repaired=repaired_population,
            new_mean=new_mean,
            history=history,
            shift_history=shift_history,
            path_history=path_history,
            ft_history=ft_history,
            hist_head=state.hist_head + 1,
            iteration=iteration,
            ft=np.asarray(ft_for_offspring, self.dtype),
            counter_repaired=counter_repaired,
            diffs=diffs,
        )

    # Penalize should take a DES-state and penalize the repaired population
    def step(self, state: DESState, fitness_fn: Callable) -> DESState:
        state = self._update_logs(state, fitness_fn)
        state = self._generate_new_population(state)
        raw_fitness, num_evaluated = self._evaluate_population(
            state.population, state.n_evals, fitness_fn
        )
        repaired_population = self.constraint_handler.repair(state.population)

        penalty = self.constraint_handler.penalize(
            raw_fitness, state.population, repaired_population, state.worst_fitness
        )
        worst_fitness = max(state.worst_fitness, max(penalty))
        dataclasses.replace(
            state, worst_fitness=worst_fitness, n_evals=state.n_evals + num_evaluated
        )
        stop = (state.n_evals + num_evaluated) < self.budget and state.fitness[
            0
        ] <= self.stop_fitness
        return dataclasses.replace(state, stop=stop)

    def ask(self, state: DESState) -> tuple[NDArray, DESState]:
        return state.population, state

    def tell(
        self, population: NDArray, fitness: NDArray, state: DESState, next_ft: float | None = None
    ) -> DESState:
        population = np.asarray(population, self.dtype)
        fitness = np.asarray(fitness, self.dtype)
        budget_left = max(self.budget - state.n_evals, 0)

        # Mask: infeasible points get max_x (NaN/Inf would break sorting)
        in_bounds = np.all((population >= self.lower) & (population <= self.upper), axis=1)
        masked = np.where(in_bounds, self.constraint_handler._delete_infs_nans(fitness), self.max_x)
        # Temporary count: only feasible points were really evaluated
        num_evaled = min(int(np.sum(in_bounds)), budget_left)

        # Repair (only if needed) and penalty. Penalty uses worst from BEFORE this
        # evaluation (R L132); with worst = -inf at start nothing is penalized,
        # because the initial population is in bounds.
        if np.all(in_bounds):
            repaired = population
            penalized = masked
        else:
            repaired = self.constraint_handler.repair(population)
            penalized = self.constraint_handler.penalize(
                masked, population, repaired, state.worst_fitness
            )
            # Penalized (repaired) points were not evaluated by the fitness function
            was_repaired = np.any(population != repaired, axis=1)
            num_evaled = min(int(np.sum(~was_repaired)), budget_left)

        # Best from the RAW fitness, before penalty (R L326-333).
        # The stored point is the repaired one - only it is feasible.
        best_idx = int(np.argmin(masked))
        best_fitness, best_individual = state.best_fitness, state.best_individual
        if masked[best_idx] < best_fitness:
            best_fitness = masked[best_idx]
            best_individual = repaired[best_idx]

        # Worst from the RAW fitness of feasible points (max_x placeholders excluded,
        # otherwise the next penalty would overflow), updated after the penalty (R L336-339)
        feasible = np.where(in_bounds, masked, -np.inf)
        worst_fitness = np.maximum(state.worst_fitness, np.max(feasible))

        state = dataclasses.replace(
            state,
            population=population,
            population_repaired=repaired,
            fitness=penalized,
            best_fitness=best_fitness,
            best_individual=best_individual,
            worst_fitness=worst_fitness,
            n_evals=state.n_evals + num_evaled,
        )
        stop = bool(state.best_fitness <= self.stop_fitness)

        state = self._generate_new_population(state, next_ft=next_ft)
        return dataclasses.replace(state, evaluated=np.asarray(True), stop_reached=stop)

    def optimize(
        self, population: NDArray, fitness_fn: Callable, seed: int, max_iter: int | None = None
    ):
        """
        Returns: (best_fitness, best_individual)
        """
        state = self.initialize(seed, population, fitness_fn)
        total_steps_in_restarts = 0
        initial_fitness_pending = True
        stalled_generations = 0  # generations in a row without a single evaluated point
        while not self.stop(state, total_steps_in_restarts, max_iter):
            if state.stop_reached and (state.n_evals < self.budget):
                self.rng = np.random.default_rng(seed)
                best_individual = state.best_individual
                best_fitness = state.best_fitness
                restarts = state.restarts
                n_evals = state.n_evals
                state = self.initialize(seed, population, fitness_fn)
                state = dataclasses.replace(
                    state,
                    best_individual=best_individual,
                    best_fitness=best_fitness,
                    restarts=restarts + 1,
                    n_evals=n_evals,
                )
            population, state = self.ask(state)
            # Safeguard: a non-finite population is never evaluated, so n_evals would stop
            # growing and the loop below would never end
            if not np.all(np.isfinite(population)):
                break
            evals_before = state.n_evals
            if state.iteration == 0:
                fitness = state.fitness
                if initial_fitness_pending:
                    state = dataclasses.replace(state, n_evals=0)
                    initial_fitness_pending = False
            else:
                fitness, _ = self._evaluate_population(population, state.n_evals, fitness_fn)
            midpoint = state.new_mean  # m(t): the point this population was generated around
            state = self.tell(population, fitness, state)
            total_steps_in_restarts += 1
            # Safeguard: stop if nothing could be evaluated for too long (budget never used up).
            # Counts population evaluations only, so a feasible midpoint can't hide a stall.
            stalled_generations = stalled_generations + 1 if state.n_evals == evals_before else 0
            if stalled_generations >= self.max_stalled_generations:
                break
            state = self._evaluate_midpoint(state, midpoint, fitness_fn)
        return state.best_fitness, state.best_individual

    def _evaluate_midpoint(self, state: DESState, midpoint: NDArray, fitness_fn: Callable):
        """evaluate(X(t), m(t)) from Fig. 4 (lines 4, 22): the midpoint is evaluated after its
        population, counts towards the budget and the best-so-far result, but is not added to
        the population ("The midpoint should not be included in the population", Sec. IV).
        Skipped when disabled, out of budget or outside the bounds (infeasible points are never
        evaluated). Only optimize() does this; an external ask/tell loop has to do it itself."""
        in_bounds = bool(np.all((midpoint >= self.lower) & (midpoint <= self.upper)))
        if not (self.evaluate_midpoint and in_bounds and state.n_evals < self.budget):
            return state
        if self.vectorized:
            value = np.asarray(fitness_fn(midpoint[np.newaxis, :]))[0]
        else:
            value = fitness_fn(midpoint)
        value = float(self.constraint_handler._delete_infs_nans(np.asarray(value)))
        best_fitness, best_individual = state.best_fitness, state.best_individual
        if value < best_fitness:
            best_fitness, best_individual = np.asarray(value, self.dtype), np.array(midpoint)
        return dataclasses.replace(
            state,
            n_evals=state.n_evals + 1,
            best_fitness=best_fitness,
            best_individual=best_individual,
        )

    def stop(self, state: DESState, total_steps_in_restarts: int, max_iter: int | None = None):
        return (
            max_iter is not None and total_steps_in_restarts >= max_iter
        ) or state.n_evals >= self.budget


def create_des_optimizer(
    n_dims: int,
    lower_bounds: NDArray,
    upper_bounds: NDArray,
    seed: int,
    **kwargs,
) -> DES:
    """Convenience function creating a DES optimizer."""
    config = DESConfig(
        n_dims=n_dims,
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
        **kwargs,
    )
    return DES(config, seed)
