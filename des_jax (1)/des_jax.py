"""
DES (Differential Evolution Strategy) - faithful port of the algorithm from
DES.R to JAX.

The port reproduces the semantics of the original R code (DES.R) line by
line; comments reference lines of the R file (e.g. "R L294"). Quirks of the
original are preserved (marked as QUIRK), and where R has a probable bug a
configuration flag is provided.

Key R semantics:
- minimization, lower fitness = better,
- out-of-bounds points get double.xmax WITHOUT evaluation (fn_, R L91-98),
- counteval grows only for actual evaluations of in-bounds points,
  the budget is never exceeded (fn_l truncates and pads with xmax, R L103-113),
- the UNREPAIRED population is evaluated; non-Lamarckian penalty (fn_d, R L124-144),
- best is updated from the RAW fitness, before the penalty (R L326-333),
- outer restart loop while(counteval<budget) (R L188) - after stopfitness
  the algorithm restarts while keeping the global best,
- Ft adaptation remains disabled (as in R, R L271-273).

Interface:
- DES(DESConfig(...)) -> optimizer
- initialize(key, fitness_fn) / init_ask(key) -> state
- step(state, fitness_fn) / ask(state) + tell(state, fitness)
- optimize(fitness_fn, key, max_iter=None) -> (best_x, best_f, state)

Requirements: jax, chex. jax_enable_x64 is recommended (R computes in double
precision). When used inside EvoX/EvoRL, the method is registered as DEeS
due to the name clash with evox.algorithms.DES.
"""

import math
from functools import partial
from typing import Callable, Optional, Tuple

import chex
import jax
import jax.numpy as jnp
from jax import random


@chex.dataclass
class DESConfig:
    """DES configuration. Default values (None) are resolved in
    DES.__init__ into plain object attributes (config is not mutated)."""
    n_dims: int
    lower_bounds: chex.Array
    upper_bounds: chex.Array

    init_ft: float = 1.0                 # R: initFt (L49)
    budget: Optional[int] = None         # R: budget (L52), default 10000*N
    lambda_: Optional[int] = None        # R: lambda (L53), default 4*N
    mu: Optional[int] = None             # R: mu (L56), default floor(lambda/2)
    cc: Optional[float] = None           # R: ccum (L61), default mu/(mu+2)
    cp: Optional[float] = None           # R: cp (L63), default 1/sqrt(N)
    hist_size: Optional[int] = None      # R: history (L67)
    path_length: int = 6                 # R: pathLength (L62) - only used for Ft (disabled)
    max_iter: Optional[int] = None       # R: maxit (L64), size of the log buffers
    tol: float = 1e-12                   # R: tol (L69)
    stop_fitness: float = -jnp.inf       # R: stopfitness (L50)
    lamarckism: bool = False             # R: Lamarckism (L88)

    # R: par (L1) - starting point for newMean (R L215). Default: interval midpoint.
    init_point: Optional[chex.Array] = None

    # Detection of repaired individuals in the non-Lamarckian penalty (fn_d, R L129).
    # "all" - faithful to R (apply(P!=P_repaired,2,all), probable bug in R),
    # "any" - penalize when any coordinate was changed.
    repaired_detect_mode: str = "all"

    # Diagnostic logs (R L74-82)
    log_all: bool = False
    log_ft: bool = False
    log_value: bool = False
    log_mean: bool = False
    log_best_val: bool = False
    log_worst_val: bool = False


@chex.dataclass
class DESState:
    """DES algorithm state (pytree)."""
    population: chex.Array            # (N, lambda) - population (may be out of bounds)
    population_repaired: chex.Array   # (N, lambda) - population after bounce-back (R L305)
    fitness: chex.Array               # (lambda,) - fitness used for selection (with penalty)
    best_fitness: chex.Array
    best_individual: chex.Array       # (N,)
    worst_fitness: chex.Array         # R: worst.fit (L155, L217)
    new_mean: chex.Array              # R: newMean (L215)
    old_mean: chex.Array              # R: oldMean (L214)
    cum_mean: chex.Array              # R: cumMean (L204)
    pop_mean: chex.Array              # R: popMean (L220, L317)
    history: chex.Array               # (hist_size, N, mu) - R: history (L198)
    d_mean: chex.Array                # (N, hist_size) - R: dMean (L180)
    pc: chex.Array                    # (N, hist_size) - R: pc (L182)
    ft_history: chex.Array            # (hist_size,) - R: FtHistory (L181)
    ft: chex.Array                    # R: Ft (L199) - always = initFt (adaptation disabled)
    hist_head: chex.Array             # history write counter; slot = hist_head % hist_size
    iteration: chex.Array
    n_evals: chex.Array               # R: counteval (L70)
    restarts: chex.Array              # R: restart.number (L186)
    evaluated: chex.Array             # whether the current population already has fitness (ask/tell)
    stop_reached: chex.Array          # R: "Stop fitness reached." (L362-364)
    counter_repaired: chex.Array      # R: counterRepaired (L230, L307-311)
    diffs: chex.Array                 # (N, lambda) - last diffs (diagnostics/tests)
    key: chex.PRNGKey

    # Diagnostic logs: preallocated fixed-size buffers (max_iter) - C1
    ft_log: Optional[chex.Array] = None        # (max_iter,)
    value_log: Optional[chex.Array] = None     # (max_iter, lambda)
    mean_log: Optional[chex.Array] = None      # (max_iter,)
    best_val_log: Optional[chex.Array] = None  # (max_iter,)
    worst_val_log: Optional[chex.Array] = None # (max_iter,)


class DES:
    """DES: Differential Evolution Strategy (port of DES.R)."""

    def __init__(self, config: DESConfig):
        self.config = config
        N = int(config.n_dims)

        lb = jnp.asarray(config.lower_bounds)
        ub = jnp.asarray(config.upper_bounds)
        dtype = jnp.result_type(lb.dtype, ub.dtype, jnp.float32)
        self.dtype = dtype
        self.lower = lb.astype(dtype)
        self.upper = ub.astype(dtype)
        self.n_dims = N
        # Equivalent of .Machine$double.xmax (R L97) for the given precision.
        self.xmax = jnp.finfo(dtype).max

        # Parameters with R defaults (L48-69) - without mutating config.
        self.lambda_ = int(config.lambda_) if config.lambda_ is not None else 4 * N
        self.mu = int(config.mu) if config.mu is not None else self.lambda_ // 2
        self.cc = float(config.cc) if config.cc is not None else self.mu / (self.mu + 2)
        self.cp = float(config.cp) if config.cp is not None else 1.0 / math.sqrt(N)
        self.hist_size = (int(config.hist_size) if config.hist_size is not None
                          else int(math.ceil(6 + math.ceil(3 * math.sqrt(N)))))
        self.budget = int(config.budget) if config.budget is not None else 10000 * N
        self.max_iter = (int(config.max_iter) if config.max_iter is not None
                         else self.budget // (self.lambda_ + 1))
        self.init_ft = float(config.init_ft)
        self.tol = float(config.tol)
        self.stop_fitness = float(config.stop_fitness)
        self.lamarckism = bool(config.lamarckism)
        if config.repaired_detect_mode not in ("all", "any"):
            raise ValueError("repaired_detect_mode must be 'all' or 'any'")
        self.repaired_detect_mode = config.repaired_detect_mode

        # Starting point newMean - R: par (L215). Default: interval midpoint.
        if config.init_point is not None:
            self.init_point = jnp.asarray(config.init_point, dtype=dtype)
        else:
            self.init_point = (self.upper + self.lower) / 2

        # Selection weights (R L57-58, L191-192) and population weights (R L193-194).
        mu = self.mu
        weights = jnp.log(mu + 1) - jnp.log(jnp.arange(1, mu + 1, dtype=dtype))
        self.weights = (weights / jnp.sum(weights)).astype(dtype)
        lam = self.lambda_
        weights_pop = jnp.log(lam + 1) - jnp.log(jnp.arange(1, lam + 1, dtype=dtype))
        self.weights_pop = (weights_pop / jnp.sum(weights_pop)).astype(dtype)

        # Chi_N constant for step size adaptation (R L228).
        # S7 (documented deviation): for N <= 100 the exact formula
        # sqrt(2)*Gamma((N+1)/2)/Gamma(N/2) is used; for N > 100 the
        # approximation sqrt(N) is used, faithful to the original .py port.
        # R uses the exact formula for all N (R L228).
        # NOTE: without jax_enable_x64, float32 gamma overflows for roughly
        # 72 <= N <= 100 (chi_n becomes inf/nan) - x64 recommended.
        if N <= 100:
            self.chi_n = jnp.sqrt(2) * jax.scipy.special.gamma((N + 1) / 2) / jax.scipy.special.gamma(N / 2)
        else:
            self.chi_n = jnp.sqrt(N)
        self.hist_norm = 1.0 / math.sqrt(2.0)  # R L229

        # Logs
        self.log_ft = bool(config.log_ft or config.log_all)
        self.log_value = bool(config.log_value or config.log_all)
        self.log_mean = bool(config.log_mean or config.log_all)
        self.log_best_val = bool(config.log_best_val or config.log_all)
        self.log_worst_val = bool(config.log_worst_val or config.log_all)

        asrt = jnp.all(self.lower < self.upper)  # R L149
        if not bool(asrt):
            raise ValueError("lower < upper is required in every dimension")

    # ------------------------------------------------------------------
    # Helper functions
    # ------------------------------------------------------------------

    def _delete_infs_nans(self, x: chex.Array) -> chex.Array:
        """deleteInfsNaNs: NaN/Inf -> double.xmax (R L413-417)."""
        return jnp.where(jnp.isnan(x) | jnp.isinf(x), self.xmax, x)

    @partial(jax.jit, static_argnums=(0,))
    def bounce_back_boundary(self, x: chex.Array) -> chex.Array:
        """bounceBackBoundary2 (R L32-43), vectorized.

        R repairs recursively; each repair (modulo interval length) lands
        within bounds, so two passes suffice (the first repairs finite
        values, the second - after deleteInfsNaNs - infinite values).
        """
        span = self.upper - self.lower

        def one_pass(v):
            v = jnp.where(v < self.lower,
                          self.lower + jnp.abs(self.lower - v) % span, v)
            v = jnp.where(v > self.upper,
                          self.upper - jnp.abs(self.upper - v) % span, v)
            return v

        x = self._delete_infs_nans(x)
        x = one_pass(x)
        x = self._delete_infs_nans(x)
        x = one_pass(x)
        return x

    def _bounce_back_pop(self, pop: chex.Array) -> chex.Array:
        """Bounce-back for the whole population (columns) - R L205, L305."""
        return jax.vmap(self.bounce_back_boundary, in_axes=1, out_axes=1)(pop)

    def _eval_population_fnl(
        self, population: chex.Array, n_evals: chex.Array, fitness_fn: Callable
    ) -> Tuple[chex.Array, chex.Array]:
        """fn_l + fn_ for a matrix (R L91-121).

        The UNREPAIRED population is evaluated (S1). Out-of-bounds points
        get double.xmax without evaluation; counteval grows only for
        evaluations of in-bounds points; when less budget remains than
        columns, only the first columns are evaluated, the rest get xmax
        (R L103-113).
        """
        in_bounds = jnp.all(
            (population >= self.lower[:, None]) & (population <= self.upper[:, None]),
            axis=0,
        )
        bud_left = self.budget - n_evals  # R L107: budLeft <- budget-counteval
        col_idx = jnp.arange(population.shape[1])
        eval_mask = in_bounds & (col_idx < bud_left)
        vals = jax.vmap(fitness_fn, in_axes=1)(population)
        fitness = jnp.where(eval_mask, vals, self.xmax)
        n_new = jnp.sum(eval_mask).astype(jnp.int32)
        return fitness, n_new

    def _eval_single_fnl(
        self, x: chex.Array, n_evals: chex.Array, fitness_fn: Callable
    ) -> Tuple[chex.Array, chex.Array]:
        """fn_l for a single point (R L115-120) + fn_ (R L91-98)."""
        in_bounds = jnp.all((x >= self.lower) & (x <= self.upper))
        do_eval = in_bounds & (n_evals < self.budget)
        val = fitness_fn(x)
        val = jnp.where(do_eval, val, self.xmax)
        return val, do_eval.astype(jnp.int32)

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def _make_logs(self):
        """Preallocated log buffers of fixed size max_iter (C1)."""
        m = self.max_iter
        ft_log = jnp.zeros((m,), self.dtype) if self.log_ft else None
        value_log = jnp.zeros((m, self.lambda_), self.dtype) if self.log_value else None
        mean_log = jnp.zeros((m,), self.dtype) if self.log_mean else None
        best_val_log = jnp.full((m,), jnp.inf, self.dtype) if self.log_best_val else None
        worst_val_log = jnp.full((m,), -jnp.inf, self.dtype) if self.log_worst_val else None
        return ft_log, value_log, mean_log, best_val_log, worst_val_log

    def _initial_state_fields(self, key: chex.PRNGKey):
        """Common initialization of population and buffers (R L196-230)."""
        N, lam, mu, hs = self.n_dims, self.lambda_, self.mu, self.hist_size
        key, pop_key = random.split(key)
        # R L202: population <- replicate(lambda, runif(N, 0.8*lower, 0.8*upper))
        population = random.uniform(
            pop_key, shape=(N, lam), dtype=self.dtype,
            minval=0.8 * self.lower[:, None],
            maxval=0.8 * self.upper[:, None],
        )
        population_repaired = self._bounce_back_pop(population)  # R L205
        if self.lamarckism:
            # R L207-209: with Lamarckism the initial population is repaired
            population = population_repaired
        # R L220: popMean <- drop(population %*% weightsPop)
        pop_mean = population @ self.weights_pop
        fields = dict(
            population=population,
            population_repaired=population_repaired,
            new_mean=self.init_point,              # R L215: newMean <- par
            old_mean=jnp.zeros(N, self.dtype),     # R L214: oldMean <- numeric(N)
            cum_mean=(self.upper + self.lower) / 2,  # R L204
            pop_mean=pop_mean,
            history=jnp.zeros((hs, N, mu), self.dtype),
            d_mean=jnp.zeros((N, hs), self.dtype),
            pc=jnp.zeros((N, hs), self.dtype),
            ft_history=jnp.zeros((hs,), self.dtype),
            ft=jnp.asarray(self.init_ft, self.dtype),  # R L199: Ft <- initFt
            hist_head=jnp.asarray(0, jnp.int32),
            diffs=jnp.zeros((N, lam), self.dtype),
            counter_repaired=jnp.asarray(0, jnp.int32),
            key=key,
        )
        return fields

    @partial(jax.jit, static_argnums=(0, 2))
    def initialize(
        self, key: chex.PRNGKey, fitness_fn: Callable, n_evals: chex.Array = 0
    ) -> DESState:
        """Initialization with evaluation of the initial population (R L201-230).

        QUIRK (R L213-217): best is NOT updated from the initial population
        fitness - only the first loop iteration sets it.
        worst.fit <- max(fitness) (R L217) - K4.
        """
        n_evals = jnp.asarray(n_evals, jnp.int32)
        fields = self._initial_state_fields(key)
        fitness, n_new = self._eval_population_fnl(
            fields["population"], n_evals, fitness_fn
        )  # R L213: fitness <- fn_l(population)
        n_evals = n_evals + n_new
        ft_log, value_log, mean_log, best_val_log, worst_val_log = self._make_logs()
        return DESState(
            fitness=fitness,
            best_fitness=jnp.asarray(jnp.inf, self.dtype),
            best_individual=jnp.zeros(self.n_dims, self.dtype),
            worst_fitness=jnp.max(fitness),  # R L217 - never -inf (K4)
            iteration=jnp.asarray(0, jnp.int32),
            n_evals=n_evals,
            restarts=jnp.asarray(0, jnp.int32),
            evaluated=jnp.asarray(True),
            stop_reached=jnp.asarray(False),
            ft_log=ft_log, value_log=value_log, mean_log=mean_log,
            best_val_log=best_val_log, worst_val_log=worst_val_log,
            **fields,
        )

    @partial(jax.jit, static_argnums=(0,))
    def init_ask(self, key: chex.PRNGKey) -> DESState:
        """Initialization for the ask/tell interface (no evaluation)."""
        fields = self._initial_state_fields(key)
        ft_log, value_log, mean_log, best_val_log, worst_val_log = self._make_logs()
        return DESState(
            fitness=jnp.full((self.lambda_,), jnp.inf, self.dtype),
            best_fitness=jnp.asarray(jnp.inf, self.dtype),
            best_individual=jnp.zeros(self.n_dims, self.dtype),
            worst_fitness=jnp.asarray(jnp.inf, self.dtype),
            iteration=jnp.asarray(0, jnp.int32),
            n_evals=jnp.asarray(0, jnp.int32),
            restarts=jnp.asarray(0, jnp.int32),
            evaluated=jnp.asarray(False),
            stop_reached=jnp.asarray(False),
            ft_log=ft_log, value_log=value_log, mean_log=mean_log,
            best_val_log=best_val_log, worst_val_log=worst_val_log,
            **fields,
        )

    # ------------------------------------------------------------------
    # Diagnostic logs (R L241-248)
    # ------------------------------------------------------------------

    def _update_logs(self, state: DESState, fitness_fn: Callable) -> DESState:
        """Logs at the top of the iteration (R L241-248), preallocated buffer (C1).

        Note (faithful to R): log.mean evaluates the repaired newMean via fn_l,
        which increases counteval (R L243).
        """
        if not (self.log_ft or self.log_value or self.log_mean
                or self.log_best_val or self.log_worst_val):
            return state
        # buffer index: iteration-1; clipped to the buffer size
        idx = jnp.minimum(state.iteration, self.max_iter - 1)
        if self.log_ft:
            state = state.replace(ft_log=state.ft_log.at[idx].set(state.ft))
        if self.log_value:
            state = state.replace(
                value_log=state.value_log.at[idx].set(state.fitness))
        if self.log_mean:
            # R L243: fn_l(bounceBackBoundary2(newMean))
            val, dn = self._eval_single_fnl(
                self.bounce_back_boundary(state.new_mean), state.n_evals, fitness_fn)
            state = state.replace(mean_log=state.mean_log.at[idx].set(val),
                                  n_evals=state.n_evals + dn)
        if self.log_best_val:
            # R L246: min(previous minimum, min(fitness))
            prev = jnp.where(idx > 0, state.best_val_log[jnp.maximum(idx - 1, 0)],
                             jnp.asarray(jnp.inf, self.dtype))
            state = state.replace(
                best_val_log=state.best_val_log.at[idx].set(
                    jnp.minimum(prev, jnp.min(state.fitness))))
        if self.log_worst_val:
            # R L247: max(previous maximum, max(fitness))
            prev = jnp.where(idx > 0, state.worst_val_log[jnp.maximum(idx - 1, 0)],
                             jnp.asarray(-jnp.inf, self.dtype))
            state = state.replace(
                worst_val_log=state.worst_val_log.at[idx].set(
                    jnp.maximum(prev, jnp.max(state.fitness))))
        return state

    # ------------------------------------------------------------------
    # New population generation (R L234-317)
    # ------------------------------------------------------------------

    def _generate(self, state: DESState) -> DESState:
        """One iteration of the generating part: selection -> history -> means
        -> pc -> history sampling -> diffs -> new population -> repair."""
        N, lam, mu, hs = self.n_dims, self.lambda_, self.mu, self.hist_size
        dtype = self.dtype

        iteration = state.iteration + 1                     # R L234
        head = state.hist_head % hs                         # R L235 (0-based)

        # Selection of mu best (R L251-252)
        selection = jnp.argsort(state.fitness)[:mu]
        selected_points = state.population[:, selection]

        # Write to the history buffer (R L255-256); histNorm = 1/sqrt(2) (R L229)
        history = state.history.at[head].set(selected_points * self.hist_norm / state.ft)

        # Weighted selection mean (R L259-260)
        old_mean = state.new_mean
        new_mean = selected_points @ self.weights

        # dMean (R L263-264)
        d_mean = state.d_mean.at[:, head].set((new_mean - state.pop_mean) / state.ft)

        step_vec = (new_mean - old_mean) / state.ft         # R L266

        # FtHistory (R L269); Ft adaptation disabled as in R (L271-273)
        ft_history = state.ft_history.at[head].set(state.ft)

        # Evolution path pc (R L276-279)
        pc_prev = jnp.where(head == 0, jnp.zeros(N, dtype), state.pc[:, head - 1])
        pc_entry = (1 - self.cp) * pc_prev + math.sqrt(mu * self.cp * (2 - self.cp)) * step_vec
        pc = state.pc.at[:, head].set(pc_entry)

        # Sampling from history (R L282-287)
        limit = jnp.minimum(iteration, hs)                  # R L282
        key, k1, k2, k3, k4, k5, k6, k7 = random.split(state.key, 8)
        history_sample = random.randint(k1, (lam,), 0, limit)   # R L283
        history_sample2 = random.randint(k2, (lam,), 0, limit)  # R L284
        # C2: vectorized sampleFromHistory - a single randint with shape=(lambda,)
        # QUIRK (R L286-287): x1sample and x2sample drawn relative to historySample
        # (not historySample2).
        x1sample = random.randint(k3, (lam,), 0, mu)
        x2sample = random.randint(k4, (lam,), 0, mu)

        # Diffs (R L290-296)
        x1 = history[history_sample, :, x1sample]           # (lambda, N)
        x2 = history[history_sample, :, x2sample]           # (lambda, N)
        dm = d_mean[:, history_sample]                      # (N, lambda)
        # QUIRK (R L294): pc indexed by historySample2
        pcv = pc[:, history_sample2]                        # (N, lambda)
        # K1: per-individual noise from subkeys (instead of fixed PRNGKey(0/1))
        noise1 = random.normal(k5, (lam,), dtype)
        noise2 = random.normal(k6, (lam,), dtype)
        diffs = (math.sqrt(self.cc) * ((x1 - x2).T + noise1[None, :] * dm)
                 + math.sqrt(1 - self.cc) * noise2[None, :] * pcv)

        # New population (R L299)
        noise = random.normal(k7, (N, lam), dtype)          # rnorm(diffs)
        tol_factor = self.tol * (1.0 - 2.0 / N ** 2) ** (iteration / 2.0)
        population = (new_mean[:, None] + state.ft * diffs
                      + tol_factor * noise / self.chi_n)
        population = self._delete_infs_nans(population)     # R L300 (S6)

        # Repair of out-of-bounds points (R L304-305)
        population_repaired = self._bounce_back_pop(population)

        # R L307-311: counter of repaired individuals
        counter_repaired = jnp.sum(
            jnp.any(population != population_repaired, axis=0)).astype(jnp.int32)

        if self.lamarckism:
            population = population_repaired                # R L313-315

        # R L317: popMean of the new population
        pop_mean = population @ self.weights_pop

        return state.replace(
            population=population,
            population_repaired=population_repaired,
            new_mean=new_mean,
            old_mean=old_mean,
            pop_mean=pop_mean,
            history=history,
            d_mean=d_mean,
            pc=pc,
            ft_history=ft_history,
            hist_head=state.hist_head + 1,
            iteration=iteration,
            counter_repaired=counter_repaired,
            diffs=diffs,
            key=key,
        )

    # ------------------------------------------------------------------
    # Evaluation processing (R L321-344)
    # ------------------------------------------------------------------

    def _process_eval(self, state: DESState, raw_fitness: chex.Array) -> DESState:
        """Non-Lamarckian penalty (fn_d), best/worst update from RAW fitness."""
        raw = raw_fitness
        if not self.lamarckism:
            # fn_d (R L124-144). Penalty uses worst.fit BEFORE the update (R L132).
            changed = state.population != state.population_repaired
            if self.repaired_detect_mode == "all":
                # R L129: apply(P!=P_repaired,2,all) - probable bug in R
                # (penalty only when ALL coordinates changed). Faithful to R.
                repaired_ind = jnp.all(changed, axis=0)
            else:
                # repaired_detect_mode == "any"
                repaired_ind = jnp.any(changed, axis=0)
            vec_dist = jnp.sum((state.population - state.population_repaired) ** 2,
                               axis=0)                       # R L131
            pen = jnp.where(repaired_ind, state.worst_fitness + vec_dist, raw)  # R L132
            pen = self._delete_infs_nans(pen)               # R L133
        else:
            pen = raw

        # Best from RAW fitness, before penalty (R L326-333, S2)
        wb = jnp.argmin(raw)
        improved = raw[wb] < state.best_fitness
        if self.lamarckism:
            best_candidate = state.population[:, wb]        # R L330
        else:
            best_candidate = state.population_repaired[:, wb]  # R L332
        best_fitness = jnp.where(improved, raw[wb], state.best_fitness)
        best_individual = jnp.where(improved, best_candidate, state.best_individual)

        # Worst from RAW fitness (R L336-339)
        worst_fitness = jnp.maximum(state.worst_fitness, jnp.max(raw))

        # fitness for selection = with penalty (R L342-344)
        return state.replace(
            fitness=pen,
            best_fitness=best_fitness,
            best_individual=best_individual,
            worst_fitness=worst_fitness,
        )

    def _cum_update(self, state: DESState) -> chex.Array:
        """R L348: cumMean <- 0.8*cumMean + 0.2*newMean."""
        return 0.8 * state.cum_mean + 0.2 * state.new_mean

    def _cummean_eval(self, state: DESState, fitness_fn: Callable) -> DESState:
        """Evaluation of the repaired cumMean and best update (R L348-355)."""
        cum_mean = self._cum_update(state)
        cum_mean_repaired = self.bounce_back_boundary(cum_mean)  # R L349
        fn_cum, dn = self._eval_single_fnl(
            cum_mean_repaired, state.n_evals, fitness_fn)        # R L351
        improved = fn_cum < state.best_fitness                   # R L352
        return state.replace(
            cum_mean=cum_mean,
            n_evals=state.n_evals + dn,
            best_fitness=jnp.where(improved, fn_cum, state.best_fitness),
            best_individual=jnp.where(improved, cum_mean_repaired,
                                      state.best_individual),    # R L354
        )

    # ------------------------------------------------------------------
    # Main iteration: step (R L233-373)
    # ------------------------------------------------------------------

    @partial(jax.jit, static_argnums=(0, 2))
    def step(self, state: DESState, fitness_fn: Callable) -> DESState:
        """Full DES iteration. fitness_fn is a static jit argument (K2)."""
        state = self._update_logs(state, fitness_fn)             # R L241-248
        state = self._generate(state)                            # R L250-317
        raw_fitness, n_new = self._eval_population_fnl(
            state.population, state.n_evals, fitness_fn)         # R L320
        state = state.replace(n_evals=state.n_evals + n_new)
        state = self._process_eval(state, raw_fitness)           # R L321-344
        state = self._cummean_eval(state, fitness_fn)            # R L348-355
        # QUIRK (R L362): stopfitness checked on fitness[1] - the FIRST
        # individual of the population (fitness with penalty in non-Lamarckian mode).
        stop = state.fitness[0] <= self.stop_fitness
        return state.replace(stop_reached=stop)

    # ------------------------------------------------------------------
    # Ask/tell interface (K3)
    # ------------------------------------------------------------------

    def ask(self, state: DESState) -> Tuple[chex.Array, DESState]:
        """Returns the population for external evaluation, shape (N, lambda).

        In non-Lamarckian mode these are RAW points (may be out of bounds);
        tell replaces the fitness of out-of-bounds points with double.xmax
        (fn_, R L91-98).

        Note: ask/tell does not evaluate cumMean (no access to fitness_fn);
        the best update via cumMean (R L352-355) is skipped and budget
        handling is approximate (external evaluation is not subject to fn_l
        truncation). Full budget semantics is available via step/optimize.
        """
        return state.population, state

    @partial(jax.jit, static_argnums=(0,))
    def tell(self, state: DESState, fitness: chex.Array) -> DESState:
        """Full algorithm update from external fitness (K3).

        Registers the fitness of the current population (with the OOB -> xmax
        mask), applies the non-Lamarckian penalty, updates best/worst, then
        generates a new population (selection, history, means, pc, diffs).
        """
        fitness = jnp.asarray(fitness, self.dtype)
        in_bounds = jnp.all(
            (state.population >= self.lower[:, None])
            & (state.population <= self.upper[:, None]), axis=0)
        masked = jnp.where(in_bounds, self._delete_infs_nans(fitness), self.xmax)
        n_new = jnp.minimum(jnp.sum(in_bounds).astype(jnp.int32),
                            jnp.maximum(self.budget - state.n_evals, 0))
        was_evaluated = state.evaluated
        state = state.replace(fitness=masked, n_evals=state.n_evals + n_new)

        def first_eval(s):
            # R L213-217: first evaluation - worst.fit <- max(fitness),
            # QUIRK: no penalty and no best update.
            return s.replace(worst_fitness=jnp.max(masked),
                             evaluated=jnp.asarray(True))

        def later_eval(s):
            return self._process_eval(s, masked)

        state = jax.lax.cond(was_evaluated, later_eval, first_eval, state)
        # QUIRK (R L362): stopfitness on the first individual (after penalty).
        stop = was_evaluated & (state.fitness[0] <= self.stop_fitness)
        state = state.replace(stop_reached=stop)
        state = self._generate(state)
        state = state.replace(cum_mean=self._cum_update(state))  # no evaluation
        return state

    # ------------------------------------------------------------------
    # Full optimization with restarts (R L188-375)
    # ------------------------------------------------------------------

    def optimize(
        self,
        fitness_fn: Callable,
        key: chex.PRNGKey,
        max_iter: Optional[int] = None,
    ) -> Tuple[chex.Array, chex.Array, DESState]:
        """Full optimization: restart loop while(counteval<budget) (R L188).

        QUIRK (R L362-364): upon reaching stopfitness only the inner loop is
        interrupted; the algorithm restarts from scratch (R L189-230),
        keeping the global best.fit/best.par (R L153-154). The only real
        stop condition is counteval >= budget.

        Args:
            fitness_fn: objective function (x: Array[N]) -> scalar, minimized.
            key: PRNG key.
            max_iter: optional step limit (safeguard; in R iterations are
                bounded only by budget).

        Returns:
            (best_individual, best_fitness, final_state)
        """
        state = self.initialize(key, fitness_fn)
        total_steps = 0
        while int(state.n_evals) < self.budget:
            if max_iter is not None and total_steps >= max_iter:
                break
            state = self.step(state, fitness_fn)
            total_steps += 1
            if bool(state.stop_reached) and int(state.n_evals) < self.budget:
                # Restart (R L188-230): everything reset except the global best
                best_f = state.best_fitness
                best_x = state.best_individual
                n_evals = state.n_evals
                restarts = state.restarts
                _, sub_key = random.split(state.key)
                # counteval is continued across restarts (global variable in R)
                state = self.initialize(sub_key, fitness_fn, n_evals)
                state = state.replace(
                    best_fitness=best_f,
                    best_individual=best_x,
                    restarts=restarts + 1,
                )
        return state.best_individual, state.best_fitness, state


def create_des_optimizer(
    n_dims: int,
    lower_bounds: chex.Array,
    upper_bounds: chex.Array,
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
