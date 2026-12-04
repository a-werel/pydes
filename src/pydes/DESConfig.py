from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pydes.ConstraintHandlerConfig import ConstraintHandlerConfig


@dataclass(frozen=True)
class DESConfig:
    n_dims: int
    lower_bounds: NDArray
    upper_bounds: NDArray
    initial_ft: float = 1.0
    # Safeguards for an adapted F: F is clipped to [min_ft, max_ft]; a non-finite F from an
    # adapter keeps the previous value. Far outside normal values, they only prevent
    # overflow of the F-normalized archive (x / F) and NaN populations.
    min_ft: float = 1e-100
    max_ft: float = 1e100
    # optimize() stops if no point could be evaluated for this many generations in a row
    # (e.g. the whole population infeasible); otherwise the budget is never used up.
    max_stalled_generations: int = 100
    budget: int | None = None  # default: 10000*N
    population_size: int | None = None  # default 4*N
    selection_size: int | None = None  # default floor(population_size/2)
    path_learning_rate: float | None = None  # c_c - evolution path p, default 1/sqrt(N)
    diff_weight: float | None = None  # c_d - weight of the differential term, default mu/(mu+2)
    epsilon: float = 1e-8  # ε - scale of the isotropic N(0, I) noise
    epsilon_decay: float | None = None  # c_ε - ε * (1 - c_ε)^(t/2), default 2/N^2
    history_size: int | None = None  # H, default 6 + 3*sqrt(N)
    log_buffer_size: int | None = (
        None  # size of the log buffers, default budget // (population_size + 1)
    )
    # True: fitness_fn takes a (k, N) array of individuals (rows) and returns k values, so a
    # whole population is evaluated in one call (much faster for batch benchmarks like cecpy)
    vectorized: bool = False
    stop_fitness: float = -np.inf
    lamarckism: bool = False
    # Obiekt konfigurator sposobu
    bchm_config: ConstraintHandlerConfig = ConstraintHandlerConfig()
    # m(1), the midpoint of the initial population. Default: the mean of the initial population
    # (DES paper, Fig. 4 line 3).
    init_point: NDArray | None = None
    # Evaluate the population midpoint m(t) together with each population (DES paper, Fig. 4
    # lines 4 and 22). The evaluation counts towards the budget and the best-so-far result, but
    # the midpoint is not added to the population.
    evaluate_midpoint: bool = True

    # Diagnostic logging
    log_all: bool = False
    log_ft: bool = False
    log_value: bool = False
    log_mean: bool = False
    log_best_val: bool = False
    log_worst_val: bool = False
