from dataclasses import dataclass
from pydes.ConstraintHandlerConfig import ConstraintHandlerConfig

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class DESConfig:
    n_dims: int
    lower_bounds: NDArray
    upper_bounds: NDArray
    initial_ft: float = 1.0
    budget: int | None = None  # default: 10000*N
    population_size: int | None = None  # default 4*N
    selection_size: int | None = None  # default floor(population_size/2)
    shift_learning_rate: float | None = None  # default 4 / (n + 4)
    history_size: int | None = None
    max_iter: int | None = None  # size of the log buffers
    mutation_scale: float | None = None  # F, default 1/sqrt(2)
    noise_scale: float | None = None  # epsilon, default 1e-8 / E||N(0, I)||
    # extra - not in the canonical implementation, but effective
    tol: float = 1e-12
    stop_fitness: float = -np.inf
    lamarckism: bool = False
    # Obiekt konfigurator sposobu
    bchm_config: ConstraintHandlerConfig = ConstraintHandlerConfig()
    init_point: NDArray | None = None # starting point for newMean. Default: interval midpoint.
    
    # Diagnostic logging
    log_all: bool = False
    log_ft: bool = False
    log_value: bool = False
    log_mean: bool = False
    log_best_val: bool = False
    log_worst_val: bool = False
