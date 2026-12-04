from dataclasses import dataclass

from numpy.typing import NDArray


@dataclass
class DESState:
    population: NDArray  # (lambda, N) - population (may be out of bounds)
    population_repaired: NDArray  # (lambda, N) - population after BCHM specified by the config
    fitness: NDArray  # (lambda,) - fitness used for selection (with penalty)
    best_fitness: NDArray
    best_individual: NDArray  # (N,)
    worst_fitness: NDArray
    # explain those better after implementation
    new_mean: NDArray  # (N,) - m(t), mean of the mu best points
    cum_mean: NDArray
    history: NDArray  # (hist_size, mu, N) - x^(t): selected points divided by ft at write time
    shift_history: NDArray  # (hist_size, N) - Δ(t) = (m(t+1) - m(t)) / ft
    path_history: NDArray  # (hist_size, N) - p(t), evolution path
    ft_history: NDArray  # (hist_size,)
    ft: NDArray
    hist_head: NDArray  # history write counter; slot = hist_head % hist_size
    iteration: NDArray
    n_evals: int
    restarts: NDArray  # restart.number
    evaluated: NDArray  # whether the current population already has fitness
    stop_reached: NDArray  # "Stop fitness reached."
    counter_repaired: NDArray
    diffs: NDArray  # (lambda, N) - last diffs (diagnostics)
    seed: int

    # Diagnostic logs: preallocated fixed-size buffers (log_buffer_size)
    ft_log: NDArray | None = None
    value_log: NDArray | None = None
    mean_log: NDArray | None = None
    best_val_log: NDArray | None = None
    worst_val_log: NDArray | None = None
