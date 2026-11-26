import warnings

import numpy as np

from pydes.ConstraintHandler import ConstraintHandler
from pydes.DES import DES
from pydes.DESConfig import DESConfig
from pydes.ConstraintHandlerConfig import ConstraintHandlerConfig


def test_initialize_converts_integer_population_to_optimizer_dtype():
    config = DESConfig(
        n_dims=2,
        lower_bounds=np.array([-5.0, -5.0]),
        upper_bounds=np.array([5.0, 5.0]),
        population_size=4,
        selection_size=2,
    )
    optimizer = DES(config, seed=1)
    population = np.array([[-2, 1], [0, 3], [4, -1], [2, 2]])

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        state = optimizer.initialize(seed=1, population=population, fitness_fn=np.sum)

    assert state.population.dtype == optimizer.dtype


def test_optimize_evaluates_each_generation_and_returns_finite_best():
    config = DESConfig(
        n_dims=2,
        lower_bounds=np.array([-1_000.0, -1_000.0]),
        upper_bounds=np.array([1_000.0, 1_000.0]),
        population_size=6,
        selection_size=3,
        budget=100,
    )
    optimizer = DES(config, seed=7)
    population = np.random.default_rng(7).integers(-5, 5, size=(6, 2))
    calls = 0

    def fitness_fn(individual):
        nonlocal calls
        calls += 1
        return np.sum(individual**2)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        best_fitness, best_individual = optimizer.optimize(
            population, fitness_fn, seed=7, max_iter=4
        )

    assert calls == config.population_size * 4
    assert np.isfinite(best_fitness)
    assert np.all(np.isfinite(best_individual))
    assert np.all(best_individual >= config.lower_bounds)
    assert np.all(best_individual <= config.upper_bounds)


def test_penalize_returns_finite_fitness_for_repaired_points():
    handler = ConstraintHandler(
        ConstraintHandlerConfig(),
        np.array([-1.0, -1.0]),
        np.array([1.0, 1.0]),
        population_size=2,
        selection_size=1,
    )
    population = np.array([[2.0, 0.0], [0.0, 0.0]])
    repaired = np.array([[1.0, 0.0], [0.0, 0.0]])

    fitness = handler.penalize(
        np.array([100.0, 5.0]), population, repaired, worst_fitness=10.0
    )

    np.testing.assert_array_equal(fitness, np.array([11.0, 5.0]))
