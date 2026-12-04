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

    # each generation: the population and its midpoint m(t) (DES paper, Fig. 4 line 22)
    assert calls == (config.population_size + 1) * 4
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


def _des(**overrides):
    config = DESConfig(
        n_dims=3,
        lower_bounds=np.full(3, -10.0),
        upper_bounds=np.full(3, 10.0),
        population_size=8,
        budget=1000,
        **overrides,
    )
    return DES(config, seed=0)


def test_first_midpoint_is_the_mean_of_the_initial_population():
    population = np.random.default_rng(0).uniform(2, 6, size=(8, 3))
    for state in (
        _des().initialize(seed=0, population=population, fitness_fn=np.sum),
        _des().initialize_for_ask_tell(seed=0, population=population),
    ):
        np.testing.assert_allclose(state.new_mean, population.mean(axis=0))
    # an explicit init_point still wins
    state = _des(init_point=np.ones(3)).initialize(seed=0, population=population, fitness_fn=np.sum)
    np.testing.assert_array_equal(state.new_mean, np.ones(3))


def test_optimize_evaluates_the_midpoint_and_can_return_it_as_best():
    # sphere centred inside a symmetric population: the mean m(1) is better than every point
    population = np.array([[s1, s2, s3] for s1 in (-1, 1) for s2 in (-1, 1) for s3 in (-1, 1)])
    seen = []

    def fitness_fn(x):
        seen.append(np.array(x))
        return float(np.sum(x**2))

    best_fitness, best_individual = _des().optimize(population * 1.0, fitness_fn, seed=0, max_iter=1)
    assert len(seen) == 8 + 1
    np.testing.assert_array_equal(seen[-1], np.zeros(3))  # m(1) evaluated after X(1)
    assert best_fitness == 0.0
    np.testing.assert_array_equal(best_individual, np.zeros(3))

    seen.clear()
    _des(evaluate_midpoint=False).optimize(population * 1.0, fitness_fn, seed=0, max_iter=1)
    assert len(seen) == 8
