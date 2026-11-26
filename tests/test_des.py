import dataclasses

import numpy as np
import pytest

from pydes import create_des_optimizer

N = 3  # N != lambda on purpose (lambda = 12)
LOWER = -5.0 * np.ones(N)
UPPER = 5.0 * np.ones(N)


def sphere(x):
    return float(np.sum(x**2))


def rastrigin(x):
    return float(10 * len(x) + np.sum(x**2 - 10 * np.cos(2 * np.pi * x)))


def make(**kw):
    return create_des_optimizer(N, LOWER, UPPER, **kw)


def test_initialize_shapes_and_budget():
    des = make()
    state = des.initialize(0, None, sphere)
    lam = des.population_size
    assert lam == 12 and des.selection_size == 6
    assert state.population.shape == (lam, N)
    assert state.population_repaired.shape == (lam, N)
    assert state.fitness.shape == (lam,)
    assert state.pop_mean.shape == (N,)
    assert state.n_evals == lam
    assert state.worst_fitness == np.max(state.fitness)


def test_initialize_rejects_out_of_bounds():
    des = make()
    pop = np.zeros((des.population_size, N))
    pop[0, 0] = 100.0
    with pytest.raises(ValueError, match="out of bounds"):
        des.initialize(0, pop, sphere)
    with pytest.raises(ValueError, match="shape"):
        des.initialize(0, np.zeros((N, des.population_size)), sphere)


def test_step_shapes_bounds_and_n_evals():
    des = make()
    state = des.initialize(0, None, sphere)
    prev = state.n_evals
    for _ in range(5):
        state = des.step(state, sphere)
        assert state.population.shape == (des.population_size, N)
        assert state.shift.shape == (N,)
        assert np.all(state.population_repaired >= LOWER)
        assert np.all(state.population_repaired <= UPPER)
        assert state.n_evals == prev + des.population_size
        prev = state.n_evals
    assert np.isfinite(state.best_fitness)
    assert np.any(state.shift != 0)


def test_budget_never_exceeded():
    des = make(budget=100)
    _, _, state = des.optimize(0, None, sphere)
    assert state.n_evals == 100


def test_penalty_for_repaired_points():
    des = make()
    state = des.initialize(0, None, sphere)
    pop = state.population.copy()
    pop[0] = [7.0, 0.0, 0.0]  # out of bounds -> will be repaired
    rep = des.constraint_handler.repair(pop)
    state = dataclasses.replace(state, population=pop, population_repaired=rep)
    raw = np.array([sphere(x) for x in rep])
    worst_before = state.worst_fitness
    out = des.constraint_handler.penalize(state, raw)
    assert out.fitness[0] == pytest.approx(worst_before + np.sum((pop[0] - rep[0]) ** 2))
    np.testing.assert_array_equal(out.fitness[1:], raw[1:])
    assert out.best_fitness == np.min(raw)


def test_counter_repaired():
    des = make()
    state = des.initialize(0, None, sphere)
    for _ in range(3):
        state = des.step(state, sphere)
    expected = np.sum(np.any(state.population != state.population_repaired, axis=1))
    assert state.counter_repaired == expected


def test_deterministic_for_same_seed():
    a = make(budget=2000).optimize(42, None, sphere)
    b = make(budget=2000).optimize(42, None, sphere)
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1] == b[1]


def test_converges_on_sphere():
    des = create_des_optimizer(5, -5 * np.ones(5), 5 * np.ones(5), budget=20000)
    _, best_f, _ = des.optimize(1, None, sphere)
    assert best_f < 1e-6


def test_rastrigin_smoke():
    des = make(budget=3000)
    best_x, best_f, _ = des.optimize(0, None, rastrigin)
    assert best_x.shape == (N,) and np.isfinite(best_f)


def test_ask_tell_matches_optimize_quality():
    des = create_des_optimizer(5, -5 * np.ones(5), 5 * np.ones(5), budget=20000)
    state = des.initialize_for_ask_tell(1)
    while state.n_evals < des.budget:
        points, state = des.ask(state)
        assert points.shape == (des.population_size, 5)
        state = des.tell(state, np.array([sphere(x) for x in points]))
    assert state.best_fitness < 1e-6
