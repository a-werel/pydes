import math

import numpy as np
import pytest

from pydes.ConstantStepAdapter import ConstantStepAdapter, ConstantStepAdapterConfig
from pydes.ppmf import PPMFAdapter, PPMFConfig


def _step_adapter(**config):
    adapter = ConstantStepAdapter(ConstantStepAdapterConfig(history_size=4, **config))
    adapter.setup(n_dims=10, mu_eff=5)
    return adapter


def test_constant_step_grows_when_shifts_point_the_same_way():
    adapter = _step_adapter()
    shift = np.ones(10)
    assert adapter.adapt(shift=shift, sigma=1.0) == 1.0  # one direction: r = 1, no decision
    assert adapter.adapt(shift=2 * shift, sigma=1.0) == pytest.approx(1.01)  # r = h = 2


def test_constant_step_shrinks_when_shifts_cancel_out_but_stays_positive():
    adapter = _step_adapter()
    shift = np.ones(10)
    adapter.adapt(shift=shift, sigma=1.0)
    assert adapter.adapt(shift=-shift, sigma=1.0) == pytest.approx(0.99)  # r = 0
    adapter.adapt(shift=shift, sigma=0.01)
    assert adapter.adapt(shift=-shift, sigma=0.01) == pytest.approx(0.01)  # floor at the step


def test_constant_step_does_nothing_for_r_close_to_one():
    adapter = _step_adapter(tolerance=0.5)
    e = np.eye(10)
    adapter.adapt(shift=e[0], sigma=1.0)
    assert adapter.adapt(shift=e[1], sigma=1.0) == 1.0  # orthogonal: r = 2 * 0.5 = 1


def test_ppmf_counts_points_better_than_the_previous_midpoint():
    evaluated = []

    def fitness_fn(X):
        evaluated.append(np.array(X))
        return np.sum(X**2, axis=1)

    adapter = PPMFAdapter(fitness_fn, PPMFConfig(damps=2.0, p_target=0.1))
    population = np.array([[1.0, 0.0], [3.0, 0.0], [2.0, 0.0], [2.0, 4.0]])
    fitness = np.sum(population**2, axis=1)  # 1, 9, 4, 20
    # first generation: previous midpoint fitness = +inf, every point is a success
    sigma = adapter.adapt(sigma=1.0, fitness=fitness, population_repaired=population)
    assert sigma == pytest.approx(math.exp(2.0))
    np.testing.assert_array_equal(evaluated[-1], [[2.0, 1.0]])  # mean of all lambda points
    # midpoint (2, 1) has f = 5: points with f < 5 are 1 and 4 -> p = 2/4
    sigma = adapter.adapt(sigma=1.0, fitness=fitness, population_repaired=population)
    assert sigma == pytest.approx(math.exp(2.0 * (0.5 - 0.1) / 0.9))
    assert len(evaluated) == 2  # one extra evaluation per generation
