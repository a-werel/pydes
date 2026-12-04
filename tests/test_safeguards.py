import numpy as np

from pydes.DES import DES
from pydes.DESConfig import DESConfig
from pydes.F_Adapter import F_Adapter


class ConstantFactorAdapter(F_Adapter):
    """Multiplies F by a fixed factor every generation (or returns a fixed value)."""

    def __init__(self, factor=None, value=None):
        self.factor, self.value = factor, value
        self.returned = []

    def adapt(self, **kwargs) -> float:
        f = self.value if self.value is not None else float(kwargs["sigma"]) * self.factor
        self.returned.append(f)
        return f


def _sphere(x):
    return float(np.sum(x**2))


def _optimizer(adapter, budget=20000, n=5, **config_kwargs):
    config = DESConfig(
        n_dims=n,
        lower_bounds=-100 * np.ones(n),
        upper_bounds=100 * np.ones(n),
        budget=budget,
        population_size=4 * n,
        **config_kwargs,
    )
    population = np.random.default_rng(0).uniform(-100, 100, size=(4 * n, n))
    return DES(config, seed=0, f_adapter=adapter), population


def _run_and_trace_ft(des, population, max_iter=None):
    """optimize() with every F used for sampling recorded."""
    used_ft = []
    original = des._generate_new_population

    def traced(state, next_ft=None):
        new_state = original(state, next_ft)
        used_ft.append(float(new_state.ft))
        return new_state

    des._generate_new_population = traced
    best, _ = des.optimize(population, _sphere, seed=0, max_iter=max_iter)
    return best, used_ft


def test_collapsing_f_is_clipped_and_run_terminates():
    # F -> 0 used to underflow, turn the population into NaN and hang optimize() forever
    des, population = _optimizer(ConstantFactorAdapter(factor=1e-40))
    best, used_ft = _run_and_trace_ft(des, population, max_iter=500)

    assert np.isfinite(best)
    assert min(used_ft) >= des.min_ft
    assert all(np.isfinite(used_ft))


def test_non_finite_f_from_adapter_keeps_previous_value():
    des, population = _optimizer(ConstantFactorAdapter(value=float("nan")))
    best, used_ft = _run_and_trace_ft(des, population, max_iter=50)

    assert np.isfinite(best)
    assert all(f == des.initial_ft for f in used_ft)


def test_exploding_f_is_clipped():
    des, population = _optimizer(ConstantFactorAdapter(factor=1e40))
    _, used_ft = _run_and_trace_ft(des, population, max_iter=50)

    assert max(used_ft) <= des.max_ft


def test_optimize_stops_when_nothing_can_be_evaluated():
    # Huge F puts every point out of bounds -> repaired, never evaluated -> n_evals stalls.
    # Without the safeguard the loop on n_evals < budget would never end.
    stalled = 7
    des, population = _optimizer(
        ConstantFactorAdapter(value=1e100), budget=10**9, max_stalled_generations=stalled
    )
    best, used_ft = _run_and_trace_ft(des, population)

    assert np.isfinite(best)
    assert len(used_ft) < 1000  # stopped long before the (huge) budget
