import numpy as np
import pytest

from pydes.ConstantStepAdapter import ConstantStepAdapter, ConstantStepAdapterConfig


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


def test_setup_recomputes_defaults_for_a_new_dimension():
    # a reused adapter must not keep μ_eff / H of the previous dimension
    from pydes.ConstantStepAdapter import ConstantStepAdapter
    from pydes.SphereAdapter import SphereAdapter
    from pydes.SphereAdapterConfig import SphereAdapterConfig

    for make in (SphereAdapter, ConstantStepAdapter):
        reused, fresh = make(), make()
        reused.setup(n_dims=100, mu_eff=1)  # H = 70
        reused.setup(n_dims=10, mu_eff=20)  # H = 2
        fresh.setup(n_dims=10, mu_eff=20)
        assert reused.history_size == fresh.history_size == 2
        assert getattr(reused, "mu_eff", None) == getattr(fresh, "mu_eff", None)

    # explicit config values still win
    adapter = SphereAdapter(SphereAdapterConfig(mu_eff=5.0, history_size=7))
    adapter.setup(n_dims=10, mu_eff=20)
    adapter.setup(n_dims=100, mu_eff=200)
    assert (adapter.mu_eff, adapter.history_size) == (5.0, 7)
