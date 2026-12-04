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
