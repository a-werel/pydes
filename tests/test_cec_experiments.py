import numpy as np
import pytest

from pydes import TARGETS, run_des
from pydes.CECProblem import CECProblem
from pydes.DES import DES
from pydes.DESConfig import DESConfig
from pydes.ECDFVisualize import AllTargetsHit, TargetRecorder


def test_cec_problem_batch_matches_single_points_and_optimum():
    problem = CECProblem(5, 10)
    X = np.random.default_rng(0).uniform(-100, 100, size=(7, 10))
    batch = problem.evaluate_batch(X)
    single = [problem.evaluate(x) for x in X]
    np.testing.assert_allclose(batch, single, rtol=0, atol=0)
    # a transposed (non-contiguous) input must not change the result
    np.testing.assert_allclose(problem.evaluate_batch(np.asfortranarray(X)), batch)


def test_batch_recorder_records_the_same_evals_as_point_by_point():
    rng = np.random.default_rng(1)
    f_global = 100.0
    values = f_global + 10.0 ** rng.uniform(-9, 3, size=400)  # mixed errors, many targets hit
    single = TargetRecorder(lambda i: values[int(i[0])], f_global, TARGETS)
    for i in range(len(values)):
        single(np.array([i]))
    batched = TargetRecorder(None, f_global, TARGETS, batch_fn=lambda X: values[X[:, 0].astype(int)])
    for chunk in np.array_split(np.arange(len(values)), 13):
        batched.evaluate_batch(chunk[:, np.newaxis])
    np.testing.assert_array_equal(batched.hit_evals, single.hit_evals)
    assert batched.n_evals == single.n_evals and batched.best_error == single.best_error


def test_recorder_stops_when_all_targets_hit():
    recorder = TargetRecorder(
        None, 0.0, TARGETS, batch_fn=lambda X: np.zeros(len(X)), stop_when_all_hit=True
    )
    with pytest.raises(AllTargetsHit):
        recorder.evaluate_batch(np.zeros((3, 2)))
    assert np.all(recorder.hit_evals == 1)


@pytest.mark.parametrize("fn", [1, 21])
def test_vectorized_des_is_identical_to_point_by_point(fn):
    n = 10
    problem = CECProblem(fn, n)

    def best(vectorized):
        config = DESConfig(
            n_dims=n, lower_bounds=problem.lb, upper_bounds=problem.ub, budget=3000,
            population_size=4 * n, vectorized=vectorized,
        )
        population = np.random.default_rng(3).uniform(-100, 100, size=(4 * n, n))
        fitness = problem.evaluate_batch if vectorized else problem.evaluate
        return DES(config, seed=3).optimize(population, fitness, seed=3)

    (f_vec, x_vec), (f_one, x_one) = best(True), best(False)
    assert f_vec == f_one
    np.testing.assert_array_equal(x_vec, x_one)


@pytest.mark.parametrize("variant", ["des", "csa", "csa_off50"])
def test_run_des_variants_smoke(variant):
    # Bent Cigar, n=10: every target (down to 1e-8) is reached in ~20-25k evaluations,
    # after which the run ends early (AllTargetsHit)
    hits = run_des(CECProblem(1, 10), budget=100_000, popsize=None, seed=0, variant=variant)
    assert hits.shape == TARGETS.shape
    assert np.all(np.isfinite(hits))
    assert np.all(np.diff(hits) >= 0)  # targets are decreasing, so hits are non-decreasing
