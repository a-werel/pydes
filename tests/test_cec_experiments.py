import numpy as np
import pytest

from pydes import TARGETS, run_des
from pydes.CECProblem import CECProblem
from pydes.DES import DES
from pydes.DESConfig import DESConfig
from pydes.ECDFVisualize import (
    BUDGET_FRACTIONS,
    AllTargetsHit,
    CheckpointRecorder,
    TargetRecorder,
    _best_found_errors,
    checkpoint_evals,
    ecdf,
    hits_from_checkpoint_errors,
)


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


def test_checkpoint_recorder_matches_naive_running_minimum():
    rng = np.random.default_rng(5)
    budget, f_global = 1000, 100.0
    values = f_global + 10.0 ** rng.uniform(-3, 3, size=budget)
    rec = CheckpointRecorder(lambda X: values[X[:, 0].astype(int)], f_global, budget)
    for chunk in np.array_split(np.arange(budget), 37):  # batches cross checkpoints irregularly
        rec.evaluate_batch(chunk[:, np.newaxis])
    naive_best = np.minimum.accumulate(values - f_global)
    np.testing.assert_array_equal(rec.checkpoint_errors(), naive_best[checkpoint_evals(budget) - 1])


def test_checkpoint_recorder_early_stop_keeps_final_error():
    rec = CheckpointRecorder(lambda X: np.full(len(X), 1e-9), 0.0, 1000, stop_error=1e-8)
    with pytest.raises(AllTargetsHit):
        rec.evaluate_batch(np.zeros((15, 2)))  # reaches the first checkpoint (10) only
    np.testing.assert_array_equal(rec.checkpoint_errors(), np.full(len(BUDGET_FRACTIONS), 1e-9))


def test_hits_from_checkpoint_errors_and_ecdf():
    budget, n_dims = 1000, 10
    targets = np.array([10.0, 1.0, 0.1])
    errors = np.array([np.linspace(20, 0.5, len(BUDGET_FRACTIONS))])  # reaches 10 and 1, not 0.1
    (hits,) = hits_from_checkpoint_errors(errors, targets, budget)
    evals = checkpoint_evals(budget)
    assert hits[0] == evals[np.argmax(errors[0] <= 10.0)]
    assert hits[1] == evals[np.argmax(errors[0] <= 1.0)]
    assert np.isinf(hits[2])
    # at the full budget 2 of 3 targets are hit; float grid 0.03 * 100 must still count
    curve = ecdf([hits], BUDGET_FRACTIONS * budget / n_dims, n_dims)
    assert curve[-1] == pytest.approx(2 / 3)
    assert np.all(np.diff(curve) >= 0)


def test_best_found_reference_is_shared_by_all_algorithms():
    k = len(BUDGET_FRACTIONS)
    row = lambda fn, err: np.concatenate([[fn, 0], np.full(k, err)])  # noqa: E731
    alg_a = {10: {"g": np.array([row(21, 300.0), row(22, 100.0)])}}
    alg_b = {10: {"g": np.array([row(21, 200.0), row(22, 150.0)])}}
    assert _best_found_errors([alg_a, alg_b], 10) == {21: 200.0, 22: 100.0}


@pytest.mark.parametrize("variant", ["des", "csa", "csa_off50"])
def test_run_des_variants_smoke(variant):
    # Bent Cigar, n=10: solved to 1e-8 within the budget, after which the run ends early
    errors = run_des(CECProblem(1, 10), budget=100_000, popsize=None, seed=0, variant=variant)
    assert errors.shape == BUDGET_FRACTIONS.shape
    assert np.all(np.diff(errors) <= 0)  # best error never gets worse
    assert errors[-1] <= 1e-8
