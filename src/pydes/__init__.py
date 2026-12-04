import contextlib
import multiprocessing as mp
import os
import time

import cma
import numpy as np
from numpy.typing import NDArray

from pydes.CECProblem import CECProblem
from pydes.DES import DES
from pydes.DESConfig import DESConfig
from pydes.ECDFVisualize import (
    DEFAULT_RESULTS_DIR,
    AllTargetsHit,
    TargetRecorder,
    plot_ecdf_from_experiments_results,
    results_file,
)
from pydes.SphereAdapter import SphereAdapter
from pydes.SphereAdapterConfig import SphereAdapterConfig

DES_EPSILON = 1e-6  # ε from the DES paper appendix
SEED = 2137
N_RUNS = 25
DIMS = [10, 30, 50, 100]
# SLURM sets this to --cpus-per-task; locally fall back to all cores
N_WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
BUDGET_PER_DIM = 10000  # budget = BUDGET_PER_DIM * n_dims

def make_targets(n_targets=51, log_max=2.0, log_min=-8.0, power=2.0) -> NDArray:
    """Targets 10^k with k from log_max down to log_min, denser near log_min.

    k = log_min + (log_max - log_min) * (1 - u)^power, u = linspace(0, 1, n_targets).
    power = 1 gives evenly spaced exponents; larger power packs more targets near 10^log_min.
    """
    u = np.linspace(0.0, 1.0, n_targets)
    return 10.0 ** (log_min + (log_max - log_min) * (1.0 - u) ** power)


TARGETS = make_targets()

# Official CEC2017 groups (cecpy numbering, F2 kept)
PSETS = {
    "F1-F3 (unimodal)": range(1, 4),
    "F4-F10 (multimodal)": range(4, 11),
    "F11-F20 (hybrid)": range(11, 21),
    "F21-F30 (composition)": range(21, 31),
}
PSET_NAMES = list(PSETS)

# DES variants compared in the ECDFs: name -> factory of the F adapter (None = canonical DES)
DES_VARIANTS = {
    "des": lambda: None,
    "csa": lambda: SphereAdapter(SphereAdapterConfig()),
    # "early stopping": CSA frozen for good after 50 generations without improvement of best f
    "csa_off50": lambda: SphereAdapter(
        SphereAdapterConfig(stagnation_generations=50, reenable_on_progress=False)
    ),
}
VARIANT_LABELS = {
    "des": "DES",
    "csa": "DES + CSA",
    "csa_off50": "DES + CSA off-50",  # CSA frozen after 50 generations without progress
}


def run_cmaes(problem, budget, popsize, seed) -> NDArray:
    """One CMA-ES run. Returns after how many evaluations each target was reached."""
    recorder = TargetRecorder(problem.evaluate, problem.f_global, TARGETS)
    lb, ub = problem.lb, problem.ub
    x0 = (lb + ub) / 2
    sigma0 = float(np.mean(ub - lb)) / np.sqrt(12)
    opts = {
        "bounds": [lb, ub],
        "maxfevals": budget,
        "seed": seed,
        "ftarget": problem.f_global + 1e-8,
        "verbose": -9,
        # DES paper appendix uses cmaesr defaults: no negative (active) covariance update
        "CMA_active": False,
    }
    # popsize None -> pycma default λ = 4 + floor(3 ln n), μ = λ // 2, as in the paper
    if popsize is not None:
        opts["popsize"] = popsize
    es = cma.CMAEvolutionStrategy(x0, sigma0, opts)
    es.optimize(recorder)
    return recorder.hit_evals


def write_cmaes_results(problem, budget, popsize, seed, filename):
    hits = run_cmaes(problem, budget, popsize, seed)
    with open(DEFAULT_RESULTS_DIR / filename, "a") as f:
        np.savetxt(f, hits[np.newaxis, :])


def run_des(problem, budget, popsize, seed, variant="des") -> NDArray:
    """One DES run (variant from DES_VARIANTS). Returns after how many evaluations each target
    was reached (inf = never)."""
    rng = np.random.default_rng(seed)
    # vectorized: the whole population goes to cecpy in one call; the run ends as soon as
    # every target is hit (the ECDF can't change any more after that)
    recorder = TargetRecorder(
        problem.evaluate,
        problem.f_global,
        TARGETS,
        batch_fn=problem.evaluate_batch,
        stop_when_all_hit=True,
    )
    lb, ub = problem.lb, problem.ub
    n_dims = len(lb)
    # DES paper, Section VI: λ = 4n (mu = λ/2, c_c, c_d, c_ε, H are DESConfig defaults)
    if popsize is None:
        popsize = 4 * n_dims
    config = DESConfig(
        n_dims=n_dims,
        lower_bounds=lb,
        upper_bounds=ub,
        budget=budget,
        population_size=popsize,
        epsilon=DES_EPSILON,
        vectorized=True,
    )
    des = DES(config, seed, f_adapter=DES_VARIANTS[variant]())
    population = rng.uniform(lb, ub, size=(popsize, n_dims))
    with contextlib.suppress(AllTargetsHit):
        des.optimize(population, recorder.evaluate_batch, seed)
    return recorder.hit_evals


def _run_task(task):
    """Worker: one run of one variant. Returns the task and its hits; the main process writes."""
    fn, n_dims, pset_name, variant, seed = task
    start = time.perf_counter()
    hits = run_des(CECProblem(fn, n_dims), BUDGET_PER_DIM * n_dims, None, seed, variant)
    return task, hits, time.perf_counter() - start


def make_tasks(dims=DIMS, n_runs=N_RUNS, variants=tuple(DES_VARIANTS)):
    """(fn, n_dims, pset_name, variant, seed) for every run, the longest first (large dimension,
    then hybrid/composition functions) so that no long run is left trailing at the end."""
    tasks = [
        (fn, n_dims, pset_name, variant, SEED + run)  # the same seeds for every variant
        for n_dims in dims
        for pset_name, fns in PSETS.items()
        for fn in fns
        for variant in variants
        for run in range(n_runs)
    ]
    return sorted(tasks, key=lambda t: (-t[1], -t[0]))


def generate_ecdf_data(results_dir=DEFAULT_RESULTS_DIR, tasks=None, n_workers=N_WORKERS):
    tasks = make_tasks() if tasks is None else tasks
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(tasks)} runs on {n_workers} workers, saving to {results_dir}", flush=True)
    start = time.perf_counter()
    with mp.Pool(n_workers) as pool:
        # imap_unordered: a failing run raises here instead of being lost silently, and every
        # result is written as soon as it arrives (only this process writes the files)
        for done, (task, hits, seconds) in enumerate(pool.imap_unordered(_run_task, tasks), 1):
            fn, n_dims, pset_name, variant, seed = task
            with open(results_file(results_dir, n_dims, pset_name, variant), "a") as f:
                np.savetxt(f, hits[np.newaxis, :])
            print(
                f"[{done}/{len(tasks)}, {time.perf_counter() - start:.0f}s] D={n_dims} F{fn} "
                f"{variant} seed={seed}: {seconds:.1f}s",
                flush=True,
            )


def main():
    generate_ecdf_data()
    plot_ecdf_from_experiments_results(
        path=DEFAULT_RESULTS_DIR / "ecdf.png",
        dims=tuple(DIMS),
        pset_names=tuple(PSET_NAMES),
        budget_per_dim=BUDGET_PER_DIM,
        algs=tuple(DES_VARIANTS),
        labels=tuple(VARIANT_LABELS[v] for v in DES_VARIANTS),
        n_targets=len(TARGETS),
    )


if __name__ == "__main__":
    main()
