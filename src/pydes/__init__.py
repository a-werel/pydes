import contextlib
import multiprocessing as mp
import os
import sys
import time
from typing import NamedTuple

import cma
import numpy as np
from numpy.typing import NDArray

from pydes.CECProblem import CECProblem
from pydes.ConstantStepAdapter import ConstantStepAdapter, ConstantStepAdapterConfig
from pydes.DES import DES
from pydes.DESConfig import DESConfig
from pydes.ECDFVisualize import (
    DEFAULT_RESULTS_DIR,
    AllTargetsHit,
    CheckpointRecorder,
    TargetRecorder,
    make_targets,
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
    # spherical CSA with a gentler gain: alpha * H ~ 0.2 was best in a short alpha x H sweep
    # (D = 10, 30); the default alpha = 0.17, H = 2 let F explode
    "csa_a004_H5": lambda: SphereAdapter(SphereAdapterConfig(alpha=0.04, history_size=5)),
    "csa_a002_H10": lambda: SphereAdapter(SphereAdapterConfig(alpha=0.02, history_size=10)),
    # baseline: F +- 0.01 depending on r = H a^2 > 1, ~ 1, < 1
    "step": lambda: ConstantStepAdapter(ConstantStepAdapterConfig()),
}
VARIANT_LABELS = {
    "des": "DES",
    "csa_a004_H5": "DES + CSA α=0.04 H=5",
    "csa_a002_H10": "DES + CSA α=0.02 H=10",
    "step": "DES + F ± 0.01",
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
    """One DES run (variant from DES_VARIANTS). Returns the best error f - f* at each budget
    checkpoint (BUDGET_FRACTIONS), the raw data for the ECDF."""
    rng = np.random.default_rng(seed)
    # vectorized: the whole population goes to cecpy in one call. The run ends once the error
    # is below the smallest target: nothing can change in the ECDF after that, for f* and for
    # f_best alike (f_best >= f*, so f - f_best <= f - f*)
    recorder = CheckpointRecorder(
        problem.evaluate_batch, problem.f_global, budget, stop_error=float(np.min(TARGETS))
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
    # DES paper, Section VI-A: the initial population is uniform in the middle third of the
    # box, [l + (u - l) / 3, u - (u - l) / 3]; m(1) is its mean (DES default)
    third = (ub - lb) / 3
    population = rng.uniform(lb + third, ub - third, size=(popsize, n_dims))
    with contextlib.suppress(AllTargetsHit):
        des.optimize(population, recorder.evaluate_batch, seed)
    return recorder.checkpoint_errors()


class Task(NamedTuple):
    """One independent run: one DES variant on one CEC2017 function, dimension and seed."""

    fn: int  # CEC2017 function number, 1..30
    n_dims: int
    pset_name: str  # function group, used for the result file name
    variant: str  # key of DES_VARIANTS
    seed: int


def _run_task(task: Task):
    """Worker: one run of one variant. Returns the task and its checkpoint errors; the main
    process writes them."""
    start = time.perf_counter()
    problem = CECProblem(task.fn, task.n_dims)
    errors = run_des(problem, BUDGET_PER_DIM * task.n_dims, None, task.seed, task.variant)
    return task, errors, time.perf_counter() - start


def make_tasks(dims=DIMS, n_runs=N_RUNS, variants=tuple(DES_VARIANTS)) -> list[Task]:
    """Every run of the experiment, the most expensive first."""
    tasks = [
        Task(fn, n_dims, pset_name, variant, seed=SEED + run)  # the same seeds for every variant
        for n_dims in dims
        for pset_name, fns in PSETS.items()
        for fn in fns
        for variant in variants
        for run in range(n_runs)
    ]
    return sorted(tasks, key=lambda task: (task.n_dims, task.fn), reverse=True)


def generate_ecdf_data(results_dir=DEFAULT_RESULTS_DIR, tasks=None, n_workers=N_WORKERS):
    tasks = make_tasks() if tasks is None else tasks
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(tasks)} runs on {n_workers} workers, saving to {results_dir}", flush=True)
    start = time.perf_counter()
    with mp.Pool(n_workers) as pool:
        # imap_unordered: a failing run raises here instead of being lost silently, and every
        # result is written as soon as it arrives (only this process writes the files)
        for done, (task, errors, seconds) in enumerate(pool.imap_unordered(_run_task, tasks), 1):
            file = results_file(results_dir, task.n_dims, task.pset_name, task.variant)
            # one line per run: fn, seed, best error at each checkpoint of BUDGET_FRACTIONS
            with open(file, "a") as f:
                np.savetxt(f, np.concatenate([[task.fn, task.seed], errors])[np.newaxis, :])
            print(
                f"[{done}/{len(tasks)}, {time.perf_counter() - start:.0f}s] D={task.n_dims} "
                f"F{task.fn} {task.variant} seed={task.seed}: {seconds:.1f}s",
                flush=True,
            )


def plot_results(results_dir=DEFAULT_RESULTS_DIR, dims=DIMS, fixed_targets=TARGETS):
    """ecdf.png: targets of the DES paper (per function, between the lowest and the highest error
    of the compared variants); ecdf_fixed_targets.png: the same targets f - f* for every function."""
    common = dict(
        dims=tuple(dims),
        pset_names=tuple(PSET_NAMES),
        budget_per_dim=BUDGET_PER_DIM,
        algs=tuple(DES_VARIANTS),
        labels=tuple(VARIANT_LABELS[v] for v in DES_VARIANTS),
    )
    plot_ecdf_from_experiments_results(
        results_dir,
        targets=None,
        path=results_dir / "ecdf.png",
        title="Targets per function: 10^0.2 steps between the best and the worst error",
        **common,
    )
    plot_ecdf_from_experiments_results(
        results_dir,
        targets=fixed_targets,
        path=results_dir / "ecdf_fixed_targets.png",
        title="Fixed targets f - f* from 1e2 to 1e-8",
        **common,
    )


def main():
    """`pydes`: every variant; `pydes step csa`: only these variants, e.g. to add a new variant to
    the results of the others (same seeds). PYDES_DIMS=10,30 runs only these dimensions. The plots
    always show every variant of DES_VARIANTS and every dimension of DIMS."""
    variants = tuple(sys.argv[1:]) or tuple(DES_VARIANTS)
    unknown = [v for v in variants if v not in DES_VARIANTS]
    if unknown:
        raise SystemExit(f"unknown variants {unknown}, known: {list(DES_VARIANTS)}")
    dims = (
        [int(d) for d in os.environ["PYDES_DIMS"].split(",")]
        if os.environ.get("PYDES_DIMS")
        else DIMS
    )
    unknown = [d for d in dims if d not in DIMS]
    if unknown:
        raise SystemExit(f"unknown dimensions {unknown}, known: {DIMS}")
    generate_ecdf_data(tasks=make_tasks(dims=dims, variants=variants))
    plot_results()


if __name__ == "__main__":
    main()
