import multiprocessing as mp
import os

import cma
import numpy as np
from numpy.typing import NDArray
from opfunu.cec_based import cec2017

from pydes.DES import DES
from pydes.DESConfig import DESConfig
from pydes.ECDFVisualize import (
    DEFAULT_RESULTS_DIR,
    TargetRecorder,
    plot_ecdf_from_experiments_results,
)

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

PSET_NAMES = [
    "F1-F3 (unimodal)",
    "F4-F9 (multimodal)",
    "F10-F19 (hybrid)",
    "F20-F29 (composition)",
]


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


def run_des(problem, budget, popsize, seed) -> NDArray:
    """One DES run. Returns after how many evaluations each target was reached."""
    rng = np.random.default_rng(seed)
    recorder = TargetRecorder(problem.evaluate, problem.f_global, TARGETS)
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
    )
    des = DES(config, seed)
    population = rng.uniform(lb, ub, size=(popsize, n_dims))
    des.optimize(population, recorder, seed)
    return recorder.hit_evals


def write_des_results(problem, budget, popsize, seed, filename):
    hits = run_des(problem, budget, popsize, seed)
    with open(DEFAULT_RESULTS_DIR / filename, "a") as f:
        np.savetxt(f, hits[np.newaxis, :])


def generate_ecdf_data():
    cec_pset_1 = [cec2017.F12017, cec2017.F22017, cec2017.F32017]
    cec_pset_2 = [
        cec2017.F42017,
        cec2017.F52017,
        cec2017.F62017,
        cec2017.F72017,
        cec2017.F82017,
        cec2017.F92017,
    ]
    cec_pset_3 = [
        cec2017.F102017,
        cec2017.F112017,
        cec2017.F122017,
        cec2017.F132017,
        cec2017.F142017,
        cec2017.F152017,
        cec2017.F162017,
        cec2017.F172017,
        cec2017.F182017,
        cec2017.F192017,
    ]
    cec_pset_4 = [
        cec2017.F202017,
        cec2017.F212017,
        cec2017.F222017,
        cec2017.F232017,
        cec2017.F242017,
        cec2017.F252017,
        cec2017.F262017,
        cec2017.F272017,
        cec2017.F282017,
        cec2017.F292017,
    ]
    cec_psets = [cec_pset_1, cec_pset_2, cec_pset_3, cec_pset_4]

    DEFAULT_RESULTS_DIR.mkdir(exist_ok=True)

    def report_error(error):
        # apply_async swallows worker exceptions unless an error_callback is given
        print(f"task failed: {error!r}", flush=True)

    # hit_history[n_dims][pset_idx] -> list of hit_evals arrays, one per (function, run)
    p = mp.Pool(N_WORKERS)
    print(f"running on {N_WORKERS} workers, saving to {DEFAULT_RESULTS_DIR}", flush=True)
    # largest dimension first: the longest runs start early instead of trailing at the end
    for n_dims in sorted(DIMS, reverse=True):
        budget = BUDGET_PER_DIM * n_dims
        for pset_idx, cec_pset in enumerate(cec_psets):
            for cec_problem in cec_pset:
                problem = cec_problem(n_dims)
                for run in range(N_RUNS):
                    seed = SEED + run  # independent runs
                    p.apply_async(
                        write_des_results,
                        [
                            problem,
                            budget,
                            None,  # DES picks λ = 4n itself
                            seed,
                            str("D" + str(n_dims) + "_" + PSET_NAMES[pset_idx] + "_des" + ".txt")
                            .replace(":", "")
                            .replace(" ", "_"),
                        ],
                        callback=lambda _, n_dims=n_dims, problem=problem, run=run: print(
                            f"D={n_dims} {problem.name} iteration {run} des: done", flush=True
                        ),
                        error_callback=report_error,
                    )
                    p.apply_async(
                        write_cmaes_results,
                        [
                            problem,
                            budget,
                            None,  # CMA-ES default λ = 4 + floor(3 ln n)
                            seed,
                            str("D" + str(n_dims) + "_" + PSET_NAMES[pset_idx] + "_cma" + ".txt")
                            .replace(":", "")
                            .replace(" ", "_"),
                        ],
                        callback=lambda _, n_dims=n_dims, problem=problem, run=run: print(
                            f"D={n_dims} {problem.name} iteration {run} cma: done", flush=True
                        ),
                        error_callback=report_error,
                    )
    p.close()
    p.join()


def main():
    generate_ecdf_data()
    plot_ecdf_from_experiments_results(path=DEFAULT_RESULTS_DIR / "ecdf.png")


if __name__ == "__main__":
    main()
