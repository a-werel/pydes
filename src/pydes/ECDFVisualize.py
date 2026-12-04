import os
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


class TargetRecorder:
    def __init__(self, fitness_fn, f_global, targets):
        self.fitness_fn, self.f_global, self.targets = fitness_fn, f_global, targets
        self.n_evals = 0
        self.best_error = np.inf
        self.hit_evals = np.full(len(targets), np.inf)

    def __call__(self, x):
        f = self.fitness_fn(x)
        self.n_evals += 1
        error = f - self.f_global
        if error < self.best_error:
            self.best_error = error
            newly_hit = (error <= self.targets) & np.isinf(self.hit_evals)
            self.hit_evals[newly_hit] = self.n_evals
        return f


# CEC checkpoints: fractions of the budget at which the ECDF is evaluated (as in the DES paper)
BUDGET_FRACTIONS = np.array(
    [0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
)


def ecdf(hits, evals_per_dim_grid, n_dims):
    """Fraction of (run, target) pairs hit within each number of f-evals / dimension."""
    times = np.concatenate(hits) / n_dims
    # when summing, True = 1.
    return np.array([(np.sum(times <= t) / len(times)) for t in evals_per_dim_grid])


def plot_ecdf(
    hits_first, hits_second, pset_names, budget_per_dim, labels=("DES", "CMA-ES"), path="ecdf.png"
):
    """Grid of ECDF plots: rows = function groups, columns = dimensions.

    hits_*[n_dims][pset_idx] is a list of hit_evals arrays, one per (function, run).
    """
    # list of keys in dict, very clever
    dims = list(hits_first)
    n_rows, n_cols = len(pset_names), len(dims)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(3.6 * n_cols, 3.0 * n_rows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    # Like in the DES paper: despite the "log10" label the x axis is linear in the budget,
    # x = log10(budget_per_dim) * fraction, so x = 4 is the full budget and x = 0.4 is 10% of it.
    evals_per_dim_grid = BUDGET_FRACTIONS * budget_per_dim
    x_grid = np.log10(budget_per_dim) * BUDGET_FRACTIONS

    for col, n_dims in enumerate(dims):
        for row, pset_name in enumerate(pset_names):
            ax = axes[row, col]
            ax.plot(
                x_grid,
                ecdf(hits_first[n_dims][row], evals_per_dim_grid, n_dims),
                color="tab:blue",
                marker="s",
                markersize=4,
                lw=1.8,
                label=labels[0],
            )
            ax.plot(
                x_grid,
                ecdf(hits_second[n_dims][row], evals_per_dim_grid, n_dims),
                color="tab:orange",
                marker="o",
                markersize=4,
                markerfacecolor="white",
                lw=1.8,
                ls="--",
                label=labels[1],
            )
            ax.set_ylim(-0.02, 1.02)
            ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.grid(alpha=0.3)
            if row == 0:
                ax.set_title(f"D = {n_dims}")
            if col == 0:
                ax.set_ylabel(f"{pset_name}\n\nProportion of\nfunction + target pairs")
            if row == n_rows - 1:
                ax.set_xlabel("log10 of (f-evals / dimension)")

    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _load_hits(results_dir, dims, pset_names, alg, n_targets):
    """hits[n_dims][pset_idx] -> list of hit_evals arrays (one per run), read from result files.

    File names follow main(): D{n_dims}_{pset_name}_{alg}.txt with spaces replaced by "_".
    """
    hits = {}
    for n_dims in dims:
        hits[n_dims] = []
        for pset_name in pset_names:
            file = Path(results_dir) / f"D{n_dims}_{pset_name}_{alg}.txt".replace(" ", "_")
            if file.exists() and file.stat().st_size > 0:
                runs = list(np.loadtxt(file, ndmin=2))
            else:
                # plot_ecdf can't handle an empty list, so use one run that hit no target:
                # the panel then shows a flat line at 0
                warnings.warn(f"missing results file {file}, plotting it as 0", stacklevel=2)
                runs = [np.full(n_targets, np.inf)]
            hits[n_dims].append(runs)
    return hits


# <project>/results, independent of the current working directory
DEFAULT_RESULTS_DIR = Path(
    os.environ.get("PYDES_RESULTS_DIR", Path(__file__).resolve().parents[2] / "results")
)


def plot_ecdf_from_experiments_results(
    results_dir=DEFAULT_RESULTS_DIR,
    dims=(10, 30, 50, 100),
    pset_names=(
        "F1-F3 (unimodal)",
        "F4-F9 (multimodal)",
        "F10-F19 (hybrid)",
        "F20-F29 (composition)",
    ),
    budget_per_dim=10000,
    algs=("des", "cma"),
    labels=("DES", "CMA-ES"),
    n_targets=51,
    path="ecdf.png",
):
    """Load the result files written by main() and plot them with plot_ecdf."""
    if not Path(results_dir).is_dir():
        raise FileNotFoundError(f"results directory {Path(results_dir).resolve()} does not exist")
    hits_first = _load_hits(results_dir, dims, pset_names, algs[0], n_targets)
    hits_second = _load_hits(results_dir, dims, pset_names, algs[1], n_targets)
    plot_ecdf(hits_first, hits_second, list(pset_names), budget_per_dim, labels=labels, path=path)
