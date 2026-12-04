import os
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


class AllTargetsHit(Exception):
    """Raised by TargetRecorder(stop_when_all_hit=True): nothing more to record, end the run."""


class TargetRecorder:
    """Wraps a fitness function and records after how many evaluations each target was hit.

    __call__(x) evaluates one point; evaluate_batch(X) evaluates rows of X with one call to
    batch_fn and records exactly the same evaluation indices as calling __call__ row by row.
    """

    def __init__(self, fitness_fn, f_global, targets, batch_fn=None, stop_when_all_hit=False):
        self.fitness_fn, self.f_global, self.targets = fitness_fn, f_global, targets
        self.batch_fn = batch_fn
        self.stop_when_all_hit = stop_when_all_hit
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
            self._check_all_hit()
        return f

    def evaluate_batch(self, X):
        assert self.batch_fn is not None, "evaluate_batch needs batch_fn"
        f =np.asarray(self.batch_fn(X), dtype=float)
        # best error so far after each evaluation of the batch (non-increasing)
        running_best = np.minimum.accumulate(np.minimum(f - self.f_global, self.best_error))
        pending = np.isinf(self.hit_evals)
        if np.any(pending):
            # first index with running_best <= target, via searchsorted on the non-decreasing -running_best
            first = np.searchsorted(-running_best, -self.targets[pending], side="left")
            hit = first < len(f)
            idx = np.flatnonzero(pending)[hit]
            self.hit_evals[idx] = self.n_evals + first[hit] + 1
        self.n_evals += len(f)
        self.best_error = float(running_best[-1]) if len(f) else self.best_error
        self._check_all_hit()
        return f

    def _check_all_hit(self):
        if self.stop_when_all_hit and not np.any(np.isinf(self.hit_evals)):
            raise AllTargetsHit


# CEC checkpoints: fractions of the budget at which the ECDF is evaluated (as in the DES paper)
BUDGET_FRACTIONS = np.array(
    [0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
)


def ecdf(hits, evals_per_dim_grid, n_dims):
    """Fraction of (run, target) pairs hit within each number of f-evals / dimension."""
    times = np.concatenate(hits) / n_dims
    # when summing, True = 1.
    return np.array([(np.sum(times <= t) / len(times)) for t in evals_per_dim_grid])


CURVE_STYLES = [
    dict(color="tab:blue", marker="s", ls="-"),
    dict(color="tab:orange", marker="o", ls="--", markerfacecolor="white"),
    dict(color="tab:green", marker="^", ls="-."),
    dict(color="tab:red", marker="D", ls=":"),
    dict(color="tab:purple", marker="v", ls="-", markerfacecolor="white"),
]


def plot_ecdf(hits_per_alg, pset_names, budget_per_dim, labels, path="ecdf.png"):
    """Grid of ECDF plots: rows = function groups, columns = dimensions, one curve per algorithm.

    hits_per_alg[i][n_dims][pset_idx] is a list of hit_evals arrays, one per (function, run),
    for the algorithm labels[i].
    """
    # list of keys in dict, very clever
    dims = list(hits_per_alg[0])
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
            for i, (hits, label) in enumerate(zip(hits_per_alg, labels, strict=True)):
                ax.plot(
                    x_grid,
                    ecdf(hits[n_dims][row], evals_per_dim_grid, n_dims),
                    markersize=4,
                    lw=1.8,
                    label=label,
                    **CURVE_STYLES[i % len(CURVE_STYLES)],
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


def results_file(results_dir, n_dims, pset_name, alg) -> Path:
    """Result file of one (dimension, function group, algorithm): one line of hit_evals per run."""
    name = f"D{n_dims}_{pset_name}_{alg}.txt".replace(":", "").replace(" ", "_")
    return Path(results_dir) / name


def _load_hits(results_dir, dims, pset_names, alg, n_targets):
    """hits[n_dims][pset_idx] -> list of hit_evals arrays (one per run), read from result files."""
    hits = {}
    for n_dims in dims:
        hits[n_dims] = []
        for pset_name in pset_names:
            file = results_file(results_dir, n_dims, pset_name, alg)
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
        "F4-F10 (multimodal)",
        "F11-F20 (hybrid)",
        "F21-F30 (composition)",
    ),
    budget_per_dim=10000,
    algs=("des", "csa", "csa_off50"),
    labels=("DES", "DES + CSA", "DES + CSA off-50"),
    n_targets=51,
    path="ecdf.png",
):
    """Load the result files written by main() and plot them with plot_ecdf."""
    if not Path(results_dir).is_dir():
        raise FileNotFoundError(f"results directory {Path(results_dir).resolve()} does not exist")
    hits_per_alg = [_load_hits(results_dir, dims, pset_names, alg, n_targets) for alg in algs]
    plot_ecdf(hits_per_alg, list(pset_names), budget_per_dim, labels=labels, path=path)
