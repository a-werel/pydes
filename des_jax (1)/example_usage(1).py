"""
Example usage of the DES package (JAX port + EvoX port).

Sections:
1. JAX: full optimize() run on the 10D sphere.
2. JAX: ask/tell interface (external evaluation loop) on the 5D sphere.
3. EvoX: DEeS + StdWorkflow + EvalMonitor on the Sphere problem.
4. EvoX + Brax (RL): sketch only - requires the optional "rl" extras (brax).

Run: python example_usage.py
"""

import jax

jax.config.update("jax_enable_x64", True)  # R computes in double precision; see README

import jax.numpy as jnp
import torch


def sphere(x):
    return jnp.sum(x ** 2)


# ----------------------------------------------------------------------
# 1. JAX: optimize() on the 10D sphere (budget = 20000 evaluations)
# ----------------------------------------------------------------------
print("=" * 60)
print("1. JAX: optimize() on sphere 10D, budget=20000")
from des_jax import DES, DESConfig, create_des_optimizer

opt = create_des_optimizer(
    n_dims=10,
    lower_bounds=jnp.full(10, -5.0),
    upper_bounds=jnp.full(10, 5.0),
    budget=20000,
)
best_x, best_f, state = opt.optimize(sphere, jax.random.PRNGKey(42))
print(f"   best_fitness = {float(best_f):.3e}")
print(f"   n_evals      = {int(state.n_evals)} (budget respected: "
      f"{int(state.n_evals) <= 20000})")
print(f"   restarts     = {int(state.restarts)}")

# ----------------------------------------------------------------------
# 2. JAX: ask/tell interface (init_ask -> ask -> tell), sphere 5D
# ----------------------------------------------------------------------
print("=" * 60)
print("2. JAX: ask/tell loop (30 iterations), sphere 5D")
opt_at = create_des_optimizer(
    n_dims=5,
    lower_bounds=jnp.full(5, -5.0),
    upper_bounds=jnp.full(5, 5.0),
    lambda_=20,
    budget=1000,
)
state_at = opt_at.init_ask(jax.random.PRNGKey(0))
for i in range(30):
    # ask() returns the population to evaluate, shape (n_dims, lambda)
    population, state_at = opt_at.ask(state_at)
    # external evaluation (any Python/JAX code can be used here)
    fitness = jax.vmap(sphere, in_axes=1)(population)
    # tell() applies the OOB mask, the non-Lamarckian penalty, best/worst
    # updates, and generates the next population
    state_at = opt_at.tell(state_at, fitness)
    if (i + 1) % 10 == 0:
        print(f"   iter {i + 1:3d}: best_fitness = {float(state_at.best_fitness):.3e}")
print(f"   final best_fitness = {float(state_at.best_fitness):.3e}")

# ----------------------------------------------------------------------
# 3. EvoX: DEeS + StdWorkflow + EvalMonitor on Sphere
# ----------------------------------------------------------------------
print("=" * 60)
print("3. EvoX: DEeS on Sphere (pop_size=40, dim=10, 150 steps)")
from evox.workflows import StdWorkflow, EvalMonitor
from evox.problems.numerical.basic import Sphere
from des_evox import DEeS  # named DEeS to avoid the clash with evox.algorithms.DES

torch.manual_seed(42)
dim = 10
algo = DEeS(
    pop_size=40,
    center_init=torch.zeros(dim),
    lower_bounds=torch.full((dim,), -5.0),
    upper_bounds=torch.full((dim,), 5.0),
)
monitor = EvalMonitor()
workflow = StdWorkflow(algo, Sphere(), monitor=monitor, opt_direction="min")
for step in range(1, 151):
    workflow.step()
    if step % 50 == 0:
        print(f"   step {step:3d}: best_fitness = {float(monitor.get_best_fitness()):.3e}")
print(f"   final best_fitness = {float(monitor.get_best_fitness()):.3e}")

# ----------------------------------------------------------------------
# 4. EvoX + Brax (RL): DEeS as a policy-search algorithm (SKETCH)
# ----------------------------------------------------------------------
# DEeS can train a neural policy on Brax environments via BraxProblem.
# Required extras: pip install "des-jax[rl]"  (evox + brax)
#
# Key points:
# - policy: any torch.nn.Module with forward(batched_obs) -> action (MLP below);
# - ParamsAndVector is passed as solution_transform so that the flat
#   (pop_size, n_params) vectors produced by DEeS are converted into
#   parameter dicts before the policy is evaluated;
# - opt_direction="max" because episode reward is MAXIMIZED;
# - eval_cum_mean=False is REQUIRED: BraxProblem asserts batch == pop_size,
#   so the extra batch=1 cumMean evaluation (R L351) must be disabled;
# - BraxProblem's pop_size must match the algorithm's pop_size.
#
# import torch.nn as nn
# from evox.problems.neuroevolution.brax import BraxProblem
# from evox.utils import ParamsAndVector
# from evox.workflows import StdWorkflow, EvalMonitor
# from des_evox import DEeS
#
# torch.manual_seed(42)
# policy = nn.Sequential(
#     nn.Linear(11, 64), nn.Tanh(),      # obs dim for "hopper" = 11
#     nn.Linear(64, 64), nn.Tanh(),
#     nn.Linear(64, 3),                  # action dim for "hopper" = 3
# )
# adapter = ParamsAndVector(dummy_model=policy)
# n_params = sum(p.numel() for p in policy.parameters())
# algo = DEeS(
#     pop_size=64,
#     center_init=torch.zeros(n_params),
#     lower_bounds=torch.full((n_params,), -1.0),
#     upper_bounds=torch.full((n_params,), 1.0),
#     eval_cum_mean=False,               # BraxProblem requires batch == pop_size
# )
# problem = BraxProblem(
#     policy=policy,
#     env_name="hopper",
#     max_episode_length=1000,
#     num_episodes=3,
#     pop_size=64,                       # must match algo pop_size
# )
# monitor = EvalMonitor()
# workflow = StdWorkflow(
#     algo, problem, monitor=monitor,
#     opt_direction="max",               # maximize episode reward
#     solution_transform=adapter,
# )
# for _ in range(100):
#     workflow.step()
#     print(monitor.get_best_fitness())

print("=" * 60)
print("4. EvoX + Brax (RL): sketch (see source comments)")
try:
    import brax  # noqa: F401
    print("   brax is installed - the sketch above can be uncommented and run.")
except ImportError:
    print("   brax not installed - section skipped (pip install \"des-jax[rl]\").")

print("=" * 60)
print("Done.")
