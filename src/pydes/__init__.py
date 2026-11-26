import numpy as np
from numpy.typing import NDArray

from pydes.DES import DES
from pydes.DESConfig import DESConfig


def fitness_fn(population: NDArray) -> int:
    return np.sum(np.power(population, 2))


def main():
    config = DESConfig(
        n_dims=5,
        lower_bounds=np.array([-10, -10, -10, -10, -10]),
        upper_bounds=np.array([10, 10, 10, 10, 10]),
        budget=10000,
        population_size=10,
        selection_size=7,
        log_all=True,
    )
    seed = 42
    des = DES(config, seed)
    rng = np.random.default_rng(seed)
    population = rng.integers(low=-10, high=10, size=(10, 5))
    print(des.optimize(population, fitness_fn, seed))


if __name__ == "__main__":
    main()
