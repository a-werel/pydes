import numpy as np
from numpy.typing import NDArray


def fitness_fn(population: NDArray) -> int:
    return np.sum(np.power(population, 2))


def main():
    # config = DESConfig(
    #     n_dims=5,
    #     lower_bounds=[-10, -10, -10, -10, -10],
    #     upper_bounds=[10, 10, 10, 10, 10],
    #     budget=1000,
    #     population_size=10,
    #     selection_size=7,
    #     log_all=True,
    # )
    # seed = 42
    # des = DES(config)
    rng = np.random.default_rng()
    population = rng.integers(low=-10, high=10, size=(10, 5))
    print(population)


if __name__ == "__main__":
    main()
