from math import lgamma

import numpy as np
from numpy.typing import NDArray

from Optimizer import Optimizer


class Des(Optimizer):
    def __init__(
        self,
        population: NDArray[np.float64],
        dim: int,
        seed: int,
        budget: int,
        population_size=None,
        mutation_scale=None,
        shift_learning_rate=None,
        history_size=None,
        selection_size=None,
        noise_scale=None,
    ):
        self.dim = dim
        self.seed = seed
        self.budget = budget
        self.population = population
        self.archive = []
        self.mutation_scale = 1 / np.sqrt(2) if mutation_scale is None else mutation_scale
        self.population_size = 4 * dim if population_size is None else population_size
        self.selection_size = (
            self.population_size // 2
            if self.population_size is not None and selection_size is None
            else selection_size
        )
        self.shift_learning_rate = (
            4 / (dim + 4) if shift_learning_rate is None else shift_learning_rate
        )
        self.history_size = 6 + 3 * np.ceil(np.sqrt(dim)) if history_size is None else history_size
        self._smoothed_selection_shift = np.zeros(dim)
        self._expected_normal_norm = np.sqrt(2) * np.exp(
            lgamma((self.dim + 1) / 2) - lgamma(self.dim / 2)
        )
        self.noise_scale = 1e-8 / self._expected_normal_norm if noise_scale is None else noise_scale
        self._population_mean = []
        self._selected_mean = []
        self.iteration = 0
        self.current_best_result = self.population[0]

    def ask(self) -> NDArray[np.float64]:
        self._population_mean = np.mean(self.population, axis=0)
        points_to_evaluate = np.vstack((self.population, self._population_mean))
        return points_to_evaluate

    def tell(self, points: NDArray[np.float64], values: NDArray[np.float64]) -> None:
        if not np.array_equal(
            np.sort(points), np.sort(np.vstack((self.population, self._population_mean)))
        ):
            raise ValueError("'Points' has to be the same population as the one returned by ask")

        sorted_population_indices = np.argsort(values[: len(values) - 1])
        sorted_population = self.population[sorted_population_indices]
        self.archive.append(sorted_population)
        self.current_best_result = sorted_population[0]
        self._selected_mean = np.mean(sorted_population[: self.selection_size], axis=0)

        self._smoothed_selection_shift = (
            1 - self.shift_learning_rate
        ) * self._smoothed_selection_shift + self.shift_learning_rate * (
            self._selected_mean - self._population_mean
        )
        new_population = []
        for _ in range(self.population_size):
            start = max(0, len(self.archive) - self.history_size)
            selection_size = self.selection_size if self.selection_size is not None else 0
            j, k = (
                int(np.random.uniform(0, selection_size)),
                int(np.random.uniform(1, selection_size)),
            )
            archive_index = int(np.random.uniform(start, len(self.archive)))
            perturbation = self.mutation_scale * (
                self.archive[archive_index][j] - self.archive[archive_index][k]
            ) + self._smoothed_selection_shift * self._expected_normal_norm * np.random.normal(0, 1)
            new_population.append(
                self._selected_mean
                + perturbation
                + self.noise_scale * np.random.normal(0, 1, size=(self.dim,))
            )
        self.population = np.array(new_population)
        self.iteration += 1
        self.budget -= 1

    def stop(self) -> bool:
        return self.budget == 0

    def best_result(self) -> NDArray[np.float64]:
        return self.current_best_result
