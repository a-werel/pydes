from typing import Protocol
import numpy as np
from numpy.typing import NDArray

class Optimizer(Protocol):
    def ask(self) -> NDArray[np.float64]:
        """Return candidate points proposed by the optimizer."""
        ...
    
    def tell(self, points: NDArray[np.float64], values: NDArray[np.float64]) -> None:
        """Update the optimizer using candidate points and their objective values."""
        ...
        
    def stop(self) -> bool:
        """Return True when the stop criterion is met."""
        ...
    
    def best_result(self) -> NDArray[np.float64]:
        """Return current best candidate solution."""
        ...