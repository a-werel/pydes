from typing import Protocol
import numpy as np
from numpy.typing import NDArray

class Evaluator(Protocol):
    def evaluate(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate the objective function at each point."""
        ...
    
class GradientEvaluator(Evaluator, Protocol):
    """An evaluator that also provides gradients."""
    
    def get_gradient(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the objective function gradient at each point."""
        ...