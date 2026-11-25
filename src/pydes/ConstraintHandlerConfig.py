from dataclasses import dataclass
from typing import Literal

Method = Literal[
    "projection",
    "reflection",
    "wrapping",
    "reinit",
    "midpoint_target",
    "rand_base",
    "conservative",
    "resample",
    "death_penalty",
    "penalty",
]


@dataclass(frozen=True)
class ConstraintHandlerConfig:
    method: Method = "reflection"
    reflection_mode: Literal["single", "periodic", "modulo"] = "modulo"
    reference: Literal["mean", "parent", "best"] = "mean"
    reinit_scope: Literal["coordinate", "vector"] = "coordinate"
    max_attempts: int = 10
    fallback: Method = "projection"
    repaired_detect_mode: Literal["any", "all"] = "any"
    penalty_coef: float = 1.0
    # If True, the population is repaired even when fewer than half of the points are infeasible
    repair_lt_half: bool = True
