from dataclasses import dataclass


@dataclass(frozen=True)
class SphereAdapterConfig:
    alpha: float | None = None  # α - strength of the σ change, default 0.17
    history_size: int | None = None  # H, default max{2, round((2 - c_σ) / c_σ)}
    delta_max: float | None = None  # Δ_max - largest change of ln σ per generation, default 1
    mu_eff: float | None = None  # μ_eff, default taken from DES (μ, equal weights)
