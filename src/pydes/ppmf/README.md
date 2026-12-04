# PPMF - Previous Population Midpoint Fitness

Step-size (F) rule by Warchulski & Arabas, "A New Step-Size Adaptation Rule for CMA-ES Based
on the Population Midpoint Fitness", CEC 2021 (DOI 10.1109/CEC45853.2021.9504829). Here it is
plugged into DES as an `F_Adapter`, as a reference point for the spherical CSA.

## Rule

```
m̄(t-1) = 1/λ Σ x_i(t-1)                     mean of the WHOLE previous population
evaluate(m̄(t-1))                            one extra evaluation per generation
p_s(t) = |{i : q(x_i(t)) < q(m̄(t-1))}| / λ  strict <
σ(t+1) = σ(t) exp(damps (p_s - p_target) / (1 - p_target))
```

No smoothing of p_s over generations.

## Sources and parameter values

- Warchulski & Arabas, "Alternative Step-Size Adaptation Rule for the Matrix Adaptation
  Evolution Strategy", IJCCI 2024, Algorithm 4. Text: `1/d_σ` in the exponent,
  "d_σ = 0.2, p_t = 0.1".
- Arabas et al., "Covariance Matrix Adaptation Evolution Strategy without a matrix",
  arXiv:2601.00102, Fig. 6. Text: threshold θ = 0.2 "according to (Warchulski and Arabas, 2021)".
- The authors' code, which settles the conflicting values above:
  - github.com/ewarchul/maes-2024, `src/R/solvers/ma-es-ppmf.R`: `damps <- 2`, `p_target = 0.1`,
    `eval_mean = Inf` at the start, `counteval + 1` for the midpoint;
  - github.com/AdamStelmaszczyk/mf-cma-es, `src/sigma_updaters.R` (`ppmf`) with
    `damps_ppmf = 2.0`, `p_target_ppmf = 0.1`, previous midpoint fitness = +Inf at the start.

  Both: `sigma * exp(damps * (p_succ - p_target) / (1 - p_target))`, `damps` multiplies.
  These are the defaults of `PPMFConfig`.

## Decisions for DES

- q(x_i(t)) is the fitness DES selects with (penalized for repaired points), as `arfitness`
  (`y * pen`) in the authors' code; the midpoint is the mean of the repaired population
  (`vx` there), so it is always inside the bounds.
- The midpoint evaluation goes through the same counted fitness function as the population
  (the `CheckpointRecorder` in the experiments), so it uses up the budget like in the original.
  DES itself does not know about it and may run a few generations past the budget; the
  recorder ignores evaluations past the budget, so the ECDF is not affected.
- This midpoint is NOT the DES midpoint m(t) (the mean of the μ best of X(t-1), which canonical
  DES evaluates as well): PPMF takes the mean of all λ points. So DES + PPMF uses 2 extra
  evaluations per generation.
- f(m̄(0)) = +inf as in the authors' code: in the first generation p_s = 1 and F grows by e².
- Not taken over: the "flat fitness -> increase σ" rule of the authors' solvers; it is part of
  their CMA-ES/MA-ES loops, not of PPMF.
