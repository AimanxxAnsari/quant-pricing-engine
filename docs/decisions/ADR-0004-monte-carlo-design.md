# ADR-0004: Monte Carlo design

- **Date:** 2026-11-29
- **Status:** accepted

## Context
Step 3 adds Monte Carlo: European pricing with variance reduction, Monte Carlo Greeks, and path
simulation (needed later for Longstaff-Schwartz and the hedging simulator). Every estimate needs
an honest standard error, and results must reproduce exactly from a seed.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| European pricing | Sample the exact terminal distribution, one normal per path (chosen) | No time-step bias; fastest | Only for payoffs that depend on the final price |
| European pricing | Simulate full paths | One code path for everything | Bias from Euler or wasted steps |
| Paths | Exact log-scheme and Euler on the same normals (chosen) | The discretisation error can be measured exactly | Two schemes to maintain |
| Quasi-Monte Carlo | 16 independent Sobol scrambles; standard error from their means (chosen) | Valid error bars for QMC | Path counts must be 16 x a power of two |
| Quasi-Monte Carlo | One unscrambled Sobol sequence | Simplest | No error estimate at all |
| Control variate | Discounted terminal price, coefficient estimated from the same paths (chosen) | Known mean for every model; standard | Small bias of order 1/N from estimating b |
| Greeks | Pathwise and likelihood ratio for Black-Scholes (chosen) | Both classic estimators, compared on the same paths | Forward models left to bumping |

## Decision
- `MonteCarloEngine(n_paths, seed, antithetic, control_variate, sobol)` with `estimate()`
  returning value and standard error; the error is always computed from independent units
  (paths, antithetic pairs, or scramble means).
- `paths.normals` (PCG64 or scrambled Sobol) and `paths.gbm_paths` (exact or Euler).
- `MonteCarloEngine.greeks` for Black-Scholes: pathwise delta and vega; likelihood-ratio delta,
  gamma and vega.
- A control whose variance is below 1e-20 of its mean square is skipped (see consequences).

## Consequences
- Found while testing: under Bachelier the terminal price is linear in Z, so after antithetic
  pairing the control is exactly constant. Its sample variance was rounding noise (~1e-30) and
  cov / var gave a garbage coefficient. The control is now skipped when it is constant.
- In the study, Sobol alone beats Sobol with antithetic and control variate combined: estimating
  b adds noise that is large next to quasi-Monte Carlo's tiny error. Reported as measured.
- The study's numbers are committed (`reports/montecarlo.json`) and a test reruns it and checks
  they reproduce.
