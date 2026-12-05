# ADR-0011: Heston pricing, checks and calibration

- **Date:** 2026-11-29
- **Status:** accepted; amended by [ADR-0031](ADR-0031-public-data-only.md): calibration now runs on synthetic surfaces only

## Context
Step 3c adds the first stochastic-volatility model. It needs a pricer fast enough for
calibration (hundreds of quotes, many evaluations), independent checks on that pricer, and a
calibration that can be shown to recover known parameters before it is trusted on market data.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Pricer | COS (Fang and Oosterlee 2008) (chosen, by the user) | Fastest Fourier method in benchmarks; exponential convergence; many strikes at once | Needs a truncation range and enough terms |
| Pricer | Carr-Madan FFT | Classic | Damping parameter; poor choices distort calibration |
| Check | Lewis integral (chosen) | One adaptive integral per price, no tuning | About 10x slower per price |
| Check | Monte Carlo: Andersen QE (chosen) and full-truncation Euler for contrast | QE handles a variance that touches zero; Euler shows the bias it avoids | Simulation noise |
| Characteristic function | Albrecher et al.'s "little trap" form (chosen); Heston's original kept for the demonstration | No branch-cut jump | |
| Characteristic function | Little-trap form as usually written | Shorter | Loses every digit for small vol of variance: (beta - d) / xi^2 cancels. Rewritten with beta - d = -xi^2 (iu + u^2) / (beta + d) and an accurate complex log1p |
| COS range | c1 +/- L sqrt(c2 + sqrt(c4)), L = 12 (chosen) | Fang and Oosterlee's rule; the c4 term covers Heston's fat tails | c4 by finite differences |
| COS range | c1 +/- L sqrt(c2) | Simpler | 8e-5 off Lewis at 1 year on a tested case (xi 0.8, rho -0.7) |
| COS terms | Chosen per expiry so the top frequency reaches where phi has decayed below 1e-14 (chosen) | Covers slowly decaying cases without tuning | Variable cost |
| COS terms | Fixed N = 256 or 1,024 | Predictable cost | 1,024 was still 4e-5 off when xi = 1, rho = -0.9 (tested) |
| Calibration residual | (model price - market price) / market vega, vega floored (chosen) | First-order vol error; always defined and smooth; no inversion in the loop | Approximation far from the fit |
| Calibration residual | Model implied vol - market vol | Exact vol error | Deep short-dated quotes have no model vol; a flat penalty stalled the optimiser at its start (tested) |

## Decision
`heston.py` (parameters, model, characteristic function in both forms, cumulants, COS, Lewis,
`HestonCOSEngine`, `HestonLewisEngine`), `heston_mc.py` (QE and Euler, `HestonMonteCarloEngine`),
`heston_calibration.py` (bounded least squares from three data-based starts). Studies:
`studies/heston_study.py` (synthetic, reproduced in a test at tolerance 1e-6) and
`studies/deribit_heston.py` (live).

## Consequences
- COS matches Lewis to 5e-8 on 60 random parameter sets (expiries 2 days to 5 years, xi up to
  2.5) and to 4e-10 on the study's 7 strikes; about 3 ms for 60 strikes on one expiry.
- The original characteristic function gives 22.44 instead of 15.24 for a 5-year at-the-money
  call on the standard test parameters.
- QE is within 1.3 standard errors of COS at 32 steps a year; full-truncation Euler is 28
  standard errors off at 1 step.
- Known parameters come back exactly from clean quotes; with 0.5 vol point noise kappa moves
  most (about 5%).
- [Result withdrawn on 2026-12-05: it came from Deribit data, whose terms limit market data and derived data to personal use. See the README, Data sources and terms.]
