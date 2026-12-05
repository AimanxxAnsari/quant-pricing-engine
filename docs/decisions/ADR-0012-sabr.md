# ADR-0012: SABR implied vols, density check and fitting

- **Date:** 2026-11-29
- **Status:** accepted; amended by [ADR-0031](ADR-0031-public-data-only.md): fits now run on synthetic smiles only

## Context
Step 3d adds SABR, the market's standard per-expiry smile model, using Obloj's correction to
Hagan's formula as planned in the S3 brainstorm. Both formulas are asymptotic expansions, so the
work has to show where they hold and where they fail.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Vol formula | Obloj (2008) leading term (chosen as default), Hagan (2002) kept for comparison | Exact short-expiry limit for beta < 1 | Same first-order time correction as Hagan, so the same breakdown at large nu^2 T |
| Reference | Monte Carlo: exact lognormal vol, Euler forward absorbed at zero (chosen) | Independent of the expansion | Euler bias at low strikes, where paths near zero matter: only used at and near the money, and its step-halving shift is reported |
| Reference | Hagan et al.'s 2014 arbitrage-free PDE | Removes negative densities | A separate project; not built |
| beta | Fixed per fit, alpha / rho / nu fitted (chosen) | beta and rho both tilt the smile; fitting both is poorly determined | beta is a modelling choice: reported at 1 and 0.5 |
| Density check | d2C/dK2 by central differences of Black-76 prices from the formula vols, on an even strike grid (chosen) | Direct test of butterfly arbitrage | Grid-dependent resolution |

## Decision
`sabr.py` (`SabrParams`, `implied_vol` with both formulas and a series for z / x(z) near the
money, `density`, `fit_sabr`, `monte_carlo_calls`), `studies/sabr_study.py` (synthetic,
reproduced in a test at tolerance 1e-6), `studies/deribit_sabr.py` (live).

## Consequences
- Against Monte Carlo (alpha 0.25, beta 0.5, rho -0.3, nu 0.8): within 0.13 vol points at
  0.05 years (inside the Monte Carlo's standard error), up to 5.5 points at 3 years (nu^2 T
  1.9). Hagan and Obloj differ by at most 0.02 points there.
- Obloj's correction changes vols by up to 1.0 point at beta 0, 0.25 at beta 0.5, 0 at beta 1.
- Both formulas give negative densities at low strikes for long expiries; Obloj's is deeper at
  5 years in this case. The correction is not an arbitrage fix.
- [Result withdrawn on 2026-12-05: it came from Deribit data, whose terms limit market data and derived data to personal use. See the README, Data sources and terms.]
