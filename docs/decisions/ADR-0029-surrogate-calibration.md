# ADR-0029: Heston calibration through the surrogate

- **Date:** 2026-12-01
- **Status:** accepted; amended by [ADR-0031](ADR-0031-public-data-only.md): the market comparison was removed; the study is synthetic

## Context
Step 7.4 of S7: the plan's done-when for S7 is a surrogate calibration that recovers Heston
parameters close to the S3 calibration's accuracy, with a measured speed-up.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Optimiser | Least squares on the surrogate's grid, bounded by its training box, four starts (chosen) | Same optimiser as S3; the box bound keeps the network where it has data | Cannot reach parameters outside the box |
| Scoring | Fitted parameters always repriced with COS (chosen) | Errors are real model errors, not the network's | Costs one COS pricing per fit |
| Market to grid | Arbitrage-free SVI slices (S3), interpolated in total variance, grid points inside the quoted strikes, expiries up to 9 months (chosen) | Smooth, arbitrage-free, 0.2 vol pts from the quotes | Loses quotes under 1 month and the bid-ask weighting |
| Market to grid | Fit the network to raw quotes | No interpolation | The grid surrogate only gives grid points |
| Test of the method | Calibrate the exact COS grid with the same code (chosen) | Must recover the parameters to 1e-5, so the study's errors belong to the surrogate | None |

## Decision
`ml/calibration.py` (`GridModel`, `calibrate_surrogate`, `default_starts`);
`studies/ml_calib_study.py`.

## Consequences
- Synthetic (200 unseen sets): median surface error 0.038 vol points at the fit, roughly 30 to 40
  times faster (it varies by run) than the direct calibration (exact there: the targets come
  from COS). Vol of vol is recovered worse when mean reversion is fast.
- [Result withdrawn on 2026-12-05: it came from Deribit data, whose terms limit market data and derived data to personal use. See the README, Data sources and terms.]
