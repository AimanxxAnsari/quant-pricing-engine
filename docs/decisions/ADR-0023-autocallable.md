# ADR-0023: An autocallable under three models

- **Date:** 2026-12-01
- **Status:** accepted; amended by [ADR-0031](ADR-0031-public-data-only.md): the market is now a known synthetic SSVI surface, with Heston calibrated to it

## Context
Step 5.3 of S5: a structured product whose price depends on the whole path and on the shape
of the smile, priced under Black-Scholes, Heston and local vol fitted to the same BTC surface
(S3), to measure model risk.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Product | Phoenix with memory coupons, autocall, European knock-in put (chosen) | The common retail note; knock-in at maturity avoids a monitoring-bias question on top | Continuous knock-in (also common) not modelled |
| Underlying | S(t) = F(0, t) Z(t), rates zero (chosen) | Deribit's surface is on forwards with no discounting; one convention for all three models | Ignores USD rates; fine for comparing models |
| Heston paths | QE scheme at the observation dates (chosen) | Reuses S3's checked scheme | Calibration at its vol-of-vol bound (S3) |
| Local vol paths | Euler in log space, local variance from the SSVI surface (chosen) | Arbitrage free everywhere, closed-form derivatives | Euler bias of order dt (none seen at 100 steps a year) |
| Check | Static replication of a one-date note from each model's vanilla prices (chosen) | One test per simulator against its own surface | Says nothing about path dependence; the Black-Scholes limit tests cover that |
| Delta | Bump with common random numbers, and likelihood ratio (chosen) | Both see the barrier jumps | Noisier than pathwise |
| Delta | Pathwise | Low variance | Biased here: misses the jumps (0.045 against about 0.2) |

## Decision
`exotics/autocallable.py`; path functions in `heston_mc.py` and `local_vol.py`;
`studies/autocallable_study.py` (live snapshot).

## Consequences
- Each simulator matches its own static replication within standard errors; Heston and local
  vol reduce to Black-Scholes in their limits on nine dates.
- [Result withdrawn on 2026-12-05: it came from Deribit data, whose terms limit market data and derived data to personal use. See the README, Data sources and terms.]
