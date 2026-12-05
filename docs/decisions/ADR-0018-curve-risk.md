# ADR-0018: Swap risk by bumping quotes and rebuilding the curve

- **Date:** 2026-11-30
- **Status:** accepted

## Context
Step 4.4 of S4: swap PV, par rate, DV01 and key-rate deltas, and a study of how the four
interpolations change the price and risk of instruments between the pillars.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| What moves | Market quotes, curve rebuilt (chosen) | What a desk hedges with: each delta is a position in a quoted instrument; the curve stays consistent with the market | A full bootstrap per bump (warm-started from the base curve) |
| What moves | Zero rates at the pillars, curve not rebuilt | Cheap, no solver | The bumped curve no longer prices the quotes; deltas are not hedge ratios |
| Difference | Central, 1 bp (chosen) | Error of order bump^2 where the price is smooth; the market's usual size | Two rebuilds per quote |
| Difference | Analytic (Jacobian of the bootstrap) | Exact, fast | Undefined at monotone convex's kinks; more code |
| Sign | PV change for a 1 bp rise (chosen) | One rule for swaps and bonds; payer positive | Differs from the bond habit of quoting DV01 as a positive number |
| Swap | Single curve, telescoping float leg (chosen) | Matches the curve build; equal to QuantLib's OIS swap | No basis between discounting and forecasting curves |

## Decision
`rates/risk.py` (`SwapPosition`, `CurveBuilder`, `key_rate_deltas`, `parallel_dv01`,
`risk_reports` with shared bumped curves and one-sided deltas); `bootstrap(..., guess=)` for
warm starts. Study `studies/rates_risk_study.py`.

## Consequences
- Swap PV and fair rate equal QuantLib's `MakeOIS` (spot and 10-year forward start) to 1e-12
  per unit notional.
- An on-market swap that is also a curve quote has risk only on its own quote, N x annuity per
  unit of rate, for all four methods; key-rate deltas add up to the parallel DV01 for a small
  bump.
- Monotone convex is not smooth in its quotes: each interval's formula is one of four regions
  picked by its g0, g1, and a 1 bp move can switch it. Its 1 bp deltas then depend on the bump
  size and direction (up and down deltas 29% of the DV01 apart on a 13-year SONIA swap) and do
  not add up to the DV01 (9%). The study reports this rather than hiding it; anyone hedging
  with monotone convex deltas should check the one-sided values.
