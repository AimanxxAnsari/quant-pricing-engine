# ADR-0006: Delta-hedging simulator and the SPY study

- **Date:** 2026-11-29
- **Status:** accepted; superseded in part by [ADR-0031](ADR-0031-public-data-only.md): the SPY study and its data loaders were removed; the hedging simulator stays

## Context
Plan S1 asks for a delta-hedging simulator (hedge P&L against rebalancing frequency; realised vs
implied vol; P&L ~ 1/2 Gamma S^2 (sigma_real^2 - sigma_impl^2) dt), and the brainstorm added one
real-data study: SPY options sold at VIX and hedged daily.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Simulator input | Any price paths (chosen) | The same code runs synthetic GBM and real SPY closes | The caller builds the grid |
| Dividends | Continuous yield q, or cash dividends on ex-dates (chosen for real data) | Exact accounting with unadjusted closes | Needs Tiingo's divCash |
| Underlying series | Unadjusted close plus cash dividends (chosen) | Options are on the price, not a total-return index | |
| Underlying series | Adjusted close with q = 0 | Simpler | Wrong forward: the option is on the price |
| Implied vol | VIX / 100 (chosen) | Free, daily since 1990 | From S&P 500 options and a whole strike strip, so above at-the-money vol: overstates the seller's edge (stated in the README) |
| Implied vol | Real SPY option quotes | Correct | No free history |
| Trade | 1-month at-the-money straddle every 21 trading days, no overlap (chosen) | Pure volatility bet; independent trades | Fewer trades than daily overlapping ones |
| Rate | FRED DTB3 converted from discount basis to continuous (chosen) | Matches option maturities closely | |
| Time grid | Each trading day an equal step (trading time); expiry in calendar days / 365 | Simple and standard | Weekends neither accrue variance nor time in the hedge |

## Decision
`hedging.delta_hedge(paths, option, model, hedge_vol, cash_dividends)` returns P&L and its gamma
approximation per path. `studies/hedging_study.py` (synthetic) and `studies/spy_hedge_study.py`
(live data, `--fetch` to refresh). Raw downloads are cached under `data/raw/` (git-ignored);
only derived statistics, charts and a manifest with SHA-256 hashes of the raw files are
committed.

## Consequences
- Synthetic: the fair-vol hedging error matches Derman and Kamal (1999) to 2% at 1,024
  rebalances; hedging at the wrong vol leaves an error that rebalancing hardly removes.
- [Result withdrawn on 2026-12-05: it came from Tiingo prices and CBOE's VIX, whose terms do not allow publishing results from them. See the README, Data sources and terms.]
- No transaction costs; the edge is overstated (VIX above at-the-money vol). Stated in the README.
- The SPY study cannot run in CI (no keys); its trade logic is tested offline on synthetic data.
