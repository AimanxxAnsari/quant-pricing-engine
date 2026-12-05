# ADR-0013: Dupire local vol and the forward PDE check

- **Date:** 2026-11-29
- **Status:** accepted; amended by [ADR-0031](ADR-0031-public-data-only.md): local vol now runs on synthetic surfaces only

## Context
Step 3e builds Dupire local vol from the fitted surfaces and checks it by repricing. Local vol
needs w(k, T) at every T, and it only exists where the surface has no static arbitrage.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Formula | Gatheral's form in total variance, sigma^2 = w_T / g (chosen) | Uses the fitted w directly; g is the butterfly function already built | Needs w_T: an interpolation in T |
| Formula | Dupire in call prices, C_T / (1/2 K^2 C_KK) | Model free | Second differences of prices: noisy |
| Surface in T | SSVI with theta linear in T (chosen for the PDE) | Arbitrage free at every T, closed-form derivatives | Fits short expiries poorly |
| Surface in T | Arbitrage-free SVI slices, w linear in T (existence check only) | Best fit | Slices cross beyond common strikes: no local vol there |
| Check | Forward Dupire PDE in y = ln(K/F), one sweep for all strikes and expiries (chosen) | One solve; reuses the theta-scheme and Rannacher start from S2 | Uniform grid must resolve the shortest expiry |
| Check | Backward PDE per strike | Matches S2 code | One solve per quote |
| Invalid local variance | Raise (chosen) | Fail loudly: a PDE on a made-up local vol is a wrong price | SVI cannot be used until slices are joined safely |
| Invalid local variance | Floor at zero | Always runs | Silently changes the surface |

## Decision
`local_vol.py` (`SsviTimeSurface`, `SviTimeSurface`, `local_variance`, `forward_dupire_calls`,
`prices_at`), `studies/local_vol_study.py` (synthetic, reproduced in a test),
`studies/deribit_local_vol.py` (live).

## Consequences
- On a known SSVI surface the PDE gives the surface's vols back to 0.0006 to 0.022 vol points
  on 3,201 points; the error falls like h^1.0 to h^1.3, below Crank-Nicolson's 2 (likely cause,
  not tested: SSVI's local vol grows very large near T = 0 away from the money).
- Local skew at the money is 1.8 times implied skew, near the rule of two.
- [Result withdrawn on 2026-12-05: it came from Deribit data, whose terms limit market data and derived data to personal use. See the README, Data sources and terms.]
