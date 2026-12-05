# ADR-0010: Fitting SVI and SSVI, and checking for static arbitrage

- **Date:** 2026-11-29
- **Status:** accepted; amended by [ADR-0031](ADR-0031-public-data-only.md): the fits now run on synthetic chains only

## Context
Step 3b turns the cleaned Deribit quotes (ADR-0009) into smooth smiles and a surface. Two
properties matter: the fit should stay inside the bid-ask range, and the result should have no
static arbitrage (no negative butterfly, no negative calendar spread), or later steps (local
vol in 3e) break.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Smile per expiry | Raw SVI (chosen) | Five parameters, linear wings that respect Lee's bound, the market standard; Gatheral and Jacquier give an exact butterfly test | Can have arbitrage if fitted without care |
| Whole surface | SSVI with the power-law curvature (chosen) | Arbitrage free by construction under simple bounds (Remark 4.4) | One rho and one curvature for all expiries: fits short expiries poorly |
| Whole surface | eSSVI (rho per expiry) | Fits better | More conditions to check; left for later |
| SVI fitting | Quasi-explicit inner solve inside Nelder-Mead with a constrained inner solve | The textbook method | Measured up to 89 s for one expiry: the constrained inner solve ran inside every Nelder-Mead step |
| SVI fitting | Quasi-explicit starts on an (m, s) grid, then bounded least squares on all five (chosen) | About 10 ms per expiry on the synthetic smiles (a whole Deribit surface with all three fits: 2 to 5 s); a change of variables turns Lee's bound and w >= 0 into box bounds | Relies on the start grid covering the right basin |
| Arbitrage-free SVI | SLSQP with g >= 0 on a grid and, for calendar, w >= previous slice (chosen, Gatheral and Jacquier section 5) | Exact constraints, small problem | SLSQP can stop at a poor point: starts include the SSVI slice and the previous slice, both arbitrage free, so it can only improve on a valid answer |
| Calendar check range | Strikes quoted on both expiries (chosen) | A calendar spread needs the same strike listed on both | Crossings in the extrapolated wings are reported, not removed |
| Calendar check range | Union of quoted ranges, or two log-strikes beyond | Stricter | Tested: forced a later slice to follow an earlier slice's extrapolated wing, a much worse fit |
| Fit target | Total variance weighted by 1 / bid-ask width (chosen) | Tight quotes count more; scores in vol points and "inside bid-ask" | Weights depend on quote quality |

## Decision
`svi.py` (raw SVI, g(k), density, calendar check, fitting), `ssvi.py` (power-law SSVI with the
no-arbitrage bounds built into the parameterisation), `surface_fit.py` (three fits of a market
surface and their scores). `studies/svi_study.py` shows Vogt's arbitrage example and parameter
recovery on synthetic data (reproduced exactly in a test, tolerance 1e-6 because optimisers
stop at a tolerance); `studies/deribit_fits.py` adds the fits to the Deribit study.

## Consequences
- [Result withdrawn on 2026-12-05: it came from Deribit data, whose terms limit market data and derived data to personal use. See the README, Data sources and terms.]
- Crossings beyond the common strikes remain in the arbitrage-free SVI (4 BTC, 6 ETH pairs) and
  are reported. Local vol (3e) will need the surface between and beyond quotes, so this comes
  back then; SSVI or a wing extrapolation rule are the candidates.
