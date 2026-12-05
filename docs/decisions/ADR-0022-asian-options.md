# ADR-0022: Asian options

- **Date:** 2026-12-01
- **Status:** accepted

## Context
Step 5.2 of S5: average-price options under Black-Scholes, with the geometric option as the
exact anchor and the arithmetic option, which has no closed form, priced and checked.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Fixings | Any list of fixing times (chosen) | Matches real schedules and QuantLib's day-based dates exactly | Caller builds the list (`equally_spaced` helps) |
| Geometric | Exact lognormal law of ln G (chosen) | Closed form, any fixings, continuous limit | Not the traded product, only the anchor |
| Arithmetic | Monte Carlo with the geometric control variate, slope from the paths (chosen) | Unbiased to O(1/paths); variance cut 137 to 3,215 times in the study | Needs the exact geometric price |
| Arithmetic | Levy / Turnbull-Wakeman moment matching (kept) | Instant; the market's quick estimate | Off by up to 3% (study); sign changes out of the money |
| Arithmetic | PDE in (S, A) or Vecer's one-dimensional PDE | Deterministic | More code; Monte Carlo already precise to 1e-4 |

## Decision
`exotics/asian.py`; `studies/asian_study.py` (synthetic, fixed seeds, reproduced by a test).

## Consequences
- Geometric prices and Levy equal QuantLib's engines to 1e-12; the controlled Monte Carlo
  agrees with QuantLib's Monte Carlo engine within standard errors.
- The control variate is worth 137 to 3,215 times the paths. Levy is within 0.3% at and in the
  money at 20% vol, but up to 2.9% off at 80%; out of the money it underprices at low vol
  (2.1% at 10%, 0.9% at 20%) and overprices at high vol.
