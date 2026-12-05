# ADR-0021: Barrier options

- **Date:** 2026-12-01
- **Status:** accepted

## Context
Step 5.1 of S5: single-barrier options under Black-Scholes, priced several independent ways,
and the bias from monitoring a barrier at discrete dates.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Closed form | Reiner-Rubinstein in Haug's A-B-C-D form, all eight types (chosen) | Standard; each type is a short combination | No rebate (not needed here) |
| Discrete monitoring | Broadie-Glasserman-Kou shift (chosen) | One line on top of the closed form | Asymptotic in the number of dates; fails for monthly up-and-out calls (study) |
| Monte Carlo | Exact paths, grid-only checks for discrete monitoring; Brownian-bridge weight for continuous (chosen) | Both unbiased; the bridge removes the monitoring bias without more steps | Needs a constant vol between grid points |
| PDE | Crank-Nicolson with the barrier on a node, two implicit start-up steps (chosen) | Third independent method; knock-ins by parity | Continuous knock-outs only |
| Knock-ins | Vanilla minus knock-out (chosen for MC and PDE) | Same paths or grid, exact parity | Closed forms for knock-ins kept too, so parity is tested, not assumed |

## Decision
`exotics/barrier.py`; `studies/barrier_study.py` (synthetic, fixed seeds, reproduced by a
test).

## Consequences
- Closed forms equal QuantLib's `AnalyticBarrierEngine` to 1e-12 for all eight types; in-out
  parity to 1e-12; the PDE within 5e-4 at 400 x 400 and converging; bridge Monte Carlo within
  standard errors of the closed form.
- Treating a discrete barrier as continuous undervalues knock-outs by up to 58% (4 dates a
  year); BGK fixes this for a down-and-out call but overprices a monthly up-and-out call at
  every barrier distance tried (3% to 82%). With daily monitoring it agrees.
