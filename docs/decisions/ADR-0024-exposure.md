# ADR-0024: Swap exposure by Hull-White simulation

- **Date:** 2026-12-01
- **Status:** accepted

## Context
Step 5.4 of S5: exposure profiles (EE, ENE, PFE) for SONIA swaps and a netting set, the input
to CVA (5.5), built on the S4 curve and Hull-White model.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Paths | Exact joint sampling of x and its integral on a grid with every swap date (chosen) | No time-step bias; pathwise discount factors with E[D] = P(0, t) exactly | One Cholesky per step (cheap) |
| Revaluation | Closed form per path: compounding since the last reset minus P(t, T_n), fixed leg from Hull-White bonds (chosen) | Exact for single-curve SONIA; no regression | Needs the reset dates on the grid |
| Revaluation | Least-squares regression (American Monte Carlo) | General | Approximate; not needed for swaps |
| Measure | Risk-neutral (chosen) | What CVA prices with; exact checks hold | PFE for limits is usually real-world; stated |
| Check | E[D V] = remaining cash flows; discounted EE at resets = Jamshidian swaption (chosen) | Exact, independent of the simulator | Only at reset dates for the swaption identity |

## Decision
`xva/exposure.py` (`SimSwap`, `simulate`, `swap_values`, `profiles`, `remaining_value`);
`studies/exposure_study.py`.

## Consequences
- Discount factors are unbiased (checked with a million paths: variances within 0.1%); the
  discounted value equals the remaining cash flows; discounted EE equals the Jamshidian
  swaption at all nine reset dates within 1.1 standard errors.
- Exposure has the expected hump and an annual saw-tooth: it peaks just before a payment,
  while that year's net coupon is still owed.
- Netting a 5-year receiver against payers cuts EE by 37% while it lives; two payers alone
  net to nothing.
