# ADR-0020: Hull-White one-factor

- **Date:** 2026-12-01
- **Status:** accepted

## Context
Step 4.6 of S4: a short-rate model fitted to the curve, with analytic bond and bond-option
prices, Jamshidian swaptions, a trinomial tree that reprices the curve, calibration and a
Monte Carlo check.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| State | r = x + alpha(t), x a zero-mean Ornstein-Uhlenbeck process (chosen) | Bond prices need only the curve's discount factors; the forward cancels | theta(t) itself needs the forward's slope (numerical) |
| State | r directly with theta(t) | Textbook form | Needs df/dt everywhere; noisy on a numerical forward |
| Swaptions | Jamshidian decomposition (chosen) | Exact for one factor; one root solve | One factor only |
| Swaptions | Tree or PDE | Bermudans too | Slower; not needed for Europeans |
| Tree | Hull-White 1994 trinomial on x, alpha fitted by forward induction (chosen) | Reprices the curve exactly at every step | First order; error wobbles with the strike's place between nodes |
| Monte Carlo | Exact joint sampling of x(T) and its integral (chosen) | No discretisation bias, so any gap is noise | Only for payoffs at one date |
| Calibration | Least squares in normal-vol residuals over (a, sigma), a > 0 (chosen) | Each swaption counts alike; bounded | One factor cannot fit a whole surface |

## Decision
`rates/hull_white.py` (`HullWhite`, `TrinomialTree`, `swaption_value`, `mc_swaption`,
`calibrate`); `studies/rates_hull_white_study.py`.

## Consequences
- Swaptions equal QuantLib's `JamshidianSwaptionEngine` to 1e-7 relative (the gap matches
  QuantLib's looser root solve); bond options equal a quadrature of the exact Gaussian law to
  3e-15; Monte Carlo agrees within standard errors.
- The tree reprices the curve to 1e-15. With the strike between nodes its error is first
  order but wanders in size and sign as the grid refines; with the strike on a node, error x
  steps is constant (about -0.8 in the study). A first study draft summarised convergence by
  the slope of one doubling (-0.18), which was misleading; fixed before commit.
- Fitted to flat 90 bp co-terminal swaptions the model gives 83 to 96 bp elsewhere: one
  factor cannot be flat in both expiry and tenor.
