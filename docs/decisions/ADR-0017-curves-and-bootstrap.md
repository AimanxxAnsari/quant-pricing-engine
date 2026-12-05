# ADR-0017: Discount curves, interpolation and bootstrapping

- **Date:** 2026-11-30
- **Status:** accepted

## Context
Step 4.2 of S4. The brainstorm fixed the scope: four interpolations, flat-forward and
Smith-Wilson tails, bootstrapping from deposits, OIS swaps and Treasury par bonds, a pure solver,
QuantLib as a test cross-check.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Curve state | Pillar times and discount factors, interpolation chosen per curve (chosen) | One object, four methods compared on equal terms | Global methods refit on every query (cached by pillar data) |
| Monotone convex | Own implementation of Hagan and West, closed-form integral (chosen) | Exact pillar repricing, no quadrature | Degenerate case needed a rule (see design doc) |
| Monotone convex | QuantLib's ConvexMonotone | Exists | Extra quadraticity and monotonicity parameters: not plain Hagan-West, so not a like-for-like check |
| Solver | Pillar-by-pillar Brent, repeated sweeps until nothing moves (chosen) | Simple, robust, exact for local methods in one sweep | Slower than a global Newton for many pillars (0.1 s for 14 pillars, monotone convex) |
| Solver | One global Newton solve | Fast | Needs Jacobians; less transparent |
| OIS float leg | Telescoping D(s) - D(e) (chosen) | Exact for compounded overnight on the same curve, payment lag 0 | Ignores lags, lookbacks and the fixing calendar |
| Short Treasury bills | One payment with ACT/365F (chosen) | Simple | An approximation of the bond-equivalent yield; stated |

## Decision
`rates/curve.py`, `rates/instruments.py`, `rates/bootstrap.py`; tests in
`tests/test_rates_curve.py` and `tests/test_rates_bootstrap.py`.

## Consequences
- Log-linear and linear-zero curves equal QuantLib's to 1e-13; bootstrapped SONIA and Treasury
  curves equal QuantLib's to 5e-14 and 9e-15 once its OIS defaults (payment convention,
  end-of-month) are set to ours.
- The monotone convex forward is continuous to 1e-8 on 100 random curves and stays positive in
  a case where the cubic spline's forward goes negative.
