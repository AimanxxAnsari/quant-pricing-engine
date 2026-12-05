# ADR-0003: How Greeks and implied volatility are computed

- **Date:** 2026-11-28
- **Status:** accepted

## Context
Step 2 adds closed forms. Greeks are needed three ways (analytic, bump-and-reprice, Monte Carlo)
so each can check the others, and implied volatility is needed for the SPY study and later for
volatility surfaces.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Lognormal formula | One Black-76 function used by Black-Scholes (F = S e^{(r-q)T}) (chosen) | One formula to test; the identity is a test | Black-Scholes Greeks need their own derivatives in S, written separately |
| Bumps | Central differences with relative steps of 1e-4 (chosen) | Error O(h^2); works with any engine | Gamma is the least accurate (rounding ~ eps / h^2) |
| Bumps | Forward differences | Half the repricings | Error O(h) |
| Implied vol | Brent on [0, 20] after a no-arbitrage check (chosen) | Cannot leave the bracket; unique root since price rises with vol | Slower than Newton |
| Implied vol | Newton | Fast | Can jump to negative vol when vega is tiny |
| Implied vol | Jaeckel "Let's Be Rational" | Machine precision in two steps | Long, hard to explain and test; speed not needed here |

## Decision
- `AnalyticEngine.price` and `.greeks` for European options under Black-Scholes, Black-76 and
  Bachelier; American options raise `UnsupportedProductError`.
- Greeks at expiry 0 or volatility 0 raise `InvalidParameterError` (not defined there).
- `bump_greeks(engine, option, model)` for any engine.
- `implied_vol` refuses prices outside the no-arbitrage bounds (`InvalidParameterError`) and
  raises `ConvergenceError` if Brent fails.

## Consequences
- Tests: Hull's examples, parity and the Black-Scholes PDE identity on random inputs, analytic
  Greeks against bumps for all three models, implied-vol round trips.
- Theta is per year and rho holds the forward fixed for Black-76 and Bachelier (conventions doc).
