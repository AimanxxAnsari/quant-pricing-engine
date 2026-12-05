# ADR-0002: Instruments, models and engines

- **Date:** 2026-11-28
- **Status:** accepted

## Context
The point of this repo is to price the same contract by several methods and show they agree.
That needs a common interface: any method should accept any contract and model it supports,
and say clearly when it does not.

## Options considered
| Option | For | Against |
|---|---|---|
| Instrument / model / engine types (chosen) | Methods are swappable and comparable in one loop; maps directly onto C++ classes; the same split as QuantLib, much smaller | More types than plain functions |
| Plain functions (`bs_price(S, K, r, sigma, T)`) | Easiest to read | No common interface; every comparison is hand-wired |
| Joshi-style virtual payoff classes with clone/bridge patterns | Good C++ design practice | Heavy in Python; better shown in the C++ port |

## Decision
- **Instrument** (`VanillaOption`): kind, strike, expiry, exercise style, and the payoff. It
  knows nothing about dynamics.
- **Model** (`BlackScholes`, `Black76`, `Bachelier`, later Heston): parameters only, validated
  on construction (`InvalidVolatilityError`, `InvalidParameterError`).
- **Engine**: any object with `price(option, model) -> float`. Engines raise
  `UnsupportedProductError` for combinations they cannot price (for example a closed form for
  an American put), never a quiet wrong number.
- All are frozen dataclasses.

## Consequences
- Comparisons and convergence studies loop over engines generically.
- Greeks and engine settings (paths, steps, grid size) belong to engines, not to instruments.
