# Closed forms, Greeks and implied volatility

Decisions: [ADR-0003](../decisions/ADR-0003-greeks-and-implied-vol.md). Derivations:
[learning/black-scholes.md](../learning/black-scholes.md).

## Purpose
The exact answers every other method (Monte Carlo, trees, PDEs) is tested against, plus Greeks
and implied volatility.

## Interfaces
| Function | Inputs | Output |
|---|---|---|
| `AnalyticEngine().price(option, model)` | European `VanillaOption`; `BlackScholes`, `Black76` or `Bachelier` | price |
| `AnalyticEngine().greeks(option, model)` | as above, expiry > 0, vol > 0 | `Greeks(price, delta, gamma, vega, theta, rho)` |
| `bump_greeks(engine, option, model)` | any engine | `Greeks` by central differences |
| `implied_vol(price, option, model)` | a price inside the no-arbitrage bounds | lognormal vol, or normal vol for Bachelier |

## Invariants and edge cases
- Put-call parity to rounding error; prices within their no-arbitrage bounds.
- Expiry 0 or vol 0: discounted intrinsic value of the forward.
- Deep out of the money: a tiny non-negative number, never negative or NaN.
- American exercise and non-positive strikes in lognormal models are refused.

## Test plan
`tests/test_analytic.py`, `tests/test_implied_vol.py`: Hull Example 15.6 (Black-Scholes) and
Example 18.6 (Black-76), the Bachelier at-the-money formula, Black-Scholes equals Black-76 on
the forward, Bachelier approaching Black near the money as vol falls, the Black-Scholes PDE
identity on the Greeks, analytic against bumped Greeks for all three models, and implied
volatility round trips on random inputs.
