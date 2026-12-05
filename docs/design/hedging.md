# Delta hedging

Decisions: [ADR-0006](../decisions/ADR-0006-hedging-and-spy-study.md). Notes:
[learning/delta-hedging.md](../learning/delta-hedging.md).

## Interfaces
| Function | What it does |
|---|---|
| `hedging.bs_delta_gamma(s, strike, tau, model, sign)` | vectorised Black-Scholes delta and gamma |
| `hedging.delta_hedge(paths, option, model, hedge_vol=None, cash_dividends=None)` | sell at `model.vol`, hedge at `hedge_vol`, return `HedgeResult(pnl, gamma_pnl, premium)` per path in today's money |

## Invariants and edge cases
- Paths must start at the model's spot; American options are refused.
- URLs in errors are redacted; downloaded data never leave data/ (git-ignored).

## Test plan
`tests/test_hedging.py`: vectorised Greeks match the analytic engine; zero mean and the
Derman-Kamal error at fair vol; hedging at the true vol locks in the price difference and its
error keeps shrinking, while hedging at the wrong vol levels off; the gamma formula tracks the
P&L path by path; the seller wins when implied is above realised.
The market study on SPY options (ADR-0006) was removed on 2026-12-05 (ADR-0031): its data
terms did not allow publishing results.
