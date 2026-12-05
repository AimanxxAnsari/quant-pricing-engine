# ADR-0027: differential ML on simulated paths

- **Date:** 2026-12-01
- **Status:** accepted

## Context
Step 7.2 of S7: Huge and Savine's differential machine learning, tested where the answer is
known (the Black-Scholes call) so the gain can be measured exactly.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Labels | One simulated path per sample: discounted payoff, plus pathwise derivatives to spot and vol (chosen) | The paper's setting; labels and derivatives are unbiased, so least squares learns the price and Greeks | Very noisy labels |
| Labels | Exact prices | Clean | Not the point: real targets have no closed form |
| Loss | Value MSE + weight x derivative MSE, both in standardised units, derivatives averaged over inputs, weight 1 (chosen) | One scale for every term; no tuning | The paper also normalises each derivative by its own size; not needed here |
| Inputs | Spot and vol, strike, expiry and rate fixed (chosen) | Two derivatives per path; vega tests a non-trivial pathwise formula | No higher-dimensional basket, where the paper's gains are larger |
| Baseline | Same network, budget and seeds without derivatives, no regularisation (chosen) | Isolates the derivative term | Overfits at small sizes; a regularised baseline would close part of the gap (stated, not tested) |

## Decision
`fit(..., dydx=, weight=)` in `ml/net.py`; `ml/differential.py` (`CallSetup`, `paths`,
`samples`); `studies/ml_diff_study.py`.

## Consequences
- The pathwise payoff, delta and vega means equal the Black-Scholes values within 4 standard
  errors (400,000 paths, three points); differential training cuts the delta error by more
  than half at a fixed budget (test).
- Study: 256 samples with derivatives match about 1,900 without them on price, delta and vega;
  at 16,384 samples the derivatives still cut the delta error 2.5 times. Part of the
  small-sample gap is the payoffs-only network overfitting the noise.
