# S1 and S2: pricing three ways, Greeks, American options and delta hedging

## Question
Can one person build a pricing library in which every number is checked by an independent
method, every numerical method converges at the rate theory says, and the hedging maths can be
seen at work on real market data?

## Why it matters
Strats and quant developers at banks maintain pricers that must be right before they are fast.
The everyday tools are exactly these: closed forms as references, Monte Carlo for path
dependence and many dimensions, trees and PDEs for early exercise, Greeks for hedging, and a
clear account of where a hedged book's P&L comes from (gamma against theta, implied against
realised variance). Model validation teams ask the same questions this repo's tests ask: does
it agree with another method, and does the error shrink at the right rate?

## Data
- Synthetic: every method is tested on known answers with fixed seeds.

## Method
1. **One interface** (ADR-0002): instruments, models (Black-Scholes, Black-76, Bachelier) and
   engines with `price(option, model)`.
2. **Closed forms and Greeks** (ADR-0003): one Black-76 formula for both lognormal models,
   analytic Greeks, bump-and-reprice for any engine, implied volatility by Brent after a
   no-arbitrage check.
3. **Monte Carlo** (ADR-0004): exact terminal sampling, antithetic, control variate, randomised
   Sobol with honest error bars; exact and Euler paths; pathwise and likelihood-ratio Greeks.
4. **Trees, PDEs, American options** (ADR-0005): CRR tree with the exercise boundary;
   theta-scheme PDE in ln S with the strike on a node and a Rannacher start; Longstaff-Schwartz
   priced on paths independent of the regression.
5. **Delta hedging** (ADR-0006): sell at implied vol, hedge along any price paths, compare with
   the gamma formula.

## Results
All numbers are generated: see the [README](../../../README.md) headline table and sections.
In short: tree, Crank-Nicolson and Longstaff-Schwartz agree on the Longstaff-Schwartz American
put to within 1e-3; Crank-Nicolson converges with slope -2.00, Monte Carlo -0.54 and Sobol
-1.04; Euler's strong and weak orders are 0.49 and 1.00; Monte Carlo Greeks sit within 0.5
standard errors of the analytic values; the fair-vol hedging error is within 2% of the
Derman-Kamal formula. (A market study on SPY options was removed on 2026-12-05: its data
terms did not allow publishing results; ADR-0031.)

## What went wrong and how I found it
- **Control variate blow-up.** Under Bachelier with antithetic sampling the control is exactly
  constant, its variance was rounding noise, and the price came out 56 standard errors off.
  Caught by a test that runs every model with every sampling option.
- **Erratic PDE convergence.** Error ratios jumped between 0.6 and 20 because the grid was centred
  on the spot, so the payoff's kink fell in a different place each refinement. Putting the strike
  on a node made the Crank-Nicolson ratio exactly 4.
- **A wrong claim on a chart.** I first labelled the tree's oscillation as odd against even step
  counts; plotting them separately showed both oscillate. The cause is the strike's position
  between nodes.
- **Linux-only CI failure.** The reproduction test passed on macOS and failed on Linux: different
  linear-algebra libraries move prices by about 1e-13 and a fitted slope by 3e-8. The test now
  uses tolerances at the scale of the numbers and names the first value that differs.
- **A test expecting too much.** I expected hedging at the true vol to make the P&L almost
  certain; discrete rebalancing still leaves an error. The test now checks the Derman-Kamal
  formula instead.

## Limitations
- The American PDE uses projection (first order near the boundary); PSOR or a penalty method
  would be more accurate. Longstaff-Schwartz gives a low-biased price and no upper bound.
- Monte Carlo Greeks are for Black-Scholes only.
- Everything is Python; speed is not yet measured (that comes with the C++ port).

## Next steps
- S6: port the closed forms, Monte Carlo and Crank-Nicolson to C++ with pybind11, match the
  Python to 1e-10 (closed forms) or within Monte Carlo error, and benchmark Python against NumPy
  against C++.
- S3: implied-vol surfaces (SVI, Heston, SABR) using the implied-vol solver built here.
