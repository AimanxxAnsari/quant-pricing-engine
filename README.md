# quant-pricing-engine

[![CI](https://github.com/AimanxxAnsari/quant-pricing-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/AimanxxAnsari/quant-pricing-engine/actions/workflows/ci.yml)

**Derivatives pricing three ways, proved against each other.**

An independent quant project on derivatives pricing and numerical methods. Every price comes
from several methods that must agree: closed forms, Monte Carlo, binomial trees and
finite-difference PDEs, and each method's convergence rate is checked against theory. Greeks are
computed analytically, by bump-and-reprice and by Monte Carlo (pathwise and likelihood ratio);
American options by tree, PDE and Longstaff-Schwartz. A delta-hedging simulator shows where
option P&L comes from, on synthetic paths. The core
is also in C++, matching the Python reference and timed against it. Volatility surfaces are
fitted with SVI, SSVI, Heston and SABR, checked for static arbitrage and turned into Dupire local
vol.
Rates: discount curves bootstrapped from SONIA swaps and US Treasury par yields with four
interpolations, checked against QuantLib, EIOPA and the Bank of England's own curve; swap risk
by rebuilding the curve; SONIA caps, floors and swaptions; and Hull-White with Jamshidian
swaptions, a trinomial tree and Monte Carlo that agree.
Exotics: barrier and Asian options by closed form, PDE and Monte Carlo, and an autocallable
priced under Black-Scholes, Heston and local vol fitted to one surface. Counterparty risk:
swap exposure under Hull-White, checked against exact swaptions, and CVA with netting and
collateral. ML for pricing: networks that learn Black-Scholes (and where they break),
differential ML on simulated paths, and a Heston surrogate trained on the C++ pricer that
calibrates in milliseconds, scored against the direct COS calibration.
Write-ups: [S1-S2](docs/projects/s1-s2/PROJECT.md), [S6 C++](docs/projects/s6/PROJECT.md),
[S3 volatility surfaces](docs/projects/s3/PROJECT.md), [S4 rates](docs/projects/s4/PROJECT.md),
[S5 exotics and counterparty risk](docs/projects/s5/PROJECT.md),
[S7 ML for pricing](docs/projects/s7/PROJECT.md).

## Headline results

<!-- HEADLINE:START -->
| check | methods or theory | result |
|---|---|---|
| American put (Longstaff-Schwartz 2001, S = 36, K = 40) | tree, Crank-Nicolson, Longstaff-Schwartz | 4.4867, 4.4865, 4.4872 ± 0.0093 |
| Crank-Nicolson convergence | theory: order 2 | slope -2.00 |
| Monte Carlo error | theory: slope -0.5; Sobol near -1 | -0.54; Sobol -1.04 |
| Euler scheme | theory: strong 0.5, weak 1 | 0.49, 1.00 |
| Monte Carlo Greeks vs analytic | pathwise and likelihood ratio | largest gap 0.5 standard errors |
| Delta-hedging error at fair vol | Derman-Kamal sqrt(pi/4) sigma vega / sqrt(N) | 1.02x the formula at 1,024 rebalances |
| C++ against NumPy (Apple M2 Pro) | same answers, timed on the same jobs | tree 29x, Crank-Nicolson 5.1x, Monte Carlo 0.8x, Heston COS 3.8x |
| Static arbitrage in SVI (Vogt's smile) | Gatheral-Jacquier g(k) >= 0 | min g -0.033; arbitrage-free refit moves it 0.72 vol pts |
| Heston COS vs Lewis integral; the little trap | two pricers, one characteristic function | largest gap 4e-10; original formula 22.44 vs 15.24 at 5 years |
| Local vol repriced by the forward Dupire PDE | must give the SSVI surface back | within 0.022 vol pts on 3,201 points |
| SONIA curve rebuilt from 20 swaps vs the Bank of England's (20 days to 2026-11-27) | four interpolations, every swap repriced | worst zero-rate gap 0.48 bp (monotone convex) to 2.60 bp (log-linear) |
| Off-pillar prices and risk (Treasury and SONIA, 2026-11-27) | 1 bp quote bumps, curve rebuilt | 13Y STRIP zero rate spans 7.9 bp across methods; monotone convex up/down deltas up to 29% of DV01 apart (kinks) |
| Hull-White: Jamshidian vs tree vs Monte Carlo (SONIA, 2026-11-27) | same swaptions and bond options, three methods | tree first order (error x steps -0.83 to -0.80); Monte Carlo within 0.97 se; fit to flat 90 bp: 83 to 96 bp off the calibration set |
| Barrier options: Reiner-Rubinstein vs Crank-Nicolson vs bridge Monte Carlo | three methods, continuous monitoring | PDE within 3e-05; Monte Carlo within 1.3 se; treating 4 dates a year as continuous undervalues a knock-out by up to 58% |
| Asian calls: geometric control variate and Levy's approximation | Kemna-Vorst exact geometric price as the control | variance cut 137x to 3,215x; Levy off by up to 2.9% |
| Autocallable on one synthetic surface | Black-Scholes, Heston, local vol; same market | fair monthly coupon 1.68% (Black-Scholes) to 2.49% (local vol) |
| Swap exposure under Hull-White (SONIA, 2026-11-27) | discounted EE at each reset = Jamshidian swaption | Monte Carlo within 1.1 se at 9 resets |
| CVA with netting and collateral (SONIA, 2026-11-27, synthetic credit) | Monte Carlo vs semi-analytic from swaptions | 20,786 vs 20,787; netting -24%; zero threshold, 2-week margin period: 10% of uncollateralised |
| A network learns Black-Scholes (autodiff Greeks) | softplus and ReLU, exact prices on a training box | price error 2.5 bp of spot; ReLU gamma error 15x softplus's |
| Differential ML (Huge and Savine) on one path per sample | payoffs alone vs payoffs and pathwise derivatives | delta error 6.9x lower at 256 samples, 2.5x at 16,384 |
| Heston surrogate: parameters to an 88-point vol grid | trained on the C++ COS pricer; unseen parameter sets | median 0.057 vol pts, 99th percentile 0.27 |
| Heston calibrated through the surrogate | surrogate vs direct COS, scored with COS on unseen parameter sets | surrogate 0.038 vol pts at the fit |
<!-- HEADLINE:END -->

Generated from the committed study results by `make report`; every number is explained in its
section below.

## One interface, every method

Instruments, models and engines are separate types, and every engine has
`price(option, model)` ([ADR-0002](docs/decisions/ADR-0002-instrument-model-engine.md)):

<!-- EXAMPLE:START -->
```python
from quant_pricing import BlackScholes, Exercise, OptionKind, VanillaOption
from quant_pricing.analytic import AnalyticEngine
from quant_pricing.lsm import LongstaffSchwartzEngine
from quant_pricing.montecarlo import MonteCarloEngine
from quant_pricing.pde import PDEEngine
from quant_pricing.trees import BinomialEngine

model = BlackScholes(spot=36.0, rate=0.06, vol=0.2)
european = VanillaOption(OptionKind.PUT, strike=40.0, expiry=1.0)
american = VanillaOption(OptionKind.PUT, 40.0, 1.0, Exercise.AMERICAN)

for engine in (
    AnalyticEngine(),
    MonteCarloEngine(sobol=True, n_paths=16 * 2**12),
    BinomialEngine(2000),
    PDEEngine(),
):
    print(f"{type(engine).__name__:16} {engine.price(european, model):.4f}")
for engine in (BinomialEngine(2000), PDEEngine(), LongstaffSchwartzEngine()):
    print(f"{type(engine).__name__:24} {engine.price(american, model):.4f}")
```
<!-- EXAMPLE:END -->

Output (checked by `tests/test_readme_example.py`):

```text
AnalyticEngine   3.8443
MonteCarloEngine 3.8443
BinomialEngine   3.8443
PDEEngine        3.8440
BinomialEngine           4.4867
PDEEngine                4.4852
LongstaffSchwartzEngine  4.4872
```

Units and conventions are in one place: [docs/design/conventions.md](docs/design/conventions.md).

## The models in formulas

Under the risk-neutral measure, with forward $F = S e^{(r-q)T}$, discount factor $D = e^{-rT}$
and $s = +1$ for a call, $-1$ for a put:

$$
V_{\text{Black}} = D\left[s F N(s d_1) - s K N(s d_2)\right], \qquad
d_{1,2} = \frac{\ln(F/K) \pm \tfrac12 \sigma^2 T}{\sigma\sqrt{T}}
$$

$$
V_{\text{Bachelier}} = D\left[s (F - K) N(s d) + \sigma_n \sqrt{T}\, n(d)\right], \qquad
d = \frac{F - K}{\sigma_n \sqrt{T}}
$$

The PDE that the finite-difference engine solves, in $x = \ln S$ and time to expiry $\tau$:

$$
\frac{\partial V}{\partial \tau} = \tfrac12 \sigma^2 \frac{\partial^2 V}{\partial x^2}
+ \left(r - q - \tfrac12 \sigma^2\right) \frac{\partial V}{\partial x} - r V
$$

The binomial tree: $u = e^{\sigma\sqrt{\Delta t}}$, $d = 1/u$,
$p = \dfrac{e^{(r-q)\Delta t} - d}{u - d}$, and for American options
$V = \max\left(e^{-r\Delta t}\left[p V_u + (1-p) V_d\right],\ \text{payoff}\right)$.

A delta-hedged short option sold at implied vol $\sigma_i$ gains, over each step,

$$
\Delta\Pi \approx \tfrac12 \Gamma S^2 \left(\sigma_i^2\, \Delta t - \left(\frac{\Delta S}{S}\right)^2\right),
$$

and with the right volatility its error after $N$ rebalances has standard deviation about
$\sqrt{\pi/4}\ \sigma\, \text{vega} / \sqrt{N}$ (Derman and Kamal 1999).

## Roadmap

| Part | Topic | Progress |
|---|---|---|
| S1 | Black-Scholes, Black-76 and Bachelier closed forms; analytic and bumped Greeks; put-call parity; implied volatility | Built ([design](docs/design/analytic.md), [notes](docs/learning/black-scholes.md)) |
| S1 | Monte Carlo: exact and Euler paths, pathwise and likelihood-ratio Greeks, variance reduction, Sobol | Built ([design](docs/design/montecarlo.md), [notes](docs/learning/monte-carlo.md)) |
| S2 | Binomial trees; explicit, implicit and Crank-Nicolson PDE; American puts by tree, PDE and Longstaff-Schwartz; convergence orders | Built ([design](docs/design/numerics.md), [notes](docs/learning/numerical-methods.md)) |
| S1 | Delta-hedging simulator | Built ([design](docs/design/hedging.md), [notes](docs/learning/delta-hedging.md)) |
| S6 | C++ core (pybind11, GoogleTest, Google Benchmark) matching the Python reference | Built: every engine ported and matching its Python twin (1e-12 to 1e-9), plus the Heston COS pricer (1e-11); speed measured ([design](docs/design/cpp.md), [notes](docs/learning/cpp-and-bindings.md), [write-up](docs/projects/s6/PROJECT.md)) |
| S3 | Volatility surfaces: SVI and SSVI, Heston (COS), SABR, Dupire local vol, a 30-day variance-swap index | Built ([design](docs/design/vol-surfaces.md), [notes](docs/learning/volatility-surfaces.md), [write-up](docs/projects/s3/PROJECT.md)) |
| S4 | Rates: day counts, calendars, curves (four interpolations, Smith-Wilson), swaps and risk, caps, floors, swaptions, Hull-White | Built ([design](docs/design/rates.md), [notes](docs/learning/rates.md), [write-up](docs/projects/s4/PROJECT.md)) |
| S5 | Exotics and counterparty risk: barriers, Asians, an autocallable; swap exposure, CVA, netting and collateral | Built ([exotics](docs/design/exotics.md), [counterparty](docs/design/xva.md), [notes](docs/learning/exotics-and-xva.md), [write-up](docs/projects/s5/PROJECT.md)) |
| S7 | ML for pricing: neural surrogates with autodiff Greeks, differential ML, a Heston surrogate for calibration | Built ([design](docs/design/ml.md), [notes](docs/learning/ml-for-pricing.md), [write-up](docs/projects/s7/PROJECT.md)) |

## Monte Carlo: convergence, variance reduction and Greeks

<!-- MONTECARLO:START -->
Generated by `uv run python -m quant_pricing.studies.montecarlo_study` (synthetic, fixed seeds;
every shown digit reproduces on any platform, checked in CI). At-the-money call: S = K = 100,
r = 5%, q = 1%, sigma = 20%, T = 1, exact price 9.8263.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/mc_convergence-dark.png"><img src="reports/figures/mc_convergence.png" alt="Monte Carlo error against path count" width="100%"></picture>

Plain Monte Carlo error falls with slope -0.54 (theory -0.50).
At N = 262,144 the error is smaller than plain Monte Carlo by: antithetic 1.3x, control variate 2.0x, Sobol (randomised) 184.7x, all three 124.6x.
Randomised Sobol falls with slope -1.04 (close to 1/N: in one dimension quasi-Monte Carlo beats the 1/sqrt(N) rate).

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/euler_orders-dark.png"><img src="reports/figures/euler_orders.png" alt="Euler scheme strong and weak error" width="100%"></picture>

Fitted orders: strong 0.49 (theory 0.5), weak 1.00 (theory 1).
For European options the exact terminal distribution is used, so pricing has no time-step error.

Greeks three ways (1,000,000 paths for Monte Carlo):

| Greek | analytic | bump-and-reprice | pathwise (± 1 s.e.) | likelihood ratio (± 1 s.e.) |
|---|---|---|---|---|
| delta | 0.6118 | 0.6118 | 0.6118 ± 0.0006 | 0.6120 ± 0.0014 |
| gamma | 0.0189 | 0.0189 | not defined | 0.0189 ± 0.0001 |
| vega | 37.7593 | 37.7593 | 37.7522 ± 0.0746 | 37.8833 ± 0.2705 |

The largest gap between a Monte Carlo Greek and its analytic value is 0.5 standard
errors. The likelihood-ratio delta is 2.5x noisier than the pathwise delta;
pathwise gamma is not defined because the call's payoff has a kink at the strike.
<!-- MONTECARLO:END -->

## Trees, PDEs and American options

<!-- NUMERICS:START -->
Generated by `uv run python -m quant_pricing.studies.numerics_study` (deterministic; every shown
digit reproduces on any platform, checked in CI). The test case is the American put from
Longstaff and Schwartz (2001), Table 1.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/grid_convergence-dark.png"><img src="reports/figures/grid_convergence.png" alt="Tree and PDE error by grid size" width="100%"></picture>

Fitted slopes of log error on log grid size: tree -0.89 (theory -1, oscillating
as the strike's position between nodes changes with the step count), Crank-Nicolson
-2.00 (theory -2), implicit
-1.55: refining space and time together mixes its second-order space
error with its first-order time error, and the error ratio on the last doubling is
2.36, heading towards 2 as the time error takes over. The strike sits on a grid
node and the price at the spot is interpolated, so the payoff's kink is treated the same way at
every resolution.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/rannacher-dark.png"><img src="reports/figures/rannacher.png" alt="Crank-Nicolson with and without Rannacher" width="100%"></picture>

With few time steps, plain Crank-Nicolson converges with slope -1.57; with two
implicit steps at the start (Rannacher) the slope is -1.85 (theory -2) and
the error is 11x smaller on average.

American put, three methods:

| method | settings | price | difference from tree |
|---|---|---|---|
| binomial tree | 20,000 steps | 4.4867 | reference |
| PDE, Crank-Nicolson | 3,200 x 3,200 | 4.4865 | -0.0002 |
| PDE, implicit | 3,200 x 3,200 | 4.4863 | -0.0004 |
| Longstaff-Schwartz | 100,000 paths, 50 dates | 4.4872 ± 0.0093 | +0.0005 (+0.1 s.e.) |
| European (closed form) |  | 3.8443 | -0.6424 |

Early exercise is worth 0.6424 here. The PDE floors the value at the exercise
value after each step, which is only first order in time near the boundary; at this grid size
it is 0.0002 below the tree. Longstaff-Schwartz allows
exercise on 50 dates only and uses an estimated rule, both of which can only lower the
price; here it is +0.1 standard errors from the tree, so that low bias is smaller than the Monte Carlo noise.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/exercise_boundary-dark.png"><img src="reports/figures/exercise_boundary.png" alt="American put exercise boundary" width="100%"></picture>
<!-- NUMERICS:END -->

## Delta hedging: where option P&L comes from

<!-- HEDGING:START -->
Generated by `uv run python -m quant_pricing.studies.hedging_study` (synthetic, fixed seeds).
A 3-month at-the-money call (price 4.222) is sold at 20%
implied vol and delta-hedged on 4,000 GBM paths.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/hedging_error-dark.png"><img src="reports/figures/hedging_error.png" alt="Hedging error against rebalancing" width="100%"></picture>

| case | mean P&L (1024 rebalances) | std (8) | std (1024) | std shrinks 8 to 1024 |
|---|---|---|---|---|
| fair (20% realised, hedged at 20%) | -0.001 | 1.142 | 0.112 | 10.2x |
| hedged at true vol (25% realised, hedged at 25%) | -0.992 | 1.427 | 0.139 | 10.3x |
| hedged at implied vol (25% realised, hedged at 20%) | -1.002 | 1.477 | 0.441 | 3.3x |

- With the right volatility the P&L averages about zero and its spread falls like 1/sqrt(N): at
  1024 rebalances it is 1.02x the Derman-Kamal estimate.
- Selling at 20% when the stock moves at 25% loses about 0.990 per option on
  average either way. Hedging at the true vol locks that loss in (spread
  0.139 at 1024 rebalances); hedging at the implied vol leaves a spread of
  0.441, which shrinks only 3.3x from
  8 to 1024 rebalances against 10.2x in the fair case
  (sqrt(128) = 11.3). The loss accrues as
  1/2 Gamma S^2 (sigma_implied^2 - sigma_realised^2) dt, so it depends on where the path goes,
  and that part does not shrink with rebalancing.
<!-- HEDGING:END -->

## Volatility surfaces

### SVI, SSVI and static arbitrage

<!-- SVI:START -->
Generated by `uv run python -m quant_pricing.studies.svi_study` (synthetic, fixed seeds).

Raw SVI writes one expiry's total variance $w(k) = \sigma^2 T$ against log-moneyness
$k = \ln(K/F)$ as

$$ w(k) = a + b\left(\rho (k - m) + \sqrt{(k - m)^2 + s^2}\right). $$

A slice is free of butterfly arbitrage exactly when its implied density is non-negative,
which Gatheral and Jacquier (2014) reduce to

$$ g(k) = \left(1 - \frac{k w'}{2w}\right)^2 - \frac{w'^2}{4}\left(\frac{1}{w} + \frac{1}{4}\right) + \frac{w''}{2} \ \ge\ 0, \qquad p(k) = \frac{g(k)}{\sqrt{2\pi w}} e^{-d_-^2/2}. $$

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/svi_arbitrage-dark.png"><img src="reports/figures/svi_arbitrage.png" alt="Vogt's SVI smile" width="100%"></picture>

- Vogt's smile (their example 3.1) looks harmless, but g reaches -0.0329: the
  density is negative for k between 0.65 and 1.24, so a butterfly there has a
  negative price.
- Refitting the same quotes with g >= 0 imposed (SLSQP on a grid) moves the smile by
  0.72 vol points RMSE (1.85 at worst), and
  the new density integrates to 1.000000.
- On noise-free quotes from a known SVI smile the fit recovers all five parameters to
  within 1e-12.

SSVI (Gatheral and Jacquier, section 4) ties every expiry together through the at-the-money
total variance $\theta_t$:

$$ w(k, \theta_t) = \frac{\theta_t}{2}\left(1 + \rho\varphi(\theta_t) k + \sqrt{(\varphi(\theta_t)k + \rho)^2 + 1 - \rho^2}\right), \qquad \varphi(\theta) = \frac{\eta}{\theta^\gamma (1+\theta)^{1-\gamma}}. $$

With $\theta_t$ non-decreasing, $0 < \gamma \le 1/2$ and $\eta(1 + |\rho|) \le 2$ the whole
surface is free of static arbitrage; the fit imposes exactly these bounds.

| SSVI | rho | eta | gamma | RMSE vs quotes (vol pts) | RMSE vs true surface |
|---|---|---|---|---|---|
| true | -0.3000 | 1.2000 | 0.4000 |  |  |
| fit, no noise | -0.3000 | 1.2000 | 0.4000 | 0.000 | 0.000 |
| fit, 1 vol point noise | -0.3082 | 1.2164 | 0.3765 | 0.887 | 0.382 |

With 1 vol point noise on 21 quotes per expiry, the fitted
surface is 0.38 vol points from the true one: the fit averages
the noise out rather than following it.
<!-- SVI:END -->

### Heston: COS pricing, checks and calibration

<!-- HESTON:START -->
Generated by `uv run python -m quant_pricing.studies.heston_study` (synthetic, fixed seeds).

$$ \frac{dF_t}{F_t} = \sqrt{v_t}\,dW_1, \qquad dv_t = \kappa(\theta - v_t)\,dt + \xi\sqrt{v_t}\,dW_2, \qquad d\langle W_1, W_2\rangle = \rho\,dt. $$

Prices come from the characteristic function $\varphi(u) = E[e^{iu\ln(F_T/F)}]$ by the COS
method (Fang and Oosterlee 2008): a put is $D K \sum_k' \mathrm{Re}[\varphi(u_k)
e^{iu_k(x-a)}] V_k$ with $u_k = k\pi/(b-a)$ and closed-form $V_k$. The Lewis integral and
Monte Carlo check it.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/heston_checks-dark.png"><img src="reports/figures/heston_checks.png" alt="Heston COS and Monte Carlo" width="100%"></picture>

- COS against Lewis: with the number of terms chosen from the decay of $\varphi$, the largest
  gap over 7 strikes is 4.2e-10 (prices on a forward of 100). The left chart shows
  the error falling exponentially in N until the truncation range is covered.
- Monte Carlo, at-the-money call, 200,000 paths: with 1 step a year, QE is
  -4.8 standard errors from COS and Euler -27.8; with
  32 steps, -1.3 and +1.0. These parameters break the
  Feller condition, so the variance often hits zero, which is where Euler's truncation biases it.

The little Heston trap (Albrecher et al. 2007), at-the-money call by the Lewis integral:
from 5 years the original form gives the wrong price, because its complex logarithm crosses a branch cut.

| expiry (years) | little-trap form | COS | original form |
|---|---|---|---|
| 1 | 5.785155 | 5.785155 | 5.785155 |
| 2 | 8.868127 | 8.868127 | 8.868127 |
| 5 | 15.239299 | 15.239299 | 22.439734 |
| 10 | 22.318946 | 22.318946 | 44.375401 |
| 20 | 31.908079 | 31.908079 | 71.643657 |

Calibration to a synthetic surface (6 expiries from 7 to 240 days, 15 strikes each) generated
from known parameters, by least squares on implied vols:

| parameter | true | fitted, no noise | fitted, 0.5 vol pt noise |
|---|---|---|---|
| v0 | 0.3000 | 0.3000 | 0.2998 |
| kappa | 3.0000 | 3.0000 | 3.1595 |
| theta | 0.2500 | 0.2500 | 0.2506 |
| xi | 1.8000 | 1.8000 | 1.8148 |
| rho | -0.3500 | -0.3500 | -0.3537 |

Without noise the parameters come back to the digits shown. With noise, kappa moves most
(5.3% from its true value) and the fit is 0.51 vol points
from the noisy quotes.
<!-- HESTON:END -->

### SABR: Hagan, Obloj and their limits

<!-- SABR:START -->
Generated by `uv run python -m quant_pricing.studies.sabr_study` (synthetic, fixed seeds).

SABR: $dF = a F^\beta dW_1$, $da = \nu a\, dW_2$, $d\langle W_1, W_2\rangle = \rho\,dt$,
$a_0 = \alpha$. Hagan et al. (2002) give the implied vol as an expansion in $T$; Obloj (2008)
replaces its leading term with the exact short-expiry limit,
$\sigma_0 = \nu\ln(F/K)/x(z)$ with
$z = \nu(F^{1-\beta} - K^{1-\beta})/(\alpha(1-\beta))$.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/sabr_checks-dark.png"><img src="reports/figures/sabr_checks.png" alt="SABR accuracy and densities" width="100%"></picture>

| expiry (years) | nu^2 T | Monte Carlo vol, -1 sd / ATM / +1 sd (%) | Obloj minus MC (vol pts) | Hagan minus MC | MC: standard error / shift when steps halve |
|---|---|---|---|---|---|
| 0.05 | 0.03 | 26.05 / 24.96 / 24.08 | +0.13 / +0.09 / +0.08 | +0.13 / +0.09 / +0.08 | 0.28 / 0.04 |
| 0.25 | 0.16 | 27.79 / 25.14 / 23.54 | +0.24 / +0.11 / +0.09 | +0.24 / +0.11 / +0.09 | 0.27 / 0.11 |
| 1 | 0.64 | 31.83 / 25.87 / 24.06 | +0.50 / +0.11 / +0.11 | +0.49 / +0.11 / +0.11 | 0.28 / 0.08 |
| 3 | 1.92 | 35.14 / 25.69 / 25.11 | +5.53 / +2.25 / +2.75 | +5.51 / +2.25 / +2.73 | 0.38 / 0.50 |

- At 0.05 years both formulas are within 0.13 vol points of Monte
  Carlo, which is inside the Monte Carlo's own standard error (0.28), so the check cannot tell them apart from exact there. At 3 years they are up to 5.53 points off, far
  beyond the Monte Carlo's noise (0.38) and step shift (0.50): they are
  expansions in $\nu^2 T$, and here $\nu^2 T$ reaches 1.9.
- Obloj's correction changes the vol by at most 1.00 at beta = 0, 0.25 at beta = 0.5, 0.00 at beta = 1 (strikes within one log-unit of the
  forward, 1-year expiry). It matters most for low beta and is zero at beta = 1.

| expiry (years) | Obloj: where the density is negative | Hagan: where it is negative |
|---|---|---|
| 1 | K 0.010 to 0.035 (down to -0.236) | none |
| 5 | K 0.010 to 0.460 (down to -15.115) | K 0.010 to 0.475 (down to -9.183) |
| 10 | K 0.010 to 0.695 (down to -3.087); K 2.520 to 2.995 (down to -0.004) | K 0.010 to 0.700 (down to -3.251); K 2.455 to 2.995 (down to -0.005) |

- Neither formula gives a valid density at low strikes for long expiries: the implied call
  prices stop being convex in the strike. Obloj's correction does not fix this here: its
  negative region is deeper than Hagan's at 5 years. Arbitrage-free SABR needs a different method (for example
  Hagan et al.'s 2014 PDE), which is not built here.

Fit with beta fixed at 0.5 to 15 strikes at 0.5 years:

| parameter | true | fitted, no noise | fitted, 0.5 vol pt noise |
|---|---|---|---|
| alpha | 0.2500 | 0.2500 | 0.2518 |
| rho | -0.3000 | -0.3000 | -0.2602 |
| nu | 0.8000 | 0.8000 | 0.7644 |
<!-- SABR:END -->

### Dupire local vol

<!-- LOCAL_VOL:START -->
Generated by `uv run python -m quant_pricing.studies.local_vol_study` (synthetic, deterministic).

Dupire's local vol, written in total implied variance $w(k, T)$ (Gatheral):

$$ \sigma_{loc}^2(k, T) = \frac{\partial w / \partial T}{g(k, T)}, $$

where $g$ is the butterfly function of the SVI section. So local vol exists exactly where the
surface has no butterfly arbitrage ($g > 0$) and no calendar arbitrage ($\partial_T w \ge 0$).
The forward Dupire PDE in $y = \ln(K/F)$, $C_T = \tfrac12\sigma_{loc}^2(C_{yy} - C_y)$,
prices every strike and expiry in one sweep (Crank-Nicolson with a Rannacher start).

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/local_vol-dark.png"><img src="reports/figures/local_vol.png" alt="Local and implied vol" width="100%"></picture>

| grid points | steps per year | 7 days | 30 days | 91 days | 182 days | 365 days |
|---|---|---|---|---|---|---|
| 401 | 100 | 0.3341 | 0.0611 | 0.0196 | 0.0100 | 0.0051 |
| 801 | 200 | 0.1069 | 0.0207 | 0.0074 | 0.0041 | 0.0022 |
| 1,601 | 400 | 0.0427 | 0.0100 | 0.0040 | 0.0023 | 0.0012 |
| 3,201 | 800 | 0.0217 | 0.0059 | 0.0023 | 0.0013 | 0.0006 |

- Self-consistency: run on the local vol, the PDE gives back the surface's own vols to
  0.0006 to 0.0217 vol points on the finest grid. The error falls
  like $h^p$ with $p$ between 1.0 and 1.3 (measured over the grids
  above; lowest at 182 days), below Crank-Nicolson's 2.
  A likely cause, not tested further: with $\theta$ rising from zero, SSVI's local vol grows
  very large near $T = 0$ away from the money, which a uniform grid resolves slowly.
- At the money the local-vol skew is 1.79 times the implied skew at
  7 days and 1.81 times at
  365 days: the short-expiry "rule of two".
<!-- LOCAL_VOL:END -->

## Rates: curves, swaps, options and Hull-White

A curve is a set of discount factors $D(t)$ at pillar dates, one per market quote, joined by an
interpolation. A SONIA swap's floating leg compounds the overnight rate, which on the same curve
is worth $D(s) - D(e)$, so the par rate is

$$ S = \frac{D(s) - D(e)}{\sum_i \tau_i D(t_i)}, \qquad f(t) = -\frac{d \ln D(t)}{dt}. $$

The bootstrap solves for each pillar's $D$ until every quote reprices (to about 1e-15), so the
interpolations differ only between pillars: in the forwards $f(t)$, in off-pillar prices and in
where risk lands. Conventions follow the markets (ACT/365F, UK and US calendars, modified
following); the calendars equal QuantLib's on every day from 1990 to 2040 and the day counts
agree to 1e-14.

### Four interpolations on the US Treasury par curve

<!-- RATES_CURVES:START -->
Generated by `uv run python -m quant_pricing.studies.rates_curve_study --fetch` from the US
Treasury par yield curve for 2026-11-27 (data through that date; free, no key; the numbers
change as new data arrives). Every method reprices every bond (largest pricing error
2e-16 per unit notional); they differ only between the pillars.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/rates_curves-dark.png"><img src="reports/figures/rates_curves.png" alt="Forward curves by interpolation" width="100%"></picture>

| interpolation | lowest forward (%) | largest jump at an inner pillar (bp) | total variation, 0 to 30y (bp) | 10Y +1 bp: largest forward move before 5Y (bp) | after 20Y (bp) |
|---|---|---|---|---|---|
| log-linear DF | 4.13 | 88.0 | 393 | 0.0000 | 0.01 |
| linear zero | 4.09 | 138.8 | 689 | 0.0000 | 0.13 |
| cubic zero | 4.10 | 0.0 | 608 | 0.2344 | 5.18 |
| monotone convex | 3.92 | 0.0 | 524 | 0.0058 | 0.81 |

- Monotone convex's lowest forward is at 0.005 years, before the first pillar: it shapes that interval from an extrapolated overnight end, where the other methods hold the rate flat. After the first pillar its lowest is 4.08%.
- Forwards are continuous at the inner pillars only for
  cubic zero and monotone convex. The roughest forward curve is linear zero
  (total variation 689 bp).
- Locality: after a 1 bp move in the 10Y quote, the forward curve before 5Y
  (fixed by shorter bonds) stays exactly still for log-linear DF and linear zero. The method that moves it most
  is cubic zero, by up to 0.2344 bp.
- After 20Y the moves range from 0.01 bp (log-linear DF) to 5.18 bp
  (cubic zero). The 20Y and 30Y bonds pay coupons on the moved part of the curve, so
  even the local methods shift there a little; cubic zero carries the bump furthest.
- Beyond the 30-year bond, the flat forward gives a 60-year zero rate of
  5.09%. Smith-Wilson (UFR 3.45%, alpha 0.1, an
  illustrative choice) gives 4.54%, and its 60-year forward is
  3.51% (annually compounded, like the UFR).
<!-- RATES_CURVES:END -->

### Round trip on the Bank of England SONIA curve

<!-- RATES_BOE:START -->
Generated by `uv run python -m quant_pricing.studies.rates_boe_study` from the Bank of England's
daily SONIA OIS curve, 2026-11-02 to 2026-11-27 (20 days; data through
2026-11-27). The Bank's site blocks scripted downloads, so the zip is saved by hand into
`data/raw/boe/` (git-ignored); the numbers change with the file used.

The Bank's fitted curve is taken as the truth. Twenty SONIA swaps (1 month to 25 years) are
priced on it, their par rates bootstrapped with each interpolation, and the result compared
with the Bank's zero rates and forwards at all 100 points of its grid.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/rates_boe-dark.png"><img src="reports/figures/rates_boe.png" alt="Bank of England round trip" width="100%"></picture>

| interpolation | zero error, max (bp) 2026-11-27 | zero RMS (bp) | forward RMS (bp) | forward max (bp) | all 20 days: worst zero max (bp) | mean forward RMS (bp) |
|---|---|---|---|---|---|---|
| log-linear DF | 2.37 | 0.45 | 4.8 | 17.8 | 2.60 | 4.4 |
| linear zero | 1.20 | 0.43 | 5.8 | 21.1 | 1.39 | 5.6 |
| cubic zero | 0.67 | 0.11 | 2.0 | 12.6 | 1.39 | 1.6 |
| monotone convex | 0.41 | 0.14 | 2.3 | 12.4 | 0.48 | 2.2 |

- Zero rates: monotone convex stays closest to the Bank's curve (worst
  0.48 bp over all days) and log-linear DF strays
  furthest (2.60 bp).
- Forwards are harder: the closest on average is cubic zero
  (1.6 bp RMS), the furthest
  linear zero (5.6 bp).
- Every method reprices the 20 swaps (largest error 2e-16 per unit
  notional over all days); what differs is what each one assumes between the pillars.
- The truth curve itself is good to 0.011 bp (built on half the Bank's
  grid and checked on the other half), 44 times smaller than the smallest gap
  above, so the gaps are the interpolations' own.
<!-- RATES_BOE:END -->

### Price and risk between the pillars

<!-- RATES_RISK:START -->
Generated by `uv run python -m quant_pricing.studies.rates_risk_study`: SONIA from the Bank of
England curve of 2026-11-27 (the round-trip quotes above), US Treasury par yields of
2026-11-27 (data through those dates; the numbers change with new data). Notional 10m.
DV01 and key-rate deltas are PV changes for a 1 bp rise in the quotes, with the curve rebuilt.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/rates_risk-dark.png"><img src="reports/figures/rates_risk.png" alt="Key-rate deltas by interpolation" width="100%"></picture>

| market | position | interpolation | PV | rate (%) | rate minus Bank curve (bp) | DV01 | quotes carrying 1%+ | opposite-sign risk (% of DV01) | key-rate sum minus DV01 (%) | largest up/down delta gap (% of DV01) |
|---|---|---|---|---|---|---|---|---|---|---|
| SONIA | 13Y receiver | log-linear DF | -2,303 | 4.9115 | +0.24 | -9,509 | 2 | 0.0 | -0.00 | 0.04 |
| SONIA | 13Y receiver | linear zero | 1,660 | 4.9074 | -0.17 | -9,513 | 2 | 0.2 | -0.00 | 0.03 |
| SONIA | 13Y receiver | cubic zero | 67 | 4.9090 | -0.01 | -9,510 | 7 | 42.2 | -0.00 | 0.06 |
| SONIA | 13Y receiver | monotone convex | -669 | 4.9098 | +0.07 | -9,509 | 4 | 15.2 | -9.26 | 29.03 |
| SONIA | 10Y into 10Y payer | log-linear DF | -3 | 5.4713 | -0.00 | 4,906 | 4 | 162.4 | -0.00 | 0.14 |
| SONIA | 10Y into 10Y payer | linear zero | -104 | 5.4711 | -0.02 | 4,908 | 4 | 162.3 | -0.00 | 0.13 |
| SONIA | 10Y into 10Y payer | cubic zero | 5 | 5.4714 | +0.00 | 4,905 | 3 | 162.5 | -0.00 | 0.14 |
| SONIA | 10Y into 10Y payer | monotone convex | -17 | 5.4713 | -0.00 | 4,906 | 4 | 162.4 | +0.05 | 0.85 |
| Treasury | 13Y STRIP | log-linear DF | 5,111,115 | 5.1585 | n/a | -6,622 | 5 | 15.9 | -0.00 | 0.05 |
| Treasury | 13Y STRIP | linear zero | 5,163,831 | 5.0796 | n/a | -6,673 | 5 | 17.8 | -0.00 | 0.05 |
| Treasury | 13Y STRIP | cubic zero | 5,158,642 | 5.0873 | n/a | -6,664 | 11 | 133.9 | -0.00 | 0.18 |
| Treasury | 13Y STRIP | monotone convex | 5,131,518 | 5.1279 | n/a | -6,631 | 6 | 20.2 | -0.21 | 1.38 |
| Treasury | 25Y STRIP | log-linear DF | 2,600,101 | 5.3846 | n/a | -6,502 | 6 | 28.5 | +0.00 | 0.15 |
| Treasury | 25Y STRIP | linear zero | 2,579,748 | 5.4160 | n/a | -6,495 | 6 | 34.8 | +0.00 | 0.19 |
| Treasury | 25Y STRIP | cubic zero | 2,540,907 | 5.4767 | n/a | -6,414 | 10 | 113.4 | +0.00 | 0.23 |
| Treasury | 25Y STRIP | monotone convex | 2,580,618 | 5.4147 | n/a | -6,470 | 6 | 34.5 | -0.14 | 0.80 |

- SONIA 13Y receiver: the methods' PVs span 3,963 (worth 0.42 bp of rate; largest mispricing log-linear DF (-2,303)); their DV01s differ by 0.04%.
- SONIA 10Y into 10Y payer: the methods' PVs span 109 (worth 0.02 bp of rate; largest mispricing linear zero (-104)); their DV01s differ by 0.06%.
- Treasury 13Y STRIP: the methods' PVs span 52,716 (worth 7.96 bp of rate; no outside truth); their DV01s differ by 0.77%.
- Treasury 25Y STRIP: the methods' PVs span 59,194 (worth 9.10 bp of rate; no outside truth); their DV01s differ by 1.36%.
- Where the risk sits (SONIA 13Y receiver): log-linear DF puts it on 2 quotes, cubic zero on 7, with 42% of the DV01 on quotes of the opposite sign: a hedge that sells some maturities to buy others.
- Where the risk sits (Treasury 13Y STRIP): log-linear DF puts it on 5 quotes, cubic zero on 11, with 134% of the DV01 on quotes of the opposite sign: a hedge that sells some maturities to buy others.
- The forward swap is long one maturity and short another, so every method shows 162% to 163% opposite-sign risk: that column only means something for single-maturity positions.
- Kinks: only monotone convex has up and down deltas more than 1% of the DV01 apart (worst 29%, SONIA 13Y receiver), and there the key-rate deltas miss the DV01 by up to 9.3%. Its formula changes region as quotes move (see `rates/risk.py`), so its 1 bp risk depends on the bump.
<!-- RATES_RISK:END -->

### Caps, floors and swaptions

<!-- RATES_OPTIONS:START -->
Generated by `uv run python -m quant_pricing.studies.rates_options_study` on the Bank of England
SONIA curve of 2026-11-27 (monotone convex), data through that date. There are no free
SONIA option quotes, so every option is priced at one illustrative normal vol of
90 bp; the results are about the models.

Caplet on the compounded rate over $[s, e]$, paid at $e$, with $F = (D(s)/D(e) - 1)/\tau$:
$\text{caplet} = N\tau D(e)\,\text{Bachelier}(F, K, T_s + \tau/3, \sigma_n)$; swaption
$= N A\,\text{Bachelier}(S, K, T, \sigma_n)$ with forward swap rate $S$ and annuity $A$.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/rates_options-dark.png"><img src="reports/figures/rates_options.png" alt="Cap smiles and caplets" width="100%"></picture>

| cap | at-the-money strike (%) | Black vol at -150 bp (%) | at the money | at +150 bp |
|---|---|---|---|---|
| 1Y | 4.592 | 23.19 | 19.35 | 16.57 |
| 5Y | 4.622 | 23.85 | 19.58 | 16.97 |
| 10Y | 4.724 | 23.11 | 19.13 | 16.54 |

- A market that is flat in normal vol needs a Black vol that falls with the strike: for the
  5Y cap it goes from 23.8% at -150 bp to
  17.0% at +150 bp. Lognormal vol scales with the
  rate level, so the same absolute moves are a larger share of a lower strike.
- In arrears, the first caplet (starting today) is worth 162 against
  0 fixed at the start: its rate is still being set. Over the
  5Y cap the backward-looking value is 2.2% higher; for the last
  year's caplets the gap is 1.0%, since tau / 3 is small next to their expiry.

At-the-money swaption premia (bp of notional, payer = receiver at the money):

| expiry \ tenor | 2Y | 5Y | 10Y |
|---|---|---|---|
| 1Y | 64.2 | 150.1 | 268.5 |
| 2Y | 86.4 | 202.4 | 361.3 |
| 5Y | 119.4 | 277.6 | 492.3 |
| 10Y | 131.5 | 303.7 | 535.8 |

- Payer minus receiver equals the forward swap to 3.5e-10 per 10m over the
  grid at -100, +0, +100 bp.
- Curve method: the 10Yx10Y forward swap rate moves by
  0.02 bp across the four interpolations and a swaption struck
  at the log-linear forward by 246 per 10m, against a premium of
  535,861. That is what 0.04 bp of normal vol would change.
<!-- RATES_OPTIONS:END -->

### Hull-White one-factor

<!-- RATES_HULL_WHITE:START -->
Generated by `uv run python -m quant_pricing.studies.rates_hull_white_study` on the Bank of
England SONIA curve of 2026-11-27 (monotone convex), data through that date. Swaption vols
are one illustrative flat normal vol (90 bp), as in the options
study.

$$ dr = (\theta(t) - a r)\,dt + \sigma\,dW, \qquad
\theta(t) = f_t(0,t) + a f(0,t) + \frac{\sigma^2}{2a}\left(1 - e^{-2at}\right), $$

so every discount factor on the curve is repriced. Swaptions by Jamshidian's decomposition into
bond options; checked against QuantLib's `JamshidianSwaptionEngine`, a trinomial tree and
Monte Carlo.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/rates_hull_white-dark.png"><img src="reports/figures/rates_hull_white.png" alt="Hull-White fit and tree" width="100%"></picture>

Fitted to the nine co-terminal swaptions into a 10-year end date: a = 0.0196,
sigma = 94.4 bp, RMSE 0.17 bp of normal vol.

| co-terminal swaption | model normal vol (bp) | minus market |
|---|---|---|
| 1Yx9Y | 90.11 | +0.11 |
| 2Yx8Y | 89.87 | -0.13 |
| 3Yx7Y | 89.79 | -0.21 |
| 4Yx6Y | 89.81 | -0.19 |
| 5Yx5Y | 89.88 | -0.12 |
| 6Yx4Y | 89.97 | -0.03 |
| 7Yx3Y | 90.08 | +0.08 |
| 8Yx2Y | 90.19 | +0.19 |
| 9Yx1Y | 90.30 | +0.30 |

Normal vols the fitted model gives for swaptions it was not fitted to:

| expiry \ tenor | 2Y | 5Y | 10Y |
|---|---|---|---|
| 1Y | 96.2 | 93.5 | 89.3 |
| 2Y | 95.1 | 92.4 | 88.2 |
| 5Y | 92.5 | 89.9 | 85.9 |
| 10Y | 88.7 | 86.3 | 82.6 |

- Off the calibration set the model ranges from 82.6 to 96.2
  bp against a flat 90: with one factor, every swaption's vol comes
  from the same a and sigma, so a flat surface in both expiry and tenor is out of reach.
- Tree: reprices the curve to 1e-15 at every step. The at-the-money
  bond option error falls from 1.9e-02 (28 steps) to
  5.2e-04 (896), but not smoothly: error x steps wanders
  between 0.03 and 0.52 and changes sign, because the strike's place
  between nodes moves as the grid refines. With the strike on a node, error x steps stays
  between -0.826 and -0.796: first order in the step.
- Monte Carlo (200,000 paths, exact sampling, a separate seed per swaption) against
  Jamshidian on the nine swaptions: largest gap 0.97 standard errors.
<!-- RATES_HULL_WHITE:END -->

## Exotic options

### Barrier options: four methods and the monitoring bias

<!-- BARRIERS:START -->
Generated by `uv run python -m quant_pricing.studies.barrier_study` (synthetic, fixed seeds):
S 100, r 5%, q 2%, sigma 25%, 200,000 paths.

Continuous monitoring has closed forms (Reiner and Rubinstein); a barrier checked every
$\Delta t$ is close to the continuous price with the barrier moved away from the spot
(Broadie, Glasserman and Kou):

$$ H \to H e^{\pm \beta \sigma \sqrt{\Delta t}}, \qquad
\beta = -\zeta(1/2)/\sqrt{2\pi} \approx 0.5826. $$

Monte Carlo on the grid with the Brownian-bridge weight
$\prod_i \big(1 - e^{-2 \ln(H/S_i) \ln(H/S_{i+1}) / (\sigma^2 \Delta t)}\big)$ prices
continuous monitoring without bias. The closed forms equal QuantLib's to 1e-12.

| option (S 100, K 100, 1 year) | closed form | PDE minus closed form | bridge Monte Carlo minus closed form |
|---|---|---|---|
| down-and-out call, H 90 | 8.1388 | +2.4e-05 | -0.0301 (-0.8 se) |
| up-and-out call, H 120 | 0.6727 | -3.2e-05 | +0.0007 (+0.1 se) |
| down-and-in put, H 90 | 8.1400 | +6.7e-06 | +0.0331 (+1.3 se) |

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/barriers-dark.png"><img src="reports/figures/barriers.png" alt="Barrier monitoring bias" width="100%"></picture>

| option | dates a year | discrete Monte Carlo | BGK minus MC (se) | continuous formula minus MC (%) |
|---|---|---|---|---|
| down-and-out call, H 90 | 4 | 10.3135 +- 0.0393 | -2.6 | -21.1 |
| down-and-out call, H 90 | 12 | 9.6054 +- 0.0390 | -0.8 | -15.3 |
| down-and-out call, H 90 | 52 | 8.8776 +- 0.0382 | +1.2 | -8.3 |
| down-and-out call, H 90 | 252 | 8.4948 +- 0.0378 | +0.6 | -4.2 |
| up-and-out call, H 120 | 4 | 1.6195 +- 0.0090 | +38.6 | -58.5 |
| up-and-out call, H 120 | 12 | 1.2336 +- 0.0078 | +12.5 | -45.5 |
| up-and-out call, H 120 | 52 | 0.9421 +- 0.0067 | +2.2 | -28.6 |
| up-and-out call, H 120 | 252 | 0.7913 +- 0.0060 | +0.5 | -15.0 |

- Treating a discretely monitored barrier as continuous undervalues the knock-out by up to
  58% (fewest dates), because the path can cross and come back between checks.
- With 12 dates a year, BGK overprices the up-and-out call at every barrier
  tried: by 82% with the barrier 0.5 sigma sqrt(dt) from the
  spot, and still 3.4% (8.6 se) at 4.7. BGK's shift is a
  result for many dates; this call pays the most (H - K) just below the barrier, where what
  the shift leaves out costs most. With 252 dates the same option agrees within
  0.5 se.
<!-- BARRIERS:END -->

### Asian options: the geometric control variate and Levy's approximation

<!-- ASIANS:START -->
Generated by `uv run python -m quant_pricing.studies.asian_study` (synthetic, fixed seeds):
1-year average-price calls on 12 monthly fixings, S 100, r 5%, q 2%, 100,000 paths.

The geometric average is lognormal, so its option has an exact Black price (Kemna and Vorst):
$\ln G \sim N\big(\ln S + (r - q - \tfrac{1}{2}\sigma^2)\bar t,\;
\tfrac{\sigma^2}{n^2}\sum_{i,j} \min(t_i, t_j)\big)$. The arithmetic option is
priced by Monte Carlo with the geometric one as a control variate, and by Levy's lognormal fit
to the first two moments. Geometric prices equal QuantLib's to 1e-12, Levy equals QuantLib's
Turnbull-Wakeman engine to 1e-12, and the controlled Monte Carlo agrees with QuantLib's.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/asians-dark.png"><img src="reports/figures/asians.png" alt="Asian control variate and Levy" width="100%"></picture>

| volatility | variance ratio, lowest over strikes | highest |
|---|---|---|
| 15% | 200 | 3,215 |
| 30% | 216 | 806 |
| 50% | 137 | 262 |

- The control variate cuts the variance by 137 to 3,215 times: the
  same accuracy for that many fewer paths. It helps most in and near the money (peak at strike
  90 at 15% vol, 85 at 30% vol, 80 at 50% vol) and least far out of the money and at high vol, where the two averages' payoffs
  differ most: when one pays and the other does not, they stop moving together.

| strike | vol | arithmetic (controlled MC) | Levy minus MC | geometric (exact) |
|---|---|---|---|---|
| 90 | 10% | 11.1218 +- 0.0002 | +0.0032 (+14 se, +0.03%) | 11.0421 |
| 90 | 20% | 11.9988 +- 0.0008 | +0.0319 (+40 se, +0.27%) | 11.7428 |
| 90 | 30% | 13.5870 +- 0.0017 | +0.0699 (+40 se, +0.51%) | 13.0676 |
| 90 | 40% | 15.4446 +- 0.0031 | +0.1283 (+41 se, +0.83%) | 14.5787 |
| 90 | 50% | 17.4114 +- 0.0051 | +0.2158 (+42 se, +1.24%) | 16.1165 |
| 90 | 60% | 19.4437 +- 0.0075 | +0.3186 (+43 se, +1.64%) | 17.6158 |
| 90 | 80% | 23.5010 +- 0.0146 | +0.6859 (+47 se, +2.92%) | 20.3867 |
| 100 | 10% | 3.2137 +- 0.0002 | +0.0040 (+22 se, +0.12%) | 3.1581 |
| 100 | 20% | 5.5199 +- 0.0007 | +0.0147 (+21 se, +0.27%) | 5.3277 |
| 100 | 30% | 7.8454 +- 0.0016 | +0.0390 (+25 se, +0.50%) | 7.4318 |
| 100 | 40% | 10.1669 +- 0.0030 | +0.0831 (+28 se, +0.82%) | 9.4445 |
| 100 | 50% | 12.4857 +- 0.0049 | +0.1443 (+29 se, +1.16%) | 11.3567 |
| 100 | 60% | 14.7756 +- 0.0073 | +0.2502 (+34 se, +1.69%) | 13.1624 |
| 100 | 80% | 19.3261 +- 0.0147 | +0.5469 (+37 se, +2.83%) | 16.4374 |
| 110 | 10% | 0.2979 +- 0.0001 | -0.0062 (-44 se, -2.09%) | 0.2791 |
| 110 | 20% | 1.9695 +- 0.0006 | -0.0170 (-27 se, -0.87%) | 1.8444 |
| 110 | 30% | 4.1278 +- 0.0015 | -0.0122 (-8 se, -0.30%) | 3.8114 |
| 110 | 40% | 6.4305 +- 0.0028 | +0.0097 (+3 se, +0.15%) | 5.8311 |
| 110 | 50% | 8.7783 +- 0.0047 | +0.0628 (+13 se, +0.72%) | 7.8102 |
| 110 | 60% | 11.1447 +- 0.0071 | +0.1453 (+20 se, +1.30%) | 9.7127 |
| 110 | 80% | 15.8486 +- 0.0145 | +0.4452 (+31 se, +2.81%) | 13.2231 |

- Levy is a lognormal with the right mean and variance, but the arithmetic average is not
  lognormal. At and in the money it overprices more as vol rises (at the money
  +0.12% at 10% vol, +2.83% at
  80%). Out of the money (strike 110) the error changes sign:
  -2.09% at 10% vol, +2.81% at
  80%. Largest relative miss: strike 90 at
  80% vol (+2.9%).
<!-- ASIANS:END -->

### An autocallable under Black-Scholes, Heston and local vol

<!-- AUTOCALLABLE:START -->
Generated by `uv run python -m quant_pricing.studies.autocallable_study` on a synthetic
market: the known SSVI surface of the local-vol study (no market data, deterministic).
200,000 paths per model, rates zero.

The note: 9 months, monthly observations, autocall at 100% of the reference level, coupon
at 70% with memory, knock-in put at 60% checked at maturity. Black-Scholes uses the
9-month at-the-money vol (47.7%); Heston is calibrated by COS to the
surface's vols (fit error 0.58 vol points, vol of vol
2.57); local vol is the SSVI surface itself. Each path simulator is
checked against its own vanilla prices (static replication of a one-date note) and reduces to
Black-Scholes in the limit (tests).

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/autocallable-dark.png"><img src="reports/figures/autocallable.png" alt="Autocallable under three models" width="100%"></picture>

| model | fair monthly coupon (%) | price at the BS fair coupon | called early (%) | knocked in (%) | expected life (months) |
|---|---|---|---|---|---|
| Black-Scholes | 1.677 | 1.0000 +- 0.0004 | 76.0 | 9.6 | 3.65 |
| Heston | 1.991 | 0.9914 +- 0.0004 | 77.6 | 9.0 | 3.43 |
| local vol | 2.488 | 0.9794 +- 0.0004 | 80.8 | 10.0 | 3.22 |

- The fair coupon is 2.49% a month under local vol and 1.68% under
  Black-Scholes: on the same market, the model alone moves it by 0.81 points
  a month, 7.3 points of notional if all 9 coupons
  are paid.
- At the Black-Scholes fair coupon the note is worth 1.0000 under Black-Scholes, 0.9914 under Heston, 0.9794 under local vol. A lower price means the issuer
  can pay a higher coupon for the same note.
- Delta (Black-Scholes, per unit of the reference level): bump and reprice
  0.187 +- 0.006, likelihood ratio 0.167
  +- 0.016, pathwise 0.047: pathwise misses the jumps
  at the barriers.
<!-- AUTOCALLABLE:END -->

## Counterparty risk

### Swap exposure under Hull-White

<!-- EXPOSURE:START -->
Generated by `uv run python -m quant_pricing.studies.exposure_study` on the Bank of England
SONIA curve of 2026-11-27, Hull-White a = 0.0196, sigma =
94.4 bp (fitted to an illustrative flat 90 bp normal vol, so the
levels are illustrative too); 100,000 paths sampled exactly (no time-step bias).

On each path the swap is revalued in closed form: the floating leg is the compounding since
the last reset minus $P(t, T_n)$, the fixed leg $K\sum \tau_i P(t, T_i)$. At a reset date a
payer swap's positive value is the payoff of a payer swaption into the rest of the swap, so

$$ \mathbb{E}\big[D(0, t)\, V(t)^+\big]
= \text{Swaption}_{\text{payer}}(t \to T_n). $$

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/exposure-dark.png"><img src="reports/figures/exposure.png" alt="Swap exposure profiles" width="100%"></picture>

| reset (years) | Jamshidian swaption | Monte Carlo discounted EE | gap (se) |
|---|---|---|---|
| 1.01 | 253,769 | 252,549 +- 1,103 | -1.1 |
| 2.00 | 303,940 | 303,714 +- 1,311 | -0.2 |
| 3.00 | 322,707 | 322,842 +- 1,356 | +0.1 |
| 4.00 | 320,827 | 320,974 +- 1,306 | +0.1 |
| 5.00 | 300,870 | 300,982 +- 1,188 | +0.1 |
| 6.01 | 264,420 | 264,512 +- 1,015 | +0.1 |
| 7.01 | 214,378 | 214,749 +- 805 | +0.5 |
| 8.01 | 152,396 | 152,582 +- 562 | +0.3 |
| 9.01 | 80,293 | 80,342 +- 291 | +0.2 |

- The 10-year payer's EE peaks at 471,993 after 5.00 years, just before an
  annual payment while that year's net coupon is still owed; once it is paid EE drops to
  401,267. That saw-tooth rides on a hump: exposure grows with rate uncertainty,
  then falls as fewer payments remain. The 97.5% PFE peaks at 2,051,447
  after 4.00 years (per 10m). Time-averaged EE over the life:
  335,019.
- Monte Carlo equals the exact swaption value at every reset date, within
  1.1 standard errors.
- Netting: over the first 5 years the netted EE is 37% below the sum of the
  stand-alone EEs, because the 5-year receiver offsets the payers' rate risk. After it matures
  only the two payers remain, they gain and lose together, and netting saves
  0%. Over the whole 10 years: 19%.
<!-- EXPOSURE:END -->

### CVA with netting and variation margin

<!-- CVA:START -->
Generated by `uv run python -m quant_pricing.studies.cva_study`: the exposure study's curve
(2026-11-27), Hull-White model and swaps, 100,000 paths. The counterparty is
synthetic: a flat 100 bp CDS spread and
40% recovery, so hazard $\lambda = s/(1 - R)$; default is
independent of rates.

$$ \text{CVA} = (1 - R)\,\mathbb{E}\Big[\sum_i D(0, t_i)\, E(t_i)\,
\big(Q(t_{i-1}) - Q(t_i)\big)\Big], \qquad
E(t) = \big(V(t) - C(t)\big)^+, $$

with collateral $C(t)$ called on $V(t - \delta)$ above a threshold $H$ (two-way variation
margin, margin period of risk $\delta$).

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/cva-dark.png"><img src="reports/figures/cva.png" alt="CVA with netting and collateral" width="100%"></picture>

| trade | CVA (no collateral) |
|---|---|
| 10Y payer | 23,911 +- 77 |
| 5Y receiver | 5,808 +- 22 |
| 5Y into 5Y payer | 17,418 +- 58 |
| sum of stand-alone | 47,137 |
| netting set | 35,889 +- 117 |

- The 10-year payer's CVA is 3.1 bp a year as a running spread. On its
  annual reset dates the Monte Carlo CVA (20,786) equals the semi-analytic CVA from
  exact Jamshidian swaptions (20,787): they differ by -0.02 standard
  errors.
- Netting cuts the set's CVA to 35,889 from 47,137 stand-alone
  (24% less).

| threshold | margin period none | margin period 2 weeks | margin period 4 weeks |
|---|---|---|---|
| 0m | 0 | 3,495 | 5,091 |
| 0.25m | 8,811 | 9,196 | 9,790 |
| 0.5m | 15,703 | 15,933 | 16,109 |
| 1m | 25,016 | 25,163 | 25,197 |
| 2m | 33,162 | 33,219 | 33,204 |
| 5m | 35,879 | 35,879 | 35,879 |
| none | 35,889 | 35,889 | 35,889 |

- With a zero threshold and a two-week margin period the netted CVA falls to 3,495
  (10% of uncollateralised): only the value moves during the margin
  period stay at risk. At a 5m threshold collateral is almost never called and
  CVA is within 0.03% of uncollateralised.
- The spikes after each annual payment in the fully collateralised profile come from the
  classical margin model: for a margin period after a payment, the collateral still reflects
  the value before it, so collateral posted against a coupon that has since been paid is
  briefly at risk. Modelling the trade flows inside the margin period (Andersen, Pykhtin and
  Sokol) would change this; it is not done here.
<!-- CVA:END -->

## ML for pricing

### A network learns Black-Scholes

<!-- ML_BLACK_SCHOLES:START -->
Generated by `uv run python -m quant_pricing.studies.ml_bs_study` (synthetic, fixed seeds,
float64 on the CPU; the numbers reproduce on the same machine and library versions, and may
differ in the last digits on another CPU). A network with 3 hidden layers of
64 learns the call price per unit spot $c(m, T, \sigma)$, $m = K/S$, from
20,000 exact prices on $m \in [0.7, 1.3]$, $T \in [0.1, 2]$, $\sigma \in [0.1, 0.5]$
(rate 3%). Greeks come from autodiff of the network:

$$ \Delta = c - m\,\partial_m c, \qquad \Gamma S = m^2\,\partial_m^2 c, \qquad
\mathcal{V} = \partial_\sigma c. $$

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/ml_black_scholes-dark.png"><img src="reports/figures/ml_black_scholes.png" alt="Black-Scholes surrogate" width="100%"></picture>

| network | price error, mean (bp of spot) | max | delta error, mean | gamma error, mean | vega error, mean |
|---|---|---|---|---|---|
| softplus | 2.49 | 40.06 | 4.1e-03 | 7.8e-02 | 4.9e-03 |
| relu | 2.87 | 33.92 | 2.0e-02 | 1.2e+00 | 2.0e-02 |

- Inside the training box the softplus network prices to 2.49 bp
  of spot on average. The ReLU network prices about as well, but its gamma error is
  15 times larger: a ReLU network is piecewise linear, so its gamma is zero
  almost everywhere. Price accuracy says little about Greek accuracy.
- Outside the box the network has nothing to go on. Along each input the softplus network's
  worst error inside the box is 4.33 bp (moneyness), 18.95 bp (expiry), 4.12 bp (vol);
  outside it is 124.81 bp (moneyness), 145.24 bp (expiry), 51.26 bp (vol).

| network | training box | price rises with strike (%) | not convex (%) | below intrinsic (%) | above spot (%) |
|---|---|---|---|---|---|
| softplus | inside | 0.7 | 1.6 | 2.3 | 0.0 |
| softplus | outside | 1.0 | 11.5 | 16.9 | 0.0 |
| relu | inside | 0.5 | 0.0 | 1.6 | 0.0 |
| relu | outside | 0.3 | 0.0 | 17.1 | 0.0 |

- No-arbitrage is not built in. Inside the box (softplus) the breaks sit where the true shape
  is nearly flat, so a few bp of error decide the sign: prices below intrinsic at a median
  moneyness of 0.83, where the exact time value is only
  0.71 bp against a median shortfall of
  3.19 bp; non-convex prices deep in the money (median
  0.73); prices rising with the strike deep out of the money (median
  1.24). The ReLU network never shows a negative second derivative
  only because its second derivative is zero everywhere: it passes the convexity check
  without learning any convexity.
- The shares are of 20,000 random points inside the training box and of the points of a wider
  box ($m \in [0.4, 1.8]$, $T \in [0.02, 4]$, $\sigma \in [0.03, 0.9]$) that fall outside it.
<!-- ML_BLACK_SCHOLES:END -->

### Differential ML: learning from paths and their derivatives

<!-- ML_DIFFERENTIAL:START -->
Generated by `uv run python -m quant_pricing.studies.ml_diff_study` (synthetic, fixed seeds;
same reproducibility note as above). The network never sees a price: each sample is one
simulated path from a random spot in [0.5, 1.6] and vol in
[0.1, 0.5] (strike 1, one year, rate 3%), labelled with its discounted
payoff. Least squares then learns the conditional mean, which is the price. Differential
training (Huge and Savine 2020) adds each path's derivatives to the inputs, which are also
unbiased (their means are delta and vega, checked in the tests):

$$ \frac{\partial\,\text{payoff}}{\partial S_0} = e^{-rT}\,1_{S_T > K}\,
\frac{S_T}{S_0}, \qquad
\frac{\partial\,\text{payoff}}{\partial \sigma} = e^{-rT}\,1_{S_T > K}\,S_T
\left(\sqrt{T} Z - \sigma T\right). $$

Same network (3 hidden layers of 64, softplus), same 3,000 steps; mean
absolute errors on 2,000 test points, averaged over 3 seeds:

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/ml_differential-dark.png"><img src="reports/figures/ml_differential.png" alt="Differential ML" width="100%"></picture>

| samples | price (payoffs only) | delta | vega | price (with derivatives) | delta | vega |
|---|---|---|---|---|---|---|
| 256 | 0.0938 | 1.4457 | 4.3771 | 0.0234 | 0.2086 | 0.5198 |
| 1,024 | 0.0475 | 0.6092 | 2.1534 | 0.0124 | 0.0696 | 0.1568 |
| 4,096 | 0.0101 | 0.0515 | 0.1070 | 0.0068 | 0.0250 | 0.0571 |
| 16,384 | 0.0061 | 0.0469 | 0.0797 | 0.0030 | 0.0186 | 0.0396 |

- With the derivatives, errors are 1.5 to 4.0 times smaller on price, 2.1 to 8.8 on
  delta and 1.9 to 13.7 on vega across these sizes.
- 256 samples with derivatives match the delta error of about 1,868 samples without them, and the
  vega error of about 1,974 samples without them. Each derivative is a second label from the same path, so
  the network learns the slope of the price directly instead of inferring it from noisy levels.
- Part of the small-sample gap is overfitting: with 256 samples, the same
  3,000 steps and no regularisation, the payoffs-only network's mean delta error is
  1.45, against delta's whole range of 0 to 1; it fits the noise. The
  derivatives act as a regulariser. A payoffs-only network with weight decay or early stopping
  might close part of the gap; that is not tested here. At 16,384 samples,
  64 times more data, the derivatives still cut the delta error
  2.5 times.
<!-- ML_DIFFERENTIAL:END -->

### A Heston surrogate: the whole surface in one forward pass

<!-- ML_HESTON:START -->
Generated by `uv run python -m quant_pricing.studies.ml_heston_study` (synthetic, fixed seeds;
same reproducibility note as above). Following Horvath, Muguruza and Tomas (2021), a network
(4 hidden layers of 128) maps the five Heston parameters to Black-76
implied vols on a grid of 8 expiries (1 month to 2 years) x 11 strikes
($k = 0.5\,x\sqrt{T}$, $x \in [-2, 2]$), so one forward pass gives the whole surface.
Training data: 39,952 parameter sets drawn uniformly from the box (v0 0.05 to 0.8, kappa 0.5 to 20, theta 0.05 to 0.8, xi 0.3 to 6, rho -0.9 to 0.3), priced by
the C++ COS pricer; 48 more were dropped
(46 with a price that has no implied vol, 2 where COS
would have needed more than 65,536 terms).

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/ml_heston-dark.png"><img src="reports/figures/ml_heston.png" alt="Heston surrogate errors" width="100%"></picture>

| unseen parameter sets | surface RMSE (vol points) |
|---|---|
| median | 0.057 |
| 90th percentile | 0.130 |
| 99th percentile | 0.273 |
| worst | 0.690 |

- The largest mean error is at the 1-month expiry, strike +2.0
  (0.09 vol points). The worst surface has vol of vol 0.40, kappa
  1.3 and rho 0.29.
- By vol of vol: median error 0.063 vol points for xi below
  1.5, 0.060 for xi from 4.5 to
  6 (99th percentiles 0.306 and 0.266).
- Speed (this machine; timings vary from run to run): COS and the implied-vol inversion take
  4.07 ms per surface; the surrogate takes 0.049 ms one
  surface at a time and 3.3 microseconds per surface in a batch of
  3,993.
<!-- ML_HESTON:END -->

### Calibrating Heston through the surrogate

<!-- ML_CALIBRATION:START -->
Generated by `uv run python -m quant_pricing.studies.ml_calib_study`. The surrogate replaces
COS inside least squares; the fitted parameters are always priced again with COS, so the
errors below are real model errors, not the network's opinion of itself. Timings are from this
machine and vary from run to run; the errors do not.

<picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/ml_calibration-dark.png"><img src="reports/figures/ml_calibration.png" alt="Surrogate calibration" width="100%"></picture>

On 200 unseen parameter sets, calibrated to their exact COS surfaces (20 for the
direct calibration, which is slower):

| calibration | surface error at the fit, median (vol pts) | worst | time, median |
|---|---|---|---|
| surrogate | 0.038 | 0.224 | 20 ms |
| direct COS (S3) | 8.3e-13 | 2.2e-11 | 0.76 s |

- The direct calibration is exact here because the target surfaces come from COS itself. The
  surrogate is about 38 times faster for a surface error of
  0.038 vol points at the median.
- Parameters are recovered closely, vol of vol worse when mean reversion is fast: its
  median error is 0.009 for kappa 0.5 to 5, 0.015 for kappa 5 to 10, 0.023 for kappa 10 to 15, 0.019 for kappa 15 to 20. Fast mean reversion pulls the variance back to theta before
  vol of vol can shape the smile, so the surface says less about it (left chart).

| parameter | median error | 90th percentile |
|---|---|---|
| v0 | 0.0008 | 0.0028 |
| kappa | 0.0555 | 0.2345 |
| theta | 0.0004 | 0.0020 |
| xi | 0.0162 | 0.0573 |
| rho | 0.0012 | 0.0074 |
<!-- ML_CALIBRATION:END -->

## Speed: pure Python, NumPy and C++

<!-- SPEED:START -->
Generated by `uv run python -m quant_pricing.studies.speed_study` on Apple M2 Pro
(Darwin 25.5.0), Python 3.12.16, NumPy 2.5.5, C++ built by clang 21.0.0 (clang-2100.1.1.101)
(Release), 2026-11-29, load average 6.4. Pure Python: one run.
Each figure is the fastest of 5 to 50 runs (more for fast jobs). Timings depend
on the machine and its load; the ratios are the point.

| job | pure Python | NumPy | C++ | C++ vs NumPy | C++ vs pure Python | same answer |
|---|---|---|---|---|---|---|
| 100,000 Black-Scholes prices | 28 ms | 1.76 ms | 2.76 ms | 0.6x | 10x | yes |
| Monte Carlo call, 1,000,000 paths | 285 ms | 18 ms | 21 ms | 0.8x | 13x | yes |
| American put, binomial tree, 2,000 steps | 266 ms | 25 ms | 0.85 ms | 29x | 313x | yes |
| American put, Crank-Nicolson, 800 x 800 | 177 ms | 29 ms | 5.58 ms | 5.1x | 32x | yes |
| Heston COS, 12 expiries x 60 strikes | not run | 14 ms | 3.79 ms | 3.8x |  | yes |
| American put, Longstaff-Schwartz, 100,000 paths x 50 dates | not run | 546 ms | 421 ms | 1.3x |  | yes |

Every implementation gives the same answer (deterministic jobs to 1e-8 or better, Monte Carlo
within its noise), so the comparison is between correct code.

- Black-Scholes prices: NumPy is faster (18 ns a price against 28 ns in C++). NumPy applies log and the normal CDF to the whole array in vectorised C; the C++ loop calls the C library's erfc twice per strike. Hoisting the forward, discount factor and validation out of the loop took the C++ batch from 5.1 ms to 2.9 ms (measured 2026-11-29, see the devlog).
- Monte Carlo: about even. Drawing 1,000,000 normals costs 10.8 ms in C++ (inverse CDF: a log and a square root each, chosen so every compiler gives the same numbers) against 5.2 ms for NumPy's ziggurat sampler. Longstaff-Schwartz draws 10,000,000 normals, about 26% of its C++ time at that rate, and its gain is 1.3x.
- Heston COS: 3.8x faster in C++, on the same algorithm (characteristic function once per expiry, then a sum over cosine terms for every strike) and the same number of terms, so both give the same prices to 1e-11. Pricing a surface like this is the inner step of a Heston calibration.
- The big C++ gains (binomial tree 29x, Crank-Nicolson 5.1x) come from loops NumPy cannot vectorise well: the tree's backward induction and the Crank-Nicolson time steps, each a sequence of small dependent steps.

C++ alone (Google Benchmark, `make cpp-bench`): time grows like N^1.96 for the tree (N steps) and N^2.01 for Crank-Nicolson (N x N grid), against N^2 in theory: 13.5 ms for 8,000 tree steps, 93 ms for a 3,200 x 3,200 grid.
<!-- SPEED:END -->

## Run

```bash
make install        # uv sync --all-groups (also compiles the C++ extension; needs a C++20 compiler)
make test           # also: make lint, make typecheck
make cpp-test       # C++ alone: cmake -B build/cpp && cmake --build build/cpp && ctest
make speed          # Google Benchmark, then pure Python vs NumPy vs C++ (writes the Speed table)
make hooks          # optional: run the pre-commit checks on every commit
make report         # regenerate the synthetic README results and charts
make rates          # Treasury par yields (no key) and the Bank of England SONIA curve: the Bank
                    # blocks scripted downloads, so save its yield-curve zip in data/raw/boe/ first
```

Everything except the rates, exposure and CVA studies runs on synthetic data with fixed
seeds. A test re-runs each synthetic study and checks it against the committed numbers; Linux and macOS agree to about 1e-13 in
prices, so every digit shown reproduces.

## Data sources and terms

Only public data are used, and never committed: studies download them into `data/`
(git-ignored). Every other result in this README comes from synthetic data with fixed seeds.

| Source | Used for | Terms |
|---|---|---|
| U.S. Department of the Treasury, daily par yield curve rates | Treasury curve, rates risk | U.S. government work, public domain |
| Bank of England, UK OIS (SONIA) yield curves | SONIA curve, swaps, Hull-White, exposure, CVA | Open Government Licence v3.0 (statement below) |
| EIOPA, risk-free interest rate term structures (Swiss franc, 31 May 2019) | a Smith-Wilson reference test (65 published rates in `tests/test_rates_references.py`) | Reproduced with acknowledgement of the source, as EIOPA's reuse policy allows |

SONIA data and the Bank of England yield curves are licensed under the Open Government Licence
v3.0 and copyright the Governor and Company of the Bank of England. The trade marks "Bank of
England" and "SONIA" are registered trade marks of the Bank of England.

## Licence

The code is released under the [MIT licence](LICENSE). The licence covers the code only. Market
data keep their own terms, listed in [Data sources and terms](#data-sources-and-terms) above.

## Documentation

- [Write-up: S1 and S2](docs/projects/s1-s2/PROJECT.md)
- [Write-up: S6, the C++ core](docs/projects/s6/PROJECT.md)
- [Write-up: S3, volatility surfaces](docs/projects/s3/PROJECT.md)
- [Write-up: S4, rates](docs/projects/s4/PROJECT.md)
- [Design index and key decisions](docs/design/README.md)
- [Conventions](docs/design/conventions.md)
- [Decision records](docs/decisions/)
- [Learning notes](docs/learning/)
- [Development log](docs/devlog/)
