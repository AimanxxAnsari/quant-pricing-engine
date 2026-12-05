# Volatility surfaces: what to be able to rebuild

## From quotes to implied vols
- Use out-of-the-money quotes: in-the-money prices are mostly intrinsic value, and their vol
  carries few digits.
- Implied vol for a whole chain: Newton on log price with a bisection bracket. Far from the
  money the price changes by orders of magnitude with vol, and Newton on the price crawls.
- Put-call parity gives the forward from quotes: in coins, c - p = (F - K)/F.

## Static arbitrage
- Butterfly: the density must be non-negative, i.e. call prices convex in strike.
- Calendar: total variance w = sigma^2 T must not fall with T at fixed log-moneyness
  (for zero rates and dividends, i.e. at fixed k = ln(K/F)).
- A calendar spread needs the same strike on both expiries, so the tradable check is over the
  strikes both quote.

## SVI
- w(k) = a + b(rho(k - m) + sqrt((k - m)^2 + s^2)). a: level; b: wing steepness; rho: skew;
  m: shift; s: ATM curvature.
- Wings are straight lines of slope b(1 -/+ rho); Lee: both <= 2.
- g(k) = (1 - k w'/2w)^2 - w'^2/4 (1/w + 1/4) + w''/2 >= 0 is the exact butterfly condition
  (Gatheral and Jacquier 2014). Vogt's example: a smooth smile with g < 0 near k = 0.65 to 1.24.
- Quasi-explicit fitting: for fixed (m, s) the model is linear in (a, b s, rho b s).
- Market result: plain SVI is within a fraction of a vol point but has butterfly arbitrage on
  some expiries; imposing g >= 0 costs at most about 0.1 vol points.

## SSVI
- w(k, theta) = theta/2 (1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2)), theta = ATM total
  variance. Power law phi = eta / (theta^gamma (1 + theta)^(1 - gamma)).
- Arbitrage free if theta is non-decreasing, 0 < gamma <= 1/2 and eta (1 + |rho|) <= 2.
- Trade-off: no arbitrage anywhere, but one rho and one curvature for all expiries. On crypto it
  misses short expiries by several vol points.

## Questions to be ready for
- Why fit total variance rather than vol? (Calendar condition and SVI are natural in w; wings
  are linear in w.)
- What does a negative g mean in trading terms? (A butterfly with negative price.)
- Why does SSVI fit short expiries worse? (Shared rho and curvature function.)
- How would you extrapolate beyond the last quote without arbitrage? (Lee's bound on the slope;
  SSVI wings; keep the slope at most 2.)

## Heston
- dF/F = sqrt(v) dW1, dv = kappa(theta - v)dt + xi sqrt(v) dW2, corr rho. rho < 0 gives the
  equity-style skew; xi gives curvature (smile); kappa and xi trade off against each other.
- Feller 2 kappa theta >= xi^2: variance stays positive. Market fits usually break it.
- Characteristic function in closed form; affine in v0. Little Heston trap: the original
  formula's complex log crosses a branch cut for long expiries (5 years: 22.44 against 15.24).
- COS: expand the density in cosines on [a, b]; payoff coefficients in closed form; exponential
  convergence. Two knobs: the range (use c2 and c4) and N (enough that phi has decayed).
- Lewis integral: one integral per price, no damping parameter; good as a check.
- Monte Carlo: Euler can make v negative; full truncation is biased at coarse steps. QE matches
  the first two conditional moments of v and is nearly unbiased with few steps.
- Calibration in vol space via vega-scaled price residuals. Check it on synthetic data first.
- On crypto, Heston cannot fit days-to-expiry smiles: xi goes to its bound. Jumps (Bates) or
  SVI at the short end are the usual answers.

## Questions to be ready for
- Why price puts with COS and get calls by parity? (Bounded payoff, less range sensitivity.)
- What happens to COS if the range is too narrow? Too few terms? (Truncation error; aliasing /
  slow decay error. We saw both.)
- Why does a small xi break the textbook formula? ((beta - d) / xi^2 cancels.)
- What does xi at its bound tell you? (The model needs more curvature than it can give.)

## SABR
- dF = a F^beta dW1, da = nu a dW2. alpha: level; beta: backbone (how ATM vol moves with F);
  rho: skew; nu: curvature. Fit with beta fixed.
- Hagan's formula is an expansion in T (really in nu^2 T): good for short expiries, off by
  several vol points once nu^2 T is near 2.
- Obloj fixes the leading term for beta < 1 (exact short-time limit); identical at beta = 1.
- Both can give negative densities at low strikes for long expiries: an arbitrage in the
  formula, not the model. Fixes: arbitrage-free SABR PDE (Hagan et al. 2014), or a different
  wing extrapolation.

## Questions to be ready for
- What does beta control, and why fix it? (Backbone; beta and rho both tilt the smile.)
- Why does SABR produce negative densities? (Asymptotic formula used outside its range.)
- When would you prefer SABR over SVI? (Dynamics: a model for how the smile moves with F,
  hedging; rates markets by convention.)

## Local vol
- Dupire: the unique diffusion dS/S = sigma(S, t) dW that reprices every European. In total
  variance: sigma_loc^2 = w_T / g, so it exists only where the surface has no static arbitrage.
- Rule of two: near the money and for short expiries, local skew is about twice implied skew.
- Forward Dupire PDE: one solve in (strike, expiry) prices the whole surface; use it to check
  that local vol gives the surface back.
- Interpolating slices in T matters: linear in total variance at fixed k is safe only if slices
  never cross.

## Questions to be ready for
- Why does local vol need an arbitrage-free surface? (Numerator and denominator are the
  calendar and butterfly conditions.)
- What is wrong with local vol as a model of dynamics? (Forward smiles flatten; the smile moves
  the wrong way with spot: hence stochastic and local-stochastic vol.)

## 30-day variance-swap indices
- Variance swap: fair variance = 2/T times the integral of OTM option prices over K^2. A
  static portfolio of options replicates the log contract.
- A published 30-day index is that sum over listed strikes for two expiries, interpolated to
  30 days in total variance. Truncation at the last strike biases it down.
- Variance-swap vol sits above ATM vol when the smile has skew and curvature.

## Questions to be ready for
- Why 1/K^2 weights? (They make the portfolio's value independent of spot, i.e. a pure bet on
  variance.)
- Why does the index use two expiries? (Constant 30-day maturity.)
- What biases a vol index computed from few strikes? (Truncation: missing wing variance.)
