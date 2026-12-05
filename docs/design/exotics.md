# Exotics (S5)

## Barrier options (`exotics/barrier.py`)

- `BarrierOption`: call or put, strike, expiry, barrier, up or down, in or out; no rebate.
  Past the barrier at the start: a knock-out is worth 0, a knock-in the vanilla.
- `closed_form`: Reiner-Rubinstein (continuous monitoring), Haug's A, B, C, D terms.
- `discrete_bgk`: Broadie-Glasserman-Kou, barrier moved away by exp(0.5826 sigma sqrt(dt)).
- `monte_carlo`: exact GBM paths in batches; `continuous=False` checks the grid dates only,
  `continuous=True` multiplies by the Brownian-bridge survival probability. Knock-ins are
  vanilla minus knock-out on the same paths.
- `pde`: Crank-Nicolson in ln S on a grid from the barrier node outwards.
- Checks: QuantLib (1e-12), in-out parity, limits (breached, far barrier, many dates), PDE
  convergence, Monte Carlo within standard errors. ADR-0021.

## Asian options (`exotics/asian.py`)

- `AsianOption`: call or put on the average of the spot at given fixing times (last at or
  before expiry); `equally_spaced` builds n equal fixings.
- `geometric_price` (exact, Kemna-Vorst discrete form), `geometric_continuous_price` (limit).
- `levy_price`: lognormal fit to the arithmetic average's first two moments (equal to
  QuantLib's Turnbull-Wakeman engine).
- `monte_carlo`: exact simulation at the fixing dates in batches; arithmetic payoff with and
  without the geometric control variate (coefficient = regression slope on the same paths);
  returns both estimates and the variance ratio.
- Checks: QuantLib geometric engines and Turnbull-Wakeman (1e-12), QuantLib's Monte Carlo
  arithmetic engine (within errors), one fixing = vanilla, many fixings -> continuous,
  geometric < arithmetic < vanilla. ADR-0022.

## Autocallable (`exotics/autocallable.py`)

- `Autocallable`: observation times, autocall, coupon and knock-in barriers (fractions of the
  reference level), memory coupons; the knock-in is checked at maturity only.
- `cashflows(note, perf)`: per path, redemption and number of coupons paid, when the note
  ended and whether it knocked in; price = a + c b, fair coupon = (1 - a)/b.
- Paths: `bs_performance` (exact), `heston_mc.log_forward_paths` (QE at the observation
  dates), `local_vol.log_moneyness_paths` (Euler in log space on a total-variance surface).
  The underlying is S(t) = F(0, t) Z(t), rates zero (options on the forward). The study's market
  is a known synthetic SSVI surface; Heston is calibrated to it by COS.
- `static_price`: a one-date note from digitals and puts; each path simulator must match it
  from its own vanilla prices (Black-Scholes closed form, Heston COS, the SSVI surface).
- `bs_deltas`: bump and reprice with common random numbers, likelihood ratio, and pathwise
  (biased: it cannot see the jumps at the barriers). ADR-0023.
