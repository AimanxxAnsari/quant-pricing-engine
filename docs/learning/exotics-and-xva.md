# Exotics and counterparty risk: what to be able to rebuild

## Barrier options
- A knock-out pays the vanilla payoff only if the spot never touches the barrier H; a knock-in
  only if it does. Same paths, so knock-in + knock-out = vanilla (in-out parity). Knock-ins
  are priced as vanilla minus knock-out.
- Continuous monitoring has closed forms (Reiner and Rubinstein, written with Haug's A, B, C, D
  terms). They come from the reflection principle: the density of paths that touched H is the
  density of paths started at the mirror image of the spot.
- Real barriers are checked on dates. Checked every dt, the price is close to the continuous
  one with the barrier moved away from the spot: H e^{+-beta sigma sqrt(dt)}, beta =
  -zeta(1/2)/sqrt(2 pi) = 0.5826 (Broadie, Glasserman and Kou). It is an asymptotic result
  (many dates): the error falls like 1/sqrt(m), and with 12 dates a year it overprices an
  up-and-out call at every barrier tried (82% at 0.5 sigma sqrt(dt) from the spot).
- Treating a discrete barrier as continuous undervalues a knock-out (up to 58% with 4 dates a
  year here): between dates the path can cross and come back unseen.
- Monte Carlo of a continuous barrier without bias: simulate on a grid and multiply by the
  Brownian bridge's probability of not touching H between each pair of points,
  1 - exp(-2 ln(H/S_i) ln(H/S_{i+1}) / (sigma^2 dt)).
- PDE: Crank-Nicolson in ln S with the barrier as a grid edge (value 0 there for a
  knock-out). The grid starts at the barrier so the barrier is a node.

## Asian options
- The geometric average of lognormals is lognormal, so a geometric Asian has an exact Black
  price (Kemna and Vorst): ln G is normal with mean ln S + (r - q - sigma^2/2) t-bar and
  variance (sigma^2/n^2) sum_{i,j} min(t_i, t_j).
- The arithmetic average has no closed form. Two ways in:
  - Levy (Turnbull-Wakeman): match the first two moments with a lognormal. Good at low vol;
    here it misses by up to 2.9% (80% vol), and out of the money the error changes sign.
  - Monte Carlo with the geometric option as a control variate: Y - beta (G - E[G]), beta the
    regression slope on the same paths. The two payoffs move together, so the variance falls
    137 to 3,215 times here; least far out of the money and at high vol, where one pays and
    the other does not.
- Order check: geometric <= arithmetic <= vanilla (for a call on the same dates).

## Autocallables
- Phoenix note: on each observation date, if the spot is at or above the autocall level the
  note repays 100% plus coupon and ends; a coupon is paid when above the coupon barrier, with
  memory (missed coupons paid later). At maturity, below the knock-in level, the holder takes
  the loss (a short down-and-in put).
- Price is linear in the coupon c: V = a + c b, with a the value of the redemption and b the
  value of one unit of coupons. Fair coupon (V = 1): c = (1 - a)/b. One simulation gives the
  whole curve.
- The model matters because the payoff depends on the path and on the smile's skew: fitted to
  the same market, the three models give different fair coupons. A model that calls the note
  early more often pays fewer coupons, so each must be larger.
- Check each path simulator before trusting it: a one-date note is a static portfolio of
  digitals and puts, so its Monte Carlo price must equal the same model's vanilla prices.
- Delta: bump and reprice with the same random numbers (common random numbers), or the
  likelihood ratio method. Pathwise deltas are biased here: the payoff jumps
  at the barriers and the pathwise derivative of a jump is zero almost everywhere.

## Exposure
- Exposure E(t) = max(V(t), 0): what is lost if the counterparty defaults at t. EE is its mean,
  ENE the mean of max(-V, 0), PFE a high quantile of V (97.5% here).
- A swap's EE is a hump (rates spread out, then fewer payments remain) with a saw-tooth (it
  falls after each payment).
- Simulate Hull-White x(t) and its integral exactly; then every bond price P(t, T | x) and the
  swap's value are closed form on each path, so no nested simulation.
- Known answer: at a reset date, max(V, 0) of a payer swap is a payer swaption's payoff on the
  rest of the swap, so discounted EE = the Jamshidian swaption price. Here Monte Carlo is
  within 1.1 standard errors at all nine resets.
- Discount by the path's own bank account D(0, t), not by P(0, t). EE and discounted EE are
  different numbers; CVA needs the discounted one.
- Netting: add values first, then take the positive part. max(a + b, 0) <= max(a, 0) +
  max(b, 0), so netting never raises exposure. It helps when trades offset (a receiver against
  payers) and not when they move together.

## CVA
- CVA = (1 - R) E[sum_i D(0, t_i) E(t_i) (Q(t_{i-1}) - Q(t_i))], with Q the survival
  probability. With default independent of rates the expectation splits per bucket.
- Credit triangle: a CDS spread s and recovery R give a flat hazard lambda = s/(1 - R).
- Running spread: CVA divided by the swap's annuity (3.1 bp a year on the 10-year payer here
  with a 100 bp CDS).
- Semi-analytic check: put the exact swaption values into the same sum. Monte Carlo 20,786 vs
  20,787.

## Collateral
- Variation margin, two-way, threshold H: the collateral held is called on the value one
  margin period of risk (delta) earlier, the last time the counterparty paid:
  C(t) = (V(t - delta) - H)^+ - (-V(t - delta) - H)^+, and E(t) = (V(t) - C(t))^+.
- Zero threshold and delta = 0 removes all exposure; what is left with delta > 0 is the value
  move over the margin period (10% of uncollateralised CVA here with two weeks).
- The classical model ignores payments inside the margin period, which gives spikes in the
  profile just after each payment (collateral still reflects the coupon just paid). The
  advanced model (Andersen, Pykhtin and Sokol) tracks those flows.
- Two-way margin: collateral we posted is also at risk if they default, so CVA need not fall
  steadily as the threshold falls.
- Simulation detail: every t - delta must be on the grid; measure exposure only at the
  exposure dates, not at the lag points.

## Checks that convinced me
- QuantLib: barrier closed forms (1e-12), geometric Asians and Turnbull-Wakeman (1e-12), its
  arithmetic Monte Carlo engine within errors.
- Three methods agreeing: barrier closed form, Crank-Nicolson (3e-5) and bridge Monte Carlo
  (1.3 se).
- Static replication of a one-date autocallable under each model.
- Discounted EE = Jamshidian swaptions at every reset; CVA on resets = the semi-analytic CVA.
- Limits: no collateral agreement = plain CVA; huge threshold = plain; zero threshold and no
  margin period = zero exposure.
