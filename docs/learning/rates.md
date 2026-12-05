# Rates: what to be able to rebuild

## Conventions
- Day counts (ISDA 2006): ACT/365F for GBP OIS, ACT/360 for USD money markets, ACT/ACT ICMA for
  bonds (days / (frequency x days in the coupon period), so a regular coupon is c / f).
  30/360 has two common variants (bond basis and Eurobond); QuantLib's `Thirty360.ISDA` is a
  third.
- Business days: modified following = following unless that crosses a month end, then
  preceding. Schedules roll backward from maturity, so any short period is the first.
- Holidays are rules plus exceptions (UK jubilees, the 2022 state funeral). The US Federal
  Reserve does not move a Saturday holiday, and Martin Luther King Day dates from 1986, not
  1998 (that is the NYSE). Check every day against an independent calendar, not a few dates.
- Small defaults matter: QuantLib's OIS helper pays on following and uses an end-of-month
  rule unless told otherwise; matching those moved the curve from 2.4e-8 to 5e-14 apart.

## Curves and bootstrapping
- Unknowns: one discount factor per quote, at the quote's last payment date.
- OIS: compounding the overnight rate and discounting on the same curve telescopes, so the
  floating leg is D(s) - D(e) and the par rate is (D(s) - D(e)) / annuity.
- Par bond: sum c/f D(t_i) + D(T) = 1.
- Bootstrap: solve pillar by pillar; local interpolations are exact in one sweep, global ones
  (spline, monotone convex) need repeated sweeps because later pillars move earlier intervals.
- Every interpolation reprices the quotes. They differ between pillars:
  - log-linear DF: flat forwards, jumps at pillars, fully local;
  - linear zero: saw-tooth forwards, local;
  - cubic spline on zero: smooth, but one quote moves the whole curve and forwards can go
    negative;
  - monotone convex (Hagan and West): continuous forwards, positive if the discrete forwards
    are, nearly local.
- Long end: flat forward, or Smith-Wilson, which fits every pillar exactly and pulls the
  forward to an ultimate forward rate at speed alpha (EIOPA; the fit depends on which
  pillars it goes through).

## Checks that convinced me
- QuantLib: day counts, calendars (every day 1990 to 2040), curves (1e-13), bootstraps
  (5e-14 OIS, 9e-15 Treasuries), swaps (1e-12 per unit notional), swaptions (Black and
  Bachelier 1e-10; Hull-White Jamshidian 1e-7).
- EIOPA's Swiss franc curve: Smith-Wilson tail within 0.09 bp (printed to 0.1 bp).
- tf-quant-finance: monotone convex to every digit printed.
- Bank of England round trip: price swaps on the Bank's curve, bootstrap, compare between the
  pillars. Monotone convex stays within 0.48 bp of the Bank's zeros over 20 days; log-linear
  2.6 bp. To interpolate the truth itself, use the Bank's forwards as the slopes of z t (a
  natural spline on z alone missed by 1 bp in the first months).

## Risk
- Bump the market quotes 1 bp and rebuild, not the zero curve: then each delta is a position in
  a quoted instrument, a hedge ratio.
- Known answer: an at-market swap that is also a quote has risk N x annuity on its own quote
  and zero on all others, whatever the interpolation.
- Key-rate deltas add up to the parallel DV01 to first order.
- A forward swap rate moves more than 1 bp for a 1 bp parallel move in par rates (1.04 bp for
  10Y into 10Y): it is a difference of two long rates weighted by annuities.
- Monotone convex is only piecewise smooth in its quotes: each interval uses one of four
  formulas, picked by the signs and ratio of g0 and g1, and a 1 bp move can switch it. Its 1 bp
  deltas then depend on the bump's direction (29% of the DV01 apart on a 13Y SONIA swap) and do
  not add up (9%). Check one-sided deltas before hedging with them.
- The quotes do not pin down instruments between pillars: a 13-year Treasury STRIP's zero rate
  spans 7.9 bp across the four methods.

## Caps, floors and swaptions
- SONIA caplet: pays tau max(R - K, 0) at e on the compounded rate R, known only at e. Forward
  F = (D(s)/D(e) - 1)/tau. The rate fixes through the period, so with constant vol the variance
  runs to t_s + tau/3 (Lyashenko and Mercurio). A caplet starting today still has value.
- Cap - floor = payer swap on the same schedule, exactly.
- Swaption = annuity x Black or Bachelier on the forward swap rate; payer - receiver = forward
  swap.
- Black vs Bachelier: a flat normal vol is a falling Black smile, about sigma_n / sqrt(F K).
  At the money: F (2 N(sigma sqrt(T)/2) - 1) = sigma_n sqrt(T / 2 pi).

## Hull-White
- dr = (theta(t) - a r) dt + sigma dW. Write r = x + alpha(t): x is a zero-mean OU process
  and alpha absorbs the curve, so P(t, T | x) needs only today's discount factors.
- Bond options: Black-like closed form with sigma_p = sigma B(t, T) sqrt((1 - e^{-2at}) / 2a).
- Swaptions: Jamshidian. Bond prices fall in x, so find x* where the coupon bond is worth 1;
  the swaption is a sum of bond options struck at P(T0, T_i | x*).
- Tree (Hull-White 1994): trinomial in x, dx = sqrt(3 V), branching inwards at
  j_max = 0.184 / (a dt), alpha fitted step by step so the curve is repriced exactly. First
  order; with the strike between nodes the error wobbles in size and sign as the grid
  refines, so judge convergence with the strike on a node.
- Monte Carlo: x(T) and its integral are jointly Gaussian; sample them exactly. Give each
  check its own seed, or the checks are one correlated draw.
- One factor cannot fit a whole surface: fitted to flat 90 bp co-terminal swaptions it gives
  83 to 96 bp elsewhere.
