# Rates (S4)

Status: conventions (step 4.1) and curves with bootstrapping (4.2) built. Market data, swaps
and risk, caps, floors, swaptions and Hull-White follow; this doc grows with each step.
Conventions: [conventions.md](conventions.md#rates-track-s4).

## Discount curves (`rates/curve.py`)

Pillar times $t_i$ (ACT/365F years from the curve date) and discount factors $D_i$;
$D(t) = e^{-z(t)t}$, forwards $f(t) = -\partial_t \ln D$.

| Interpolation | Between pillars | Forward | Locality |
|---|---|---|---|
| log-linear discount | $\ln D$ linear | flat, jumps at pillars | local |
| linear zero | $z$ linear | saw-tooth, jumps | local |
| cubic zero | natural spline on $z$ | smooth, can go negative | global |
| monotone convex | Hagan and West (2006) | continuous; positive if the discrete forwards are | nearly local |

Monotone convex: discrete forwards $f^d_i = -\ln(D_i/D_{i-1})/(t_i - t_{i-1})$; node forwards as
weighted averages of neighbours, ends from $f_0 = f^d_1 - \tfrac12(f_1 - f^d_1)$, clamped to
$[0, 2\min(f^d)]$ when all $f^d > 0$; on each interval $f = f^d_i + g(x)$ with $g$ one of four
quadratic shapes, $\int_0^1 g = 0$, so every pillar is repriced exactly. $\ln D$ uses the
closed-form integral of $g$. When exactly one of $g(0), g(1)$ is zero (to 1e-12), region (i)'s
quadratic replaces the degenerate regions (iii) and (iv), which would otherwise jump.

Extrapolation beyond the last pillar: flat forward (the last forward, computed in closed form
for each interpolation) or Smith-Wilson: $P(t) = e^{-\omega t} + \sum_j \zeta_j W(t, u_j)$,
$\omega = \ln(1 + \text{UFR})$, $W(t,u) = e^{-\omega(t+u)}(\alpha\min - e^{-\alpha\max}\sinh(\alpha\min))$,
$\zeta$ solved so $P(u_j) = D_j$ at every pillar.

## Instruments (`rates/instruments.py`)

- Deposit: $D(s) - (1 + r\tau)D(e) = 0$.
- OIS (SONIA, SOFR): fixed leg $r\sum\tau_i D(p_i)$ against compounded overnight, which
  telescopes to $D(s) - D(e)$ (single curve, payment lag 0); annual fixed periods, a single
  period below a year; modified following; end-of-month rule optional (off by default).
- Par bond (US Treasury par curve): semi-annual coupons on ACT/ACT ICMA (unadjusted accrual,
  payment following), priced at par; six months or less as one payment with ACT/365F accrual.

## Bootstrap (`rates/bootstrap.py`)

One pillar per instrument at its last payment date. Sweeps: for each pillar in order, Brent on
its discount factor in $[10^{-4}, 2]$ with the others held; repeat until nothing moves by more
than 1e-14. Pure: new curve objects only.

Checks: every instrument reprices to 1e-14 for all four interpolations; the SONIA OIS curve
and the US Treasury par curve equal QuantLib's (log-linear, same conventions) to 1e-12 (seen:
5e-14 and 9e-15). To match QuantLib's `OISRateHelper`: telescopic value dates on, payment
convention modified following and end-of-month off (its defaults differ).

## Market data (`rates/market_data.py`)

- US Treasury par yields: the Treasury's daily CSV (free, no key), cached in
  `data/raw/treasury/`. Yields are bond-equivalent, so each tenor becomes a par bond
  (semi-annual coupons). The curve date is the quote date (settlement T+0, a simplification).
- Bank of England SONIA curve: the Bank's fitted spot and forward rates (continuously
  compounded) from its yield-curve zip. The site answers scripted downloads with HTTP 403, so
  the zip is saved by hand into `data/raw/boe/`; the loader reads the zip or its unzipped
  folder, joins the short-end sheet (monthly to 5 years) and the long sheet (half-yearly to 25),
  which agree to 1e-6 bp on their overlap, and skips incomplete days.
- Neither is committed (ADR-0002); studies state the date their data runs to.

## Checks against outside numbers

- Smith-Wilson: EIOPA's Swiss franc curve of 31 May 2019 (UFR 2.9%, alpha 0.128562), fitted
  through its liquid maturities, gives back the published 26 to 65 year rates within 0.09 bp
  (printed to 0.1 bp).
- Monotone convex: tf-quant-finance's Hagan-West test cases, to every digit printed.
- Bank of England round trip (`studies/rates_boe_study.py`): price 20 SONIA swaps on the Bank's
  curve, bootstrap them, compare with the Bank's grid. The truth between grid points is a cubic
  Hermite spline on $z t$ with the Bank's forwards as slopes; a natural spline on $z$ alone
  missed by 1 bp in the first months (rejected).

## Swaps and risk (`rates/risk.py`)

- `SwapPosition`: an `OisSwap` with a notional, payer or receiver; PV = N (D(s) - D(e) - K A),
  forward starts allowed. Equal to QuantLib's `MakeOIS` PV and fair rate to 1e-12 per unit
  notional.
- `CurveBuilder` keeps the quotes and the method, so risk can rebuild the curve. Key-rate
  deltas: each quote 1 bp up and down, curve rebuilt (warm start), central difference; parallel
  DV01: all quotes together. Signs: PV change for a rise. ADR-0018.
- Known answers in tests: an on-market curve swap has risk N A on its own quote and zero on the
  others (any method); key-rate deltas sum to the DV01 with a small bump.
- Monotone convex risk has kinks: a 1 bp move can switch an interval to another of Hagan and
  West's regions, so up and down deltas differ. `risk_reports` returns both sides; the risk
  study reports the gap.

## Caps, floors and swaptions (`rates/options.py`)

- Caplet on the compounded overnight rate over [s, e], paid at e: forward
  F = (D(s)/D(e) - 1)/tau, value N tau D(e) x Black or Bachelier with variance time
  t_s + tau/3 (in arrears; ADR-0019). Periods already started raise (they need fixings).
- Cap and floor: caplets on an `OisSwap` schedule; cap - floor = payer swap exactly.
- Swaption: N A x Black or Bachelier on the forward swap rate; payer - receiver = forward swap.
  Equal to QuantLib's `BlackSwaptionEngine` and `BachelierSwaptionEngine` to 1e-10.
- Flat implied vols for caps and swaptions by Brent; `atm_normal_from_black` converts at the
  money exactly.

## Hull-White one-factor (`rates/hull_white.py`)

- r = x + alpha(t), dx = -a x dt + sigma dW; alpha reprices the curve, so bond prices
  P(t, T | x) need only the curve's discount factors. theta(t) is available (numerical slope of
  the forward) but nothing prices with it.
- Bond options in closed form; swaptions by Jamshidian (equal to QuantLib's engine to 1e-7).
- Trinomial tree (Hull and White 1994) on x with alpha fitted by forward induction: reprices
  the curve exactly; first order in the step (see ADR-0020 on the strike-position wobble).
- Monte Carlo by exact sampling of x(T) and its integral; antithetic pairs; checks the
  martingale property and Jamshidian prices.
- `calibrate` fits (a, sigma) to swaptions given as normal vols. ADR-0020.
