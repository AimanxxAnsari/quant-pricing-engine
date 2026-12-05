# S5: exotic options and counterparty risk

## Question
Can I price path-dependent options (barriers, Asians and an autocallable) by methods that
check each other, show how much the choice of model moves a structured product's price on one
real market, and build the exposure and CVA of a swap book with netting and collateral, with
each number tied to an exact answer?

## Why it matters
Exotics are where models disagree: a barrier depends on how often it is checked, an Asian has
no closed form, and an autocallable's coupon depends on the path and the skew. Counterparty
risk adds a simulation of a whole portfolio over its life. Both come up in bank strats and
structuring interviews: the monitoring bias, control variates, why local vol and stochastic
vol price an autocallable differently, EE and PFE, netting, CVA and margin.

## Method
- Barriers (ADR-0021): Reiner-Rubinstein closed forms, Broadie-Glasserman-Kou's shift for
  discrete monitoring, Crank-Nicolson PDE, Monte Carlo on the grid with and without the
  Brownian-bridge survival weight.
- Asians (ADR-0022): Kemna-Vorst geometric closed form, Levy's lognormal fit, Monte Carlo with
  the geometric option as a control variate.
- Autocallable (ADR-0023): a 9-month Phoenix note with memory coupons and a European
  knock-in put, under Black-Scholes, Heston and local vol fitted to one synthetic SSVI
  surface. Price = a + c b, so one simulation gives the fair coupon. Deltas by bump,
  likelihood ratio and pathwise.
- Exposure (ADR-0024): Hull-White x and its integral sampled exactly on the S4 SONIA curve;
  each swap revalued in closed form on every path; EE, ENE, PFE, netting.
- CVA (ADR-0025): flat hazard from a CDS spread (credit triangle), default independent of
  rates; two-way variation margin with a threshold and a margin period of risk (classical
  model).
- References: QuantLib (test-only) for barriers and Asians; static replication for each
  autocallable model; Jamshidian swaptions for exposure and CVA.

## Results
See the README's exotics and counterparty sections and the headline table. Barrier and Asian
results are synthetic and reproduce exactly, and so does the autocallable (a known SSVI surface);
exposure and CVA use the Bank of England SONIA curve of 27 November 2026 and
the S4 Hull-White fit (to an illustrative 90 bp normal vol). The counterparty is synthetic
(100 bp CDS, 40% recovery).

- Barriers: closed forms equal QuantLib's to 1e-12; the PDE agrees to 3e-5 and the bridge
  Monte Carlo within 1.3 standard errors. Treating discrete monitoring as continuous
  undervalues a knock-out by up to 58% (4 dates a year). With 12 dates a year BGK overprices
  an up-and-out call at every barrier tried (82% at 0.5 sigma sqrt(dt) from the spot); with
  252 dates it agrees within 0.5 se.
- Asians: geometric prices equal QuantLib's to 1e-12 and Levy equals its Turnbull-Wakeman
  engine to 1e-12. The control variate cuts the variance 137 to 3,215 times. Levy misses by up
  to 2.9% (80% vol), and out of the money its error changes sign.
- Autocallable: the fair monthly coupon is 1.36% (Black-Scholes), 1.68% (Heston) and 2.26%
  (local vol) on the same market: 8.1 points of notional over 9 coupons between the extremes.
  At the Black-Scholes fair coupon the note is worth 0.9916 under Heston and 0.9779 under local
  vol. Delta: bump 0.204 +- 0.006, likelihood ratio 0.189 +- 0.016, pathwise 0.045 (biased).
- Exposure: a 10-year payer at par (10m) has EE peaking at 472k after 5 years and a 97.5% PFE
  of 2.05m; discounted EE equals the Jamshidian swaption at all nine resets within 1.1
  standard errors. Netting saves 37% of EE over the first 5 years, 0% after.
- CVA: 23.9k on the 10-year payer (3.1 bp a year running); on its reset dates Monte Carlo
  equals the semi-analytic CVA (20,786 vs 20,787). Netting the three swaps cuts CVA by 24%. A
  zero threshold with a two-week margin period leaves 10% of the uncollateralised CVA; four
  weeks leave 14%.

## What went wrong and how I found it
- A barrier Monte Carlo run drifted to +2.3 se as steps grew. Eight more seeds averaged +0.2
  to +0.4 se: one unlucky draw, not a bias.
- My test of BGK's limit used a fixed tolerance, but the shift's error falls like 1/sqrt(m);
  the test now checks that rate.
- A test's digital in the autocallable replication had the wrong sign (P(R >= k) = 1 -
  dPut/dk). The scratch probe had it right; the test was fixed.
- Local vol's static check drifted to +2.1 se on one seed; six more seeds pooled to +-0.15 se.
  The same check on the exposure's E[D] (1.8 se low on 8 seeds) came back to +0.4 se with a
  million paths.
- A test assertion could never fail (`pfe >= 0 or any(pfe < 0)`); replaced with a real one.
- My first CVA design measured exposure at every grid point, including the added lag points,
  whose own lags were never simulated. Exposure is now measured only at the exposure dates.
- Several drafted sentences did not match the numbers: "BGK fails near the barrier" (it misses
  at every distance with 12 dates), "Levy's error grows with vol" (out of the money it changes
  sign), a "0.9 points over the note's life" whose formula cancelled to the monthly figure,
  and "within 0.0 standard errors". Each is now computed from the data.
- The fully collateralised exposure spikes after each payment. It is the classical margin
  model's stale collateral, not a bug; the README explains it.

## Limitations
- Barriers and Asians use flat Black-Scholes (constant rate, dividend yield and vol); the
  autocallable uses options on the forward (S(t) = F(0, t) Z(t), rates zero).
- Heston and local vol paths are stepped (150 steps a year in the study), so they can carry a
  small time-step bias; the tests check each against static replication within its errors.
- Exposure inherits one-factor Hull-White fitted to an illustrative flat vol, so the levels are
  illustrative.
- Credit is synthetic and flat; no wrong-way risk, no DVA or FVA, no initial margin, no
  minimum transfer amount, and the classical margin model only.

## Next steps
- Wrong-way risk (correlate the hazard with rates), DVA and the advanced margin model.
- Bermudan swaptions on the Hull-White tree, which would also give exposure of callable trades.
