# S4: rates and rates derivatives

## Question
From free public data, can I build discount curves the way a rates desk does (real calendars,
day counts and instruments), show what the choice of interpolation changes, measure risk as a
desk would, price caps, floors and swaptions on SONIA, and fit a short-rate model whose
analytic, tree and Monte Carlo prices agree, with every step checked against an independent
source?

## Why it matters
Curves sit under every rates price and every risk number. Most of the difficulty is in the
details: a holiday a year off, a default convention, a forward curve that looks smooth but
moves the wrong quotes. Rates interviews ask about bootstrapping, interpolation, DV01 and
key-rate risk, caps and swaptions, and Hull-White.

## Method
- Conventions (ADR-0016): ISDA day counts, rule-based UK and US Federal Reserve calendars,
  backward schedules, business-day rules.
- Curves (ADR-0017): discount factors at pillars with log-linear, linear-zero, cubic-spline and
  Hagan-West monotone convex interpolation; flat-forward or Smith-Wilson tails; a pure
  pillar-by-pillar bootstrap from deposits, SONIA swaps and Treasury par bonds.
- Data: US Treasury par yields (free CSV, no key) and the Bank of England's fitted SONIA curve
  (its site refuses scripted downloads, so the zip is saved by hand). Neither is committed.
- References: QuantLib (test-only) for conventions, curves, swaps and swaptions; EIOPA's
  published Swiss franc curve for Smith-Wilson; tf-quant-finance's test cases for monotone
  convex; the Bank of England's own curve for a round trip.
- Risk (ADR-0018): 1 bp bumps of each market quote with the curve rebuilt; parallel DV01;
  one-sided deltas reported.
- Options (ADR-0019): SONIA caplets in arrears, caps and floors, European swaptions, Black-76
  and Bachelier.
- Hull-White (ADR-0020): r = x + alpha(t) fitted to the curve, closed-form bond options,
  Jamshidian swaptions, the Hull-White trinomial tree, exact-sampling Monte Carlo, calibration.

## Results
See the README's rates sections and the headline table. Market results are for 27 November
2026 (Bank of England file: 2 to 27 November); option vols are one illustrative 90 bp normal
vol, since there are no free SONIA option quotes.

- Calendars equal QuantLib's on every day from 1990 to 2040; bootstrapped SONIA and Treasury
  curves equal QuantLib's to 5e-14 and 9e-15; Smith-Wilson gives back EIOPA's tail within
  0.09 bp; monotone convex matches tf-quant-finance to every printed digit.
- Treasury curve: forwards jump at pillars by up to 139 bp (linear zero) and 88 bp
  (log-linear); the cubic spline is smooth but a 1 bp move in the 10-year quote moves its
  forwards before 5 years by 0.23 bp, against 0.006 bp for monotone convex and 0 for the local
  methods.
- Bank of England round trip over 20 days: worst zero-rate gap 0.48 bp for monotone convex,
  1.39 bp for linear zero and cubic, 2.60 bp for log-linear; the truth curve itself is good to
  0.011 bp.
- Between pillars: a 13-year Treasury STRIP's zero rate spans 7.9 bp across methods; a 13-year
  SONIA swap struck on the Bank curve is mispriced by up to 2,303 per 10m (0.42 bp of rate
  across methods). DV01s agree to within 1.4%, but the risk sits on 2 quotes (log-linear) or 7
  (cubic, with 42% of the DV01 on opposite-sign quotes).
- Caps and swaptions: parity to 1e-12 per unit notional; swaptions equal QuantLib's engines to
  1e-10. A flat 90 bp normal vol is a Black smile from 23.9% to 17.0% across +-150 bp; SONIA
  caplets in arrears add 2.2% to a 5-year at-the-money cap, and the first caplet (starting today)
  is worth 162 per 10m instead of 0.
- Hull-White: Jamshidian equals QuantLib to 1e-7 and a quadrature of the exact law to 3e-15;
  the tree reprices the curve to 1e-15 and is first order (error x steps -0.80 with the strike
  on a node); Monte Carlo within 0.97 standard errors on nine swaptions. Fitted to flat
  co-terminal vols (a = 0.0196, sigma = 94 bp), it gives 83 to 96 bp elsewhere.

## What went wrong and how I found it
- My US calendar dated Martin Luther King Day from 1998 (the NYSE's start) instead of 1986.
  QuantLib's calendar, compared on every day for 50 years, found it.
- QuantLib's OIS curve sat 2.4e-8 from mine: its helper pays on following and uses an
  end-of-month rule by default. Matching them explicitly gave 5e-14.
- Monotone convex forwards jumped at two pillars: when a node forward equals the interval's
  discrete forward, Hagan and West's regions collapse. Region (i)'s quadratic keeps it
  continuous.
- The Bank of England's site refused scripted downloads; I did not work around it, and the
  loader reads a hand-downloaded zip.
- My first truth curve for the round trip (a natural spline on the Bank's zeros) missed by
  1 bp in the first months, as large as the gaps I was measuring, while a sentence I had
  drafted called it negligible. Using the Bank's forwards as slopes brought it to 0.011 bp.
- Monotone convex key-rate deltas did not add up to the DV01 (9%). A scan of price against one
  quote showed kinks where intervals switch Hagan-West regions: a property of the method, now
  documented, with one-sided deltas reported.
- The Hull-White tree's convergence looked stalled (slope -0.18 on one doubling). The closed
  form checked out against quadrature; with the strike on a node the tree is clean first order,
  so the at-the-money wobble comes from the strike's place between nodes.
- A sanity check of the outputs found the Treasury study's "lowest forward" for monotone convex
  came from its shaped first interval, unexplained; fixed through GitHub issue #1 and PR #2.
- Several first-draft sentences were not what the numbers said (a 60-year forward compared with
  the UFR on different compounding, a claim that every method moved the long end, a forward-swap
  "opposite-sign risk" bullet). Each is now computed from the data or removed.

## Limitations
- One day of Treasury data and one month of Bank of England data; the Bank file is a manual
  download. Treasury bonds settle on the quote date (T+0), a simplification.
- Single curve: no basis between discounting and forecasting, no payment lags or lookbacks.
- Option vols are illustrative; no free SONIA cap or swaption quotes.
- The in-arrears tau/3 rule assumes constant vol within a period; periods already started are
  refused.
- Hull-White has one factor and a > 0; the tree prices European bond options only (no
  Bermudans yet).

## Next steps
- Bermudan swaptions on the tree; a two-factor model (G2++) for the surface one factor misses.
- A dual-curve setup (OIS discounting, term-rate forecasting) and swaps with lags.
- SABR on swaption smiles, reusing S3's SABR.
