# S3: volatility surfaces

## Question
From free market data, can I build an implied-volatility surface, fit the standard models to
it without static arbitrage, check every pricer against an independent one, turn the surface
into local vol, and rebuild a published volatility index, while saying exactly where each
method fails?

## Why it matters
Vol surfaces sit under every options desk: market makers quote from them, risk systems price
exotics off them, and quant interviews ask about SVI, Heston, SABR, local vol and vol indices. The hard
part is not the formulas but the details: conventions, arbitrage, numerical stability and
honest checks.

## Method
- Data: synthetic option chains priced from known smiles and surfaces. (Live crypto option
  data were used at first and removed on 2026-12-05, ADR-0031: their terms limit use to
  personal use.)
- Implied vols for whole chains by a vectorised Newton solver on log price inside a bisection
  bracket. Conventions checked by the put-call parity forward.
- Smiles (ADR-0010): raw SVI per expiry, SSVI for the surface, and an arbitrage-free SVI fit
  following Gatheral and Jacquier (butterfly test g(k) >= 0, no calendar crossing on strikes
  both expiries quote).
- Heston (ADR-0011): COS pricing with the little-trap characteristic function, checked by the
  Lewis integral and Andersen's QE Monte Carlo; calibration on vega-scaled price residuals.
- SABR (ADR-0012): Hagan and Obloj formulas against a Monte Carlo reference; density check.
- Local vol (ADR-0013): Gatheral's form w_T / g; forward Dupire PDE to reprice the surface.
- A 30-day variance-swap index: two expiries interpolated in total variance (tests).
- C++ (ADR-0015): the Heston COS pricer ported and twin-tested.
- Every synthetic study is reproduced exactly by a test.

## Results
See the README's volatility-surface sections and the headline table. In short:

- Heston COS agrees with Lewis to 4e-10 (5e-8 over 60 random parameter sets); the original
  characteristic function gives 22.44 instead of 15.24 for a 5-year call; QE Monte Carlo agrees
  within 1.3 standard errors at 32 steps while Euler is 28 off at one step.
- SABR formulas are within Monte Carlo noise at 0.05 years and up to 5.5 vol points off at
  3 years; both give negative densities at low strikes for long expiries.
- C++ Heston COS: 3.8x NumPy on a 12-expiry, 60-strike surface, equal to 1e-11.

## What went wrong and how I found it
- The first SVI fitter took 89 s on one expiry (a constrained solve inside every Nelder-Mead
  step). Profiling per expiry found it; a grid of linear starts and a bounded polish takes 10 ms.
- Heston: the textbook characteristic function lost every digit for small vol of variance;
  COS with a fixed range and fixed terms was off by up to 1e-2 on fat-tailed cases. Found by
  comparing with Black-Scholes and with Lewis on random parameter sets; fixed by an algebraic
  rewrite, Fang and Oosterlee's fourth-cumulant range and terms chosen from where phi decays.
- Heston calibration never left its starting point on short-dated quotes: model prices too
  small to invert gave a flat penalty. Vega-scaled price residuals fixed it.
- SABR Monte Carlo moved 2 vol points at low strikes with the step count (Euler near zero); it
  is used only near the money, with its step sensitivity reported.
- Several README sentences I wrote first were not what the numbers said (which wing rule tracks
  the published index better, the cause of a speed gain, an "orders per doubling" that was a convergence
  order). Each is now computed from the data or removed.

## Limitations
- No market data: the fits are shown on synthetic surfaces only.
- Local vol from the best-fitting (SVI) surface is undefined on 1 to 3% of the grid, because
  slices cross away from common strikes; only SSVI local vol is used for repricing.
- No jumps (Bates) for the short-dated smiles Heston cannot fit; no arbitrage-free SABR (PDE).

## Next steps
- Join SVI slices without crossings (so local vol can use the better fit).
- Bates or rough-vol models for the short end; arbitrage-free SABR.
- Call the C++ COS pricer from the calibration.
