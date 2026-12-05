# S7: ML for pricing

## Question
Can a neural network stand in for a pricer: learn prices and Greeks, learn them from noisy
simulations, and calibrate a stochastic volatility model fast enough to matter, with every
error measured against the real model rather than taken on trust?

## Why it matters
Slow models (Heston, exotics, XVA) are priced millions of times in calibration and risk.
Surrogates buy speed, and banks use them; the questions an interviewer asks are where they
fail (outside the training data, at the Greeks, at no-arbitrage) and how to train them with
less data (differential ML).

## Method
- Tooling (ADR-0026): PyTorch on the CPU in an optional `ml` group (CPU wheels on Linux),
  float64, standardised inputs and outputs inside the model, deterministic seeded training;
  studies train the networks, results and figures are committed, weights are not.
- Black-Scholes surrogate (ADR-0026): softplus and ReLU networks learn c(m, T, sigma) from exact
  prices; Greeks by autodiff; errors inside and outside the training box; no-arbitrage checks.
- Differential ML (ADR-0027): one simulated path per sample, payoff plus pathwise derivatives
  to spot and vol; the same network trained with and without the derivatives, 256 to 16,384
  samples, three seeds.
- Heston surrogate (ADR-0028): five parameters to Black-76 vols on 8 expiries x 11 strikes,
  trained on 40,000 parameter sets priced by the C++ COS pricer.
- Calibration (ADR-0029): least squares on the surrogate's grid, bounded by its box, always
  rescored with COS; synthetic recovery against the direct COS calibration.

## Results
See the README's ML section and the headline table. Results are synthetic and reproduce
exactly on the same machine and library versions, except the timings, which vary by run.

- Black-Scholes: the softplus network prices to 2.5 bp of spot on average inside the box; ReLU
  prices about as well but its gamma error is 15 times larger. Outside the box the worst error
  along an input grows from 4 to 19 bp to 51 to 145 bp. Shape breaks (up to 2.3% of points
  inside, 17% outside) sit where the true shape is nearly flat.
- Differential ML: 256 samples with derivatives match about 1,900 without on price, delta and
  vega; at 16,384 samples the delta error is still 2.5 times lower.
- Heston surrogate: median error 0.057 vol points on unseen parameters (99th percentile 0.27,
  worst 0.69); about 0.05 ms a surface
  against 4 ms for COS.
- Calibration: synthetic median surface error 0.038 vol points, roughly 30 to 40 times faster
  than the direct calibration.

## What went wrong and how I found it
- PyPI's Linux PyTorch build pulls in CUDA (about 2 GB); the lockfile now takes Linux wheels
  from PyTorch's CPU index, checked before the first push.
- Short training runs missed my first accuracy bounds (a 0.5% max error, a 0.03 delta error).
  Probing showed slow convergence, not bugs; the tests now check what a short run guarantees
  (loss falls 100-fold; differential beats plain at the same budget).
- The ReLU network "passed" the convexity check because its second derivative is zero; the
  README says so instead of counting it as a success.
- The COS pricer refused a few Heston parameter sets (more than 65,536 terms needed); they are
  counted and dropped with the ones whose price has no implied vol (48 of 40,000).
- The payoffs-only network overfits small samples (mean delta error 1.45, above delta's
  range); stated as part of the differential gain, with the untested regularised baseline
  named.
- The first market chart showed only the measure where the surrogate looked better; both
  measures are shown now.
- Several drafted sentences were not what the numbers said ("would close the gap", "least well
  when kappa is fast", a hand-typed range, errors of 1e-12 printed as 0.000). Each is computed
  or reworded.

## Limitations
- Two-input differential ML; the paper's larger gains come in higher dimensions.
- No regularised baseline for differential ML; no arbitrage penalties in the networks.
- The Heston grid is crypto-scaled (strikes +-2 standard deviations at 50% vol, 1 month to 2
  years); equity-like surfaces partly fall outside, and short expiries are not covered.
- Calibration fits a grid read from SVI, not the quotes; it loses sub-1-month expiries and
  bid-ask weights.
- Timings come from one machine and vary by run.

## Next steps
- A pointwise surrogate (parameters, strike, expiry) to fit raw quotes with their weights.
- Arbitrage penalties in the loss; a regularised plain baseline for differential ML.
- Deep hedging (Buehler et al.) with transaction costs against delta hedging (S1's simulator).
- Surrogates for the slow S5 models: the autocallable under local vol and Heston, and CVA.
