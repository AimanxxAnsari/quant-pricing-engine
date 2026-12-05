# ML for pricing (S7)

Needs the optional `ml` dependency group (PyTorch, CPU). Tests skip without it.

## Networks and training (`ml/net.py`)

- `TrainConfig`: width, depth, activation (softplus or ReLU), optimiser steps, batch, learning
  rate (Adam with cosine decay to a hundredth), seed.
- `Mlp`: fully connected, float64. Inputs and outputs are standardised inside the model with
  the training data's mean and standard deviation, so callers use natural units.
- `fit`: mean squared error in standardised units on random batches; deterministic for a
  seed (`deterministic` seeds torch and turns on deterministic algorithms). Raises if the loss
  is not finite. With `dydx` (one output), it adds `weight` x the mean squared error of the
  network's input derivatives against `dydx`, both scaled by std(x) / std(y) (differential
  training).

## Black-Scholes surrogate (`ml/black_scholes.py`)

- `Domain`: the training box of moneyness K / S, expiry and volatility, with a fixed rate;
  `sample` draws uniform points from a seeded generator.
- `call`: the exact call per unit spot as a differentiable torch function (checked against
  the engine's closed form).
- `greeks`: price, delta, gamma (per unit spot) and vega by autodiff of any pricer, from
  delta = c - m dc/dm, gamma S = m^2 d2c/dm2, vega = dc/dsigma.
- `arbitrage`: share of points where a pricer's call rises with the strike, is not convex in
  it, falls below intrinsic or exceeds the spot.
- Checks: formula and autodiff Greeks equal the engine's analytic values (1e-10); the exact
  price breaks no condition; training is deterministic and learns a small problem; a ReLU
  network's gamma is exactly zero. ADR-0026.

## Differential ML (`ml/differential.py`)

- `CallSetup`: a call with fixed strike, expiry and rate; inputs are spot and vol, drawn
  uniformly; `price` is the exact, differentiable price.
- `paths`: one path per input from given normals: discounted payoff and its pathwise
  derivatives to spot (D 1{S_T > K} S_T / S0) and vol (D 1{S_T > K} S_T (sqrt(T) Z - sigma T)).
- `samples`: random inputs with one path each, seeded.
- Checks: payoff, delta and vega means equal the Black-Scholes values within 4 standard
  errors; differential training is deterministic and beats payoffs alone on delta. ADR-0027.

## Heston grid surrogate (`ml/heston_surrogate.py`)

- Grid: `GRID_T` (1 month to 2 years, 8 expiries) x `GRID_X` (11 strikes at
  k = 0.5 x sqrt(T), x from -2 to 2); forward 1, rates 0.
- `ParamBox`: uniform box over (v0, kappa, theta, xi, rho) covering the S3 calibrations.
- `vol_grid`: C++ COS prices of the out-of-the-money options, inverted to Black-76 vols.
- `dataset`: priced parameter sets, dropping (and counting) those with a price that has no
  vol or where COS refuses; cached as .npz under data/cache/.
- `Surrogate`: numpy in, numpy out wrapper around a trained `Mlp`.
- `studies/ml_heston_study.surrogate(root)` trains the network or loads it from the cache.
- Checks: the C++ grid equals the Python COS pricer (1e-9); a near-constant-variance model
  gives a flat 30% surface; the dataset is deterministic and cached. ADR-0028.

## Calibration through the surrogate (`ml/calibration.py`)

- `GridModel`: anything with `vols(params) -> grid vols`; the surrogate, or the exact COS grid
  in tests.
- `calibrate_surrogate`: least squares on the masked grid points, bounded by the training box,
  from `default_starts` (the box centre and three random points); returns the parameters, the
  fit's error on the grid, the evaluations and the time.
- Study: synthetic recovery on 200 unseen sets against the direct COS calibration on 20.
- Checks: with the exact COS grid the code recovers the parameters to 1e-5, on the full grid
  and on a partial one; inputs validated. ADR-0029.
