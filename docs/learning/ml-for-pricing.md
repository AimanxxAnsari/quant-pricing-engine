# ML for pricing: what to be able to rebuild

## Why surrogates
- A surrogate is a fast function fitted to a slow pricer's outputs. It pays off when the
  pricer is called many times: calibration, risk over many scenarios, XVA.
- Test it where the answer is known first (Black-Scholes), then move to the slow model
  (Heston here); never trust the network's own view of its error. Reprice with the real model.

## Networks and training
- A small fully connected network: inputs and outputs standardised inside the model, float64,
  Adam with a decaying learning rate, fixed seeds and deterministic kernels so a run repeats.
- Activation matters for Greeks: a ReLU network is piecewise linear, so its gamma is zero
  almost everywhere. Here it priced about as well as softplus but its gamma error was 15
  times larger. Smooth activations (softplus) give usable second derivatives.
- Greeks by autodiff: with C = S c(m), m = K/S, delta = c - m dc/dm, gamma S = m^2 d2c/dm2,
  vega = dc/dsigma. Check the machinery on the exact formula first (here it matched the
  analytic Greeks to 1e-10), so any error is the network's.

## Where networks fail
- Outside the training range there is nothing to learn from: the Black-Scholes network's
  worst error along an input went from 4 to 19 bp of spot inside the box to 51 to 145 bp
  outside.
- No-arbitrage is not automatic. Breaks sit where the true shape is nearly flat (price below
  intrinsic where the time value is under a bp; non-convex deep in the money; rising with the
  strike deep out of the money), because there a few bp of error decide the sign.
- Remedies in the literature: soft penalties on the shape conditions, or a network that
  corrects an existing model (Vatter et al.); hard-constrained architectures lose
  expressiveness.

## Differential ML (Huge and Savine 2020)
- Train on what a simulation gives for free: one path per sample, its payoff (unbiased for the
  price) and its pathwise derivatives to the inputs (unbiased for the Greeks).
- Loss = value error + derivative error, both in standardised units (derivatives scaled by
  std(x)/std(y)). The network learns the slope directly.
- Here, 256 samples with derivatives matched about 1,900 without them on price, delta and vega;
  at 16,384 samples the delta error was still 2.5 times lower. Part of the small-sample gap is
  the plain network overfitting the noise: derivatives also act as a regulariser.
- Pathwise derivatives need a payoff that is continuous in the inputs (a call is; a digital is
  not: see the autocallable's pathwise delta in S5).

## Heston surrogate (Horvath, Muguruza and Tomas 2021)
- Map the 5 parameters to implied vols on a fixed grid (8 expiries x 11 strikes here), so one
  forward pass is a whole surface. Train on the fast pricer (C++ COS) over a box of
  parameters that covers the markets you will calibrate; drop and count the sets the pricer
  cannot price.
- Here: median error 0.057 vol points on unseen parameters, 99th percentile 0.27; about 0.05 ms
  a surface against 4 ms for COS.

## Calibration through the surrogate
- Least squares on the surrogate's grid, bounded by its training box (outside it the network
  has no data); always reprice the result with COS.
- Test the method with the exact pricer in the network's place: it must recover the true
  parameters (here to 1e-5).
- Parameters are less identifiable than surfaces: with fast mean reversion, vol of vol barely
  shapes the smile, so a wrong xi still prices almost the same surface.
- Market data must be read onto the grid (here from arbitrage-free SVI): fewer points, no
  bid-ask weights, no expiries under the grid's first. That costs fit quality against a direct calibration on every quote.

## Checks that convinced me
- Autodiff Greeks of the exact formula equal the analytic Greeks (1e-10).
- Pathwise payoff, delta and vega means equal Black-Scholes within 4 standard errors.
- The C++ grid equals the Python COS pricer (1e-9); a near-constant-variance Heston gives a
  flat surface.
- Calibrating the exact grid recovers the true parameters (1e-5), full grid and partial grid.
- Same seed, same network: training repeats exactly, and a fresh `make ml` reproduces the
  README.
