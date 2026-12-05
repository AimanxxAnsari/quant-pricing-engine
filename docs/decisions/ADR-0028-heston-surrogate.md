# ADR-0028: a grid-based Heston surrogate

- **Date:** 2026-12-01
- **Status:** accepted

## Context
Step 7.3 of S7: a network that gives a whole Heston implied-vol surface in one forward pass
(Horvath, Muguruza and Tomas 2021), to be used for calibration in step 7.4.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Output | Implied vols on a fixed grid of 8 expiries x 11 strikes (chosen) | The paper's design; one pass per surface; calibration is least squares on the grid | Market quotes must be interpolated to the grid |
| Output | One vol per (parameters, strike, expiry) | Any quote directly | Slower calibration, harder to train |
| Strikes | k = 0.5 x sqrt(T), x in [-2, 2] (chosen) | Covers +-2 standard deviations at a crypto-like 50% vol at every expiry | Fixed scaling: at low vol the wings are many standard deviations out |
| Box | v0, theta 0.05 to 0.8; kappa 0.5 to 20; xi 0.3 to 6; rho -0.9 to 0.3 (chosen) | Covers the S3 BTC and ETH calibrations | Equity-like low-vol surfaces lie partly outside |
| Data | C++ COS pricer plus implied-vol inversion; sets with a price that has no vol, or where COS refuses, dropped and counted (chosen) | Fast (about 4 ms a surface); never trains on a bad label | Corners of the box are slightly under-sampled (0.1% dropped) |
| Caching | Data and trained weights cached under data/cache/ (git-ignored) (chosen) | Reruns in seconds; 7.4 reuses the network | Weights not committed; a clean clone retrains (deterministic) |

## Decision
`ml/heston_surrogate.py` (`GRID_T`, `GRID_X`, `ParamBox`, `vol_grid`, `dataset`,
`Surrogate`); `studies/ml_heston_study.py` with `surrogate(root)`.

## Consequences
- The C++ grid equals the Python COS pricer to 1e-9; a near-constant-variance Heston gives a
  flat surface.
- Study: on 3,993 unseen parameter sets the median surface error is 0.057 vol points, the 99th
  percentile 0.27 and the worst 0.69. One
  surface takes about 0.05 ms against about 4 ms for COS.
