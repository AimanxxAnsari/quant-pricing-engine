# ADR-0026: neural pricing surrogates (S7 setup and the Black-Scholes testbed)

- **Date:** 2026-12-01
- **Status:** accepted

## Context
Step 7.1 of S7: the tooling for neural surrogates of pricing functions, and a network that
learns the Black-Scholes call, where every price and Greek is known exactly.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Library | PyTorch, CPU, optional `ml` group (chosen) | Autodiff Greeks and the differential-ML loss for free; widely used | About 200 MB; PyPI's Linux build pulls CUDA, so Linux uses PyTorch's CPU index |
| Library | NumPy, hand-written backpropagation | No dependency | Second derivatives by hand for differential ML: error-prone |
| Library | JAX | Clean functional autodiff | Less common in the roles targeted |
| Precision | float64 (chosen) | Greeks by autodiff of a smooth network need it; CPU cost is small | Slower than float32 |
| Determinism | Fixed seeds, `torch.use_deterministic_algorithms` (chosen) | Same seed, same weights (tested) | Other CPUs or library versions may differ in the last digits; stated in the README |
| Weights | Train inside the studies, commit results and figures only (chosen) | No binary blobs; results are reproduced by running the study | A study run takes about a minute per pair of networks |
| Inputs | c(m, T, sigma) = C / S with m = K / S, rate fixed (chosen) | Homogeneity removes the spot; Greeks follow from derivatives in m | Rate and dividend not inputs |
| Activation | Softplus, compared with ReLU (chosen) | Smooth, so gamma exists | ReLU shown as the counterexample: its gamma is zero |
| No-arbitrage | Measured, not imposed (chosen for this step) | Shows where a plain network breaks the call's shape | Constraints or penalties (Chataigner et al.; Vatter et al.) left for later |

## Decision
`ml/net.py` (`TrainConfig`, `Mlp` with standardisation inside, `fit`), `ml/black_scholes.py`
(`Domain`, differentiable `call`, autodiff `greeks`, `arbitrage`); `studies/ml_bs_study.py`.

## Consequences
- The autodiff Greeks of the differentiable formula equal the engine's analytic Greeks to
  1e-10, so any Greek error in the study belongs to the network.
- Study: inside the training box the softplus network prices to 2.5 bp of spot on average;
  ReLU prices about as well but its gamma error is 15 times larger. Outside the box errors grow
  to 51 to 145 bp along each input, and the shape conditions break where the true shape is
  nearly flat.
