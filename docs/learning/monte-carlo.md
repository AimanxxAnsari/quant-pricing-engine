# Monte Carlo: what to be able to explain and rebuild

## Pricing
price = e^{-rT} E_Q[payoff(S_T)], estimated by the sample mean over N independent paths.
Standard error = sample std / sqrt(N), so 4x the paths halves the error (slope -1/2 on a
log-log chart). For a European option the terminal price can be sampled exactly:
S_T = F exp(-sigma^2 T / 2 + sigma sqrt(T) Z). No time steps, no bias.

## Variance reduction
- **Antithetic:** pair Z with -Z and average. Helps when the payoff is roughly monotone in Z
  (a call: about 1.3x less error here). The standard error must use the pair averages.
- **Control variate:** Y_cv = Y - b (X - E[X]) with X correlated with Y and E[X] known. Best b =
  cov(Y, X) / var(X); variance falls by a factor (1 - rho^2). With X = discounted S_T, an
  at-the-money call gets about 2x less error.
- **Quasi-Monte Carlo (Sobol):** points that fill the space evenly instead of randomly. Error
  close to 1/N in low dimension (here slope -1.04, about 185x less error at N = 262,144).
  Scrambling makes it random again, so independent scrambles give an error bar.
- Combining them is not always better: estimating b adds noise of its own.

## Paths and discretisation
- Exact: S_{t+dt} = S_t exp((mu - sigma^2/2) dt + sigma sqrt(dt) Z).
- Euler: S_{t+dt} = S_t (1 + mu dt + sigma sqrt(dt) Z).
- Weak error (error in expectations) of Euler ~ dt: E[S_T] = S (1 + mu dt)^n vs S e^{mu T}.
- Strong error (pathwise) ~ sqrt(dt). To measure it, both schemes must use the same Brownian
  path: sum the fine-grid normals onto the coarse grid and rescale by 1/sqrt(k).

## Greeks by Monte Carlo
- **Pathwise:** differentiate inside the expectation. dS_T/dS0 = S_T / S0, so
  delta = e^{-rT} E[1{S_T > K} S_T / S0]. Needs a payoff that is continuous (fails for
  digitals; gamma of a call is a spike, so no pathwise gamma).
- **Likelihood ratio:** differentiate the density instead: delta = e^{-rT} E[payoff Z /
  (S0 sigma sqrt T)]. Works for any payoff, but the weight is noisy (2.5x the pathwise error
  for delta here).
- **Bump-and-reprice with the same seed** (common random numbers) is the practical fallback.

## Things to be able to answer
- Why the error is 1/sqrt(N) whatever the dimension, and why that matters for high-dimensional
  problems (where trees and PDEs blow up).
- Why the standard error with antithetic sampling must use pair averages.
- Why quasi-Monte Carlo loses its edge in high dimension or with discontinuous payoffs.
- Why the likelihood-ratio method works for digitals and the pathwise method does not.
