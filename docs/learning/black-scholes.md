# Black-Scholes, Black-76 and Bachelier: what to be able to derive

## 1. From a random walk to a price
- Brownian motion W: W_0 = 0, independent increments, W_t - W_s ~ N(0, t - s), continuous paths.
- Geometric Brownian motion: dS = mu S dt + sigma S dW.
- Ito's lemma for f(S, t): df = (f_t + mu S f_S + 1/2 sigma^2 S^2 f_SS) dt + sigma S f_S dW.
  The extra 1/2 sigma^2 S^2 f_SS term exists because (dW)^2 = dt.
- Apply it to ln S: d ln S = (mu - sigma^2 / 2) dt + sigma dW, so
  S_T = S_0 exp((mu - sigma^2 / 2) T + sigma W_T). The median grows more slowly than the mean.

## 2. Risk-neutral pricing
- Hold the option and short delta = f_S shares: the dW terms cancel, so the portfolio is riskless
  and must earn r. That gives the Black-Scholes PDE:
  f_t + (r - q) S f_S + 1/2 sigma^2 S^2 f_SS - r f = 0.
  mu has gone: the price does not depend on the expected return.
- Equivalently, price = exp(-r T) E_Q[payoff] with mu replaced by r - q (Feynman-Kac).
- The test `test_greeks_satisfy_the_black_scholes_pde` checks this identity with the analytic
  Greeks on 200 random inputs.

## 3. The formula
Under Q, ln S_T is normal with mean ln F - sigma^2 T / 2 and variance sigma^2 T, F = S e^{(r-q)T}.
For a call:
- E[S_T 1{S_T > K}] = F N(d1) (change of measure to the stock numeraire),
- P(S_T > K) = N(d2), d2 = (ln(F/K) - sigma^2 T / 2) / (sigma sqrt T), d1 = d2 + sigma sqrt T.
- C = e^{-rT} (F N(d1) - K N(d2)); P = e^{-rT} (K N(-d2) - F N(-d1)).
- Black-76 is the same formula with F given directly (futures). Black-Scholes is Black-76 with
  F = S e^{(r-q)T}. The code has one lognormal formula and both models use it.

## 4. Put-call parity
C - P = e^{-rT} (F - K), with no model at all: a call minus a put pays S_T - K, which is a
forward. Any pricer that breaks it is wrong. Tested on 300 random inputs.

## 5. Bachelier (normal model)
dF = sigma_n dW, so F_T ~ N(F, sigma_n^2 T) and can be negative (WTI futures, 20 April 2020;
interest rates in 2015 to 2021). With d = (F - K) / (sigma_n sqrt T):
C = e^{-rT} ((F - K) N(d) + sigma_n sqrt T n(d)). At the money: e^{-rT} sigma_n sqrt(T / 2 pi).
Black at the money is about e^{-rT} 0.4 F sigma sqrt T, so sigma_n ~ sigma F near the money.

## 6. Greeks (Black-Scholes, s = +1 call, -1 put)
- delta = s e^{-qT} N(s d1); gamma = e^{-qT} n(d1) / (S sigma sqrt T), same for calls and puts.
- vega = S e^{-qT} n(d1) sqrt T, same for calls and puts.
- theta = -S e^{-qT} n(d1) sigma / (2 sqrt T) - s r K e^{-rT} N(s d2) + s q S e^{-qT} N(s d1).
- rho = s K T e^{-rT} N(s d2).
- Why gamma and vega are the same for calls and puts: parity says C - P is linear in S and
  independent of sigma.

## 7. Bump-and-reprice
Central differences: error ~ h^2 from truncation plus ~ eps / h from rounding (eps ~ 1e-16).
For a first derivative the best h is about eps^(1/3) ~ 1e-5 relative; for gamma (a second
difference) rounding error is eps / h^2, so the best h is about eps^(1/4) ~ 1e-4. That is why
gamma by bumping is the least accurate Greek.

## 7b. Edge cases
- T -> 0 or sigma -> 0: the forward is certain, the price is e^{-rT} max(s (F - K), 0).
- Greeks at T = 0 or sigma = 0 are not defined (gamma is a spike at the strike), so the code
  refuses to compute them rather than returning infinity or zero.

## 8. Implied volatility
The price rises strictly with vol, so the inverse is unique, but only inside
e^{-rT} max(s(F - K), 0) < V < e^{-rT} F (call). Newton's method is fast but can overshoot to a
negative vol when vega is tiny (far from the money); Brent's method on a bracket [0, 20] is
slower but cannot leave the bracket. The error in the recovered vol is roughly the price error
divided by vega, so deep out-of-the-money vols are the least precise.
