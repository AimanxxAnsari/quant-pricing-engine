# Delta hedging: where option P&L comes from

## The hedged position
Sell an option for V, buy delta shares, keep the rest in cash. Over a short step, Ito/Taylor:
dV ~ theta dt + delta dS + 1/2 gamma dS^2. The shares cancel the delta dS term, so the short
hedged option gains -theta dt - 1/2 gamma dS^2 plus interest. With the Black-Scholes PDE at
the vol sigma_i used to price, theta ~ -1/2 gamma S^2 sigma_i^2 (plus rate terms), so per step:

    P&L ~ 1/2 gamma S^2 (sigma_i^2 dt - (dS / S)^2)

The seller collects implied variance and pays realised variance, weighted by gamma. That is why
selling options is a bet on realised volatility, not on direction.

## Three facts the simulator checks
1. **Fair vol, discrete hedging:** mean zero, error std ~ sqrt(pi / 4) sigma vega / sqrt(N)
   (Derman and Kamal 1999). Four times the rebalancing halves the error.
2. **Hedge at the true (realised) vol:** the P&L is V(sigma_i) - V(sigma_real), known at the
   start, and the error still shrinks like 1/sqrt(N).
3. **Hedge at the implied vol when realised differs:** same expected P&L, but it depends on the
   path, because gamma is large only near the strike: a big move when the stock is near the
   strike costs much more than the same move far from it. Rebalancing more does not remove that.

## The variance risk premium
Implied volatility has mostly been above the volatility that followed (the variance risk
premium, widely documented). Option sellers are paid for bearing crash risk: small gains most
months, large losses in crashes. A high Sharpe ratio on this kind of strategy, with negative
skew, is a warning, not an endorsement.

## Things to be able to answer
- Why delta hedging does not remove volatility risk (it removes direction, not gamma exposure).
- Which hedge vol to use, and the trade-off: hedging at implied gives a smoother daily P&L
  (mark-to-market against implied), hedging at realised gives a certain total if you know it.
- Why VIX overstates at-the-money implied vol (it integrates over all strikes, and the skew makes
  out-of-the-money puts expensive).
- What is missing from the backtest: bid-ask on the options, hedging costs, the skew.
