# Conventions

Every pricer, test and study in this repository uses these. If a function departs from them,
its docstring says so.

| Quantity | Convention |
|---|---|
| Time | Years. Hedging simulations treat each step as an equal slice of time; realised volatility uses 252 trading days a year |
| Interest rates, dividend yields | Continuously compounded, annualised: discount factor exp(-r t) |
| Lognormal volatility | Annualised, as a decimal: 0.2 = 20% a year |
| Normal (Bachelier) volatility | Price units per square root of a year |
| Prices | Currency of the underlying, per one unit of the underlying |
| Forward | Black-Scholes: F = S exp((r - q) t). Black-76 and Bachelier take F directly |
| Option chains (S3) | Inverse quotes: price = quote x the expiry's forward; Black-76 with no discounting; time ACT/365 from the snapshot |
| Random numbers | `numpy.random.Generator` (PCG64) from an explicit seed; Sobol sequences scrambled with a seed |

## Greeks

Derivatives of the price with respect to the model inputs, in natural units:

| Greek | Definition | Unit |
|---|---|---|
| Delta | dV / dS (Black-Scholes) or dV / dF (Black-76, Bachelier) | per unit of underlying |
| Gamma | d2V / dS2 | per unit of underlying squared |
| Vega | dV / d sigma | per 1.00 of volatility (divide by 100 for "per vol point") |
| Theta | dV / dt with calendar time moving forward, so usually negative | per year (divide by 365 for per day) |
| Rho | dV / dr | per 1.00 of rate (divide by 10,000 for per basis point) |

## Edge cases every pricer must handle

- Expiry 0: the intrinsic value.
- Volatility 0: the discounted intrinsic value of the forward.
- Deep in or out of the money: no overflow or negative prices; puts and calls still satisfy
  put-call parity.

## Rates (Track S4)

Code in `quant_pricing.rates`. Dates are `datetime.date`.

| Item | Convention |
|---|---|
| Day counts | ACT/365F (GBP, SONIA), ACT/360 (USD money markets, SOFR), ACT/ACT ICMA (bond coupons, including Treasuries), ACT/ACT ISDA, 30/360 ISDA and 30E/360; 2006 ISDA definitions, section 4.16 |
| UK calendar | England and Wales bank holidays by rule plus listed one-offs; matches gov.uk's published list for 2019 to 2028 and QuantLib's UK settlement calendar for 1990 to 2040 |
| US calendar | Federal Reserve holidays (Martin Luther King Day from 1986, Juneteenth from 2022); a Sunday holiday moves to Monday, a Saturday one does not; matches QuantLib's Federal Reserve calendar for 1990 to 2040 |
| Business days | Modified following by default for swap dates; following, preceding and modified preceding available |
| Schedules | Rolled backward from maturity by whole months, so an odd period is the first (a short front stub); end-of-month rule optional; both unadjusted (for ICMA reference periods) and adjusted dates kept |
| Payment lag | 0 business days (payment on the adjusted accrual end date) unless a function says otherwise |
