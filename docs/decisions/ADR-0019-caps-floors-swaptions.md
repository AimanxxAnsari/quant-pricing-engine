# ADR-0019: Caps, floors and swaptions on the OIS curve

- **Date:** 2026-11-30
- **Status:** accepted

## Context
Step 4.5 of S4: caps and floors with Black-76 and Bachelier, European swaptions, and parity
checks. Caps now reference compounded overnight rates (SONIA, SOFR), which are only known at
the end of each period, not term rates fixed at the start.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Caplet timing | In arrears, variance to t_s + tau / 3 (chosen) | The market's SONIA caplet; Lyashenko and Mercurio's constant-vol result; first period still has time value | Assumes constant vol over the period |
| Caplet timing | Fixed at the start (LIBOR-style) | Classic textbook caplet | Wrong for compounded RFRs; kept as an option for comparison |
| Model | Black-76 and Bachelier, both (chosen) | Black is the textbook; Bachelier handles low or negative rates and is how rate vols are quoted now | Two vol conventions to label |
| Model | Shifted Black | Common in EUR | Another parameter; not needed for this curve |
| Vols | One illustrative normal vol (chosen) | No free SONIA option quotes; the study is about models | Cannot be checked against a market |
| Swaption | Annuity numeraire on the forward swap rate, no settlement lag (chosen) | Standard; equal to QuantLib's engines | Physical vs cash settlement not modelled |

## Decision
`rates/options.py` (`Caplet`, `CapFloor`, `Swaption`, `VolModel`, flat implied vols);
`studies/rates_options_study.py`.

## Consequences
- Cap - floor equals the payer swap and payer - receiver equals the forward swap to 1e-12 per
  unit notional; swaptions equal QuantLib's Black and Bachelier engines to 1e-10 relative.
- A first SONIA caplet starting today has value in arrears (zero fixed at the start); over a
  5-year cap the in-arrears value is about 2% higher at the money (study).
