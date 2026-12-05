# ADR-0016: Rates conventions: day counts, calendars and schedules

- **Date:** 2026-11-29
- **Status:** accepted

## Context
Step 4.1 of S4 (scope decided in the S4 brainstorm): curves, swaps and rates options need real
day counts, holiday calendars, business-day rules and coupon schedules. Errors here move every
price by basis points, which is the size of the effects S4 measures.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Calendars | Rule-based with listed one-offs (chosen) | Works for any year; testable against published lists | One-offs must be added by hand when announced |
| Calendars | Download gov.uk's JSON at run time | Always current | Covers only a few years; network in pricing code |
| Calendars | QuantLib's calendars | Mature | A dependency in the library itself; the brainstorm chose QuantLib for tests only |
| US calendar | Federal Reserve (chosen) | SOFR fixes on Fed business days | Differs slightly from SIFMA's bond-market calendar (early closes, Good Friday) |
| Schedules | Backward from maturity, short front stub (chosen) | Market standard for swaps | Long stubs and front-dated rolls not built |
| Cross-check | QuantLib-Python 1.44 in tests only (chosen; approved by the user after a permission check first blocked it) | Independent of our code | A large test dependency |

## Decision
`rates/daycount.py`, `rates/calendars.py`, `rates/schedule.py`; tests against ISDA's ACT/ACT
example, gov.uk's bank holidays, the Fed's 2024 holidays and hand-worked schedules.

## Consequences
- The UK calendar matched gov.uk's list for 2019 to 2028 exactly (83 holidays), and both
  calendars match QuantLib (UK settlement, US Federal Reserve) on every day from 1990 to 2040.
- Day counts match QuantLib to 1e-14 on random dates. Note: QuantLib's `Thirty360.ISDA` is the
  30E/360 ISDA variant; our 30/360 is the bond basis (`Thirty360.BondBasis`).
- The QuantLib check found one error: Martin Luther King Day was dated from 1998 (the NYSE's
  first closing) instead of 1986 (the first federal observance). Fixed.
- A future one-off UK holiday needs a one-line addition; the test against published dates will
  catch it when the list is refreshed.
