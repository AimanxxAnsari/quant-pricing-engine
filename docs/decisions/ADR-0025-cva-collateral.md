# ADR-0025: CVA, netting and variation margin

- **Date:** 2026-12-01
- **Status:** accepted

## Context
Step 5.5 of S5: CVA from the exposure engine (ADR-0024), with netting and a collateral
agreement, on a synthetic counterparty.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Credit | Flat hazard from a CDS spread by the credit triangle, synthetic 100 bp, 40% recovery (chosen) | No free CDS data; transparent | No term structure of credit |
| Dependence | Default independent of rates (chosen) | Standard first model; CVA = sum of EE x default probability | No wrong-way risk (out of scope, agreed) |
| CVA sum | Per path over every exposure date, payment dates included (chosen) | Resolves the saw-tooth; gives a standard error | Grid choice matters (stated) |
| Collateral | Two-way variation margin, symmetric threshold, margin period of risk, classical model (chosen) | The standard textbook CSA; limits are exact | Ignores trade flows inside the margin period (spikes after payments; Andersen, Pykhtin and Sokol's advanced model would add them) |
| Collateral | Minimum transfer amount, initial margin | More realistic | Not needed to show the mechanism |
| Grid | Exposure dates plus each date minus the margin period; exposure measured only at the exposure dates (chosen) | Collateral calls are simulated exactly | First draft measured exposure at the lag points too, which needed lags of lags; fixed before commit |

## Decision
`xva/cva.py` (`Credit`, `Csa`, `with_lags`, `collateralised`, `cva`, `cva_from_profile`);
`studies/cva_study.py`.

## Consequences
- Monte Carlo CVA equals the semi-analytic CVA from exact Jamshidian swaptions on the reset
  dates (difference 0.02 standard errors in the study); a zero threshold with no margin
  period gives exactly zero exposure; no threshold equals no collateral; netting never raises
  CVA.
- Study: the 10-year payer's CVA is 3.1 bp a year running; netting cuts the set's CVA by 24%;
  a zero threshold with a 2-week margin period leaves 10% of it.
- With a two-way CSA, collateral posted is itself at risk, so CVA need not fall with every
  threshold or margin-period change; tests check limits, not monotonicity.
