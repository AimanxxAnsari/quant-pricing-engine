# ADR-0031: public data only

- **Date:** 2026-12-05
- **Status:** accepted (supersedes ADR-0030)

## Context
ADR-0030 withdrew results whose data terms did not allow publication and kept Deribit runs in
a private folder. The decision since: steer clear of restricted sources entirely, and use only
public data or synthetic data.

## Options considered
| Option | For | Against |
|---|---|---|
| Remove the Deribit, DVOL, SPY and VIX code and data; rebuild what can be on synthetic data (chosen) | No use of restricted data at all, not even privately; every result reproducible from a clean clone | The engine shows no market option data |
| Keep Deribit runs private (ADR-0030) | Market examples for personal study | Still uses a source with restrictive terms |
| Ask providers for permission | Could restore market results | Not wanted |

## Decision
- Removed: `deribit`, `deribit_history`, the Deribit surface, fit, Heston, SABR and local-vol
  studies, `dvol_study`, `spy_hedge_study`, the Tiingo and FRED loaders, the private folder.
- `ChainSnapshot` moved to `option_chain` (inverse quotes, built in code); the surface builder
  and fits are tested on synthetic chains priced from known smiles.
- The autocallable study now runs on the local-vol study's known SSVI surface, with Heston
  calibrated to it by COS; it is back in `make report` and the README.
- The ML calibration and the Heston surrogate studies are synthetic only.
- Public data still used: U.S. Treasury yield curves (public domain) and Bank of England SONIA
  curves (Open Government Licence), credited in the README.

## Consequences
- Every number in the README comes from synthetic data or public data, and reproduces.
- Earlier versions remain in git history.
