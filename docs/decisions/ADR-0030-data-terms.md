# ADR-0030: follow each data source's terms

- **Date:** 2026-12-05
- **Status:** accepted; superseded by [ADR-0031](ADR-0031-public-data-only.md): restricted sources are now removed entirely, not kept private

## Context
An audit of every source this repo downloads, against its current terms:

- Tiingo's Terms of Use (updated 3 December 2026): on the free Starter plan, no persistent
  storage of Tiingo data or of anything derived from it, no published analysis except
  qualifying derived products, and no predictive models or backtests shared with others.
- FRED: series owned by third parties need the owner's permission beyond personal use; CBOE
  owns VIX. Apps must show "This product uses the FRED API but is not endorsed or certified by
  the Federal Reserve Bank of St. Louis".
- Deribit's Terms of Service: "The use of Market Data and/or Derived Data is for personal use
  only."
- U.S. Treasury yield curves: public domain. Bank of England curves and SONIA: Open Government
  Licence v3.0 with a set attribution.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Tiingo and VIX | Withdraw the SPY study; the Tiingo loader refuses to run (chosen) | Complies with the free plan; trade logic kept and tested | The study is gone until a source that allows publication is found |
| Tiingo | Buy an enterprise licence | Keeps the study | From $250 a month; not justified for a portfolio project |
| Deribit | Run locally into a git-ignored `private/` folder; publish nothing derived (chosen) | Personal use, as the terms allow; code and synthetic tests stay public | The S3 market results leave the README |
| Deribit | Ask Deribit for written permission | Could restore the results | Unknown answer; can be done later, then the results return |
| Attribution | A "Data sources and terms" README section with the FRED notice and the OGL statement (chosen) | Required by both | None |

## Decision
`data.tiingo` raises `DataTermsError`; `reporting.private_root` and `inject_private` send the
Deribit studies (surface, fits, DVOL rebuild, autocallable, and the Deribit part of the ML
calibration) to `private/`; their committed reports, figures and README sections are removed,
and docs no longer quote their results. Git history still holds the earlier versions.

## Consequences
- The public README shows synthetic results, the Treasury and Bank of England rates work, and
  methods; every number in it can be republished under its source's terms.
- `make deribit` and `make dvol` still work and write to `private/`.
