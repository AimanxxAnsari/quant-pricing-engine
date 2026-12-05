# ADR-0009: Market data and implied vols for the volatility-surface work (S3)

- **Date:** 2026-11-29
- **Status:** accepted; superseded by [ADR-0031](ADR-0031-public-data-only.md): the Deribit loaders were removed; the chain type moved to `option_chain`

## Context
S3 fits volatility models (SVI, SSVI, Heston, SABR, Dupire) to a real market. That needs a full
option chain at one moment, free and without an account, plus a way to turn thousands of quotes
into implied vols quickly and correctly.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Data | Deribit public API, live snapshot of BTC and ETH (chosen, by the user) | Free, no key, every option at one moment with bid, ask, mark, mark IV and the forward per expiry | Live: results change with each snapshot; crypto, not equity |
| Data | Plus Deribit option trades from history.deribit.com (chosen, by the user, used in step 3f) | Free history, each trade with its IV, so DVOL can be rebuilt over months | Trades are sparse compared with quotes |
| Data | Tardis.dev free first-of-month files | Historical full chains at fixed dates | 4.5 GB a day compressed, and the free download allowance was used up when checked (2026-11-29) |
| Data | CBOE delayed SPX quotes | Equity index options | Terms of use not checked; one moment only, no history |
| Pricing convention | Black-76 on Deribit's forward per expiry, no discounting, USD price = coin price x forward (chosen) | Matches how Deribit computes mark_iv, checked against it | Ignores the tiny difference between futures and forwards |
| Forward | Deribit's `underlying_price` (chosen), with the put-call parity forward as a check | Same forward Deribit uses | Parity alone is noisy on wide quotes |
| Which quotes | Out of the money only, two-sided, spread at most half the mid, at least a day to expiry (chosen) | One vol per strike, from the more precise side; each rejection counted | Drops information in in-the-money quotes |
| Implied vol solver | Vectorised Newton in log price with a bisection bracket (chosen) | Every quote converges; 20,000 options in about 35 ms; accurate to 1e-13 out of the money. The bracket answers ADR-0003's reason for rejecting plain Newton (it can leave the valid range) | Slower than Jaeckel's "Let's be rational" |
| Implied vol solver | Scalar Brent per quote | Already in the package | About 1 ms a quote, too slow inside calibration loops |

## Decision
- `deribit.py` fetches `public/get_book_summary_by_currency?kind=option`, caches the raw JSON in
  the git-ignored `data/raw/deribit/` with the snapshot time in the file name, and parses it
  into a `ChainSnapshot` (arrays, one entry per option).
- `vol_surface.py` cleans the quotes, counts every rejection by reason, and computes bid, ask
  and mid vols with `implied_vol.black76_implied_vol`.
- `studies/deribit_surface_study.py` writes statistics only (counts, forwards, ATM vols, the
  convention checks) to `reports/deribit_surface.json` with the raw files' SHA-256, never the
  quotes themselves.

## Consequences
- [Result withdrawn on 2026-12-05: it came from Deribit data, whose terms limit market data and derived data to personal use. See the README, Data sources and terms.]
- Results move with the market; the README names the snapshot time and files, and reproduces
  with `--fetch` and no key.
- Tests never touch the network: they build Deribit-shaped payloads from a known smile and check
  the pipeline recovers it to 1e-10.
