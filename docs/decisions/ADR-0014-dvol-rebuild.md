# ADR-0014: Rebuilding a 30-day vol index from Deribit trades

- **Date:** 2026-11-29
- **Status:** accepted; superseded by [ADR-0031](ADR-0031-public-data-only.md): the rebuild and its data were removed; the index maths (`vol_index`) stays

## Context
Step 3f, chosen by the user in the S3 brainstorm: rebuild a VIX-style 30-day index from free
historical data and compare it with Deribit's published DVOL over months. The free API has no
historical order books.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| History | Option trades from history.deribit.com, each with Deribit's mark price and the spot index (chosen) | Free, no key, back to the listing of each option | Only strikes that traded; sparse near 30 days |
| History | get_mark_price_history | Exact marks of the DVOL constituents | Tested: only the last minutes, only live options |
| History | Tardis.dev free files | Full books | Unavailable (ADR-0009) |
| Snapshot | Last trade per option in the 6 hours before 00:00 UTC (chosen) | Enough strikes on most days; marks move little in hours | Stale marks on quiet strikes |
| Snapshot | 1 hour | Fresher | Tested: often too few strikes on the expiries near 30 days |
| Forward | Put-call parity on call and put marks at the same strike, else the spot index (chosen) | Deribit's own forward to good accuracy | Falls back to spot (no basis) when no pair traded |
| Variance | Variance-swap integral on a fine log-strike grid from a smile linear in k (chosen) | Continuous version of the VIX sum | Smile shape between traded strikes assumed |
| Wings | Both: truncate at the last strike (VIX rule) and flat beyond (chosen, both reported) | Shows the trade-off | Two numbers |
| Matching DVOL | Tune the method to minimise the gap | Smaller gap | Fitting the target; rejected |

## Decision
`vol_index.py` (smile, variance-swap vol, 30-day interpolation, parity forward),
`deribit_history.py` (trades with paging and de-duplication, DVOL candles, cached raw),
`studies/dvol_study.py` (`make dvol`). Live data: no reproduction test; the README states the
data-through date. Offline tests cover each step, including a synthetic flat-vol day.

## Consequences (180 days to 2026-11-29)
- [Result withdrawn on 2026-12-05: it came from Deribit data, whose terms limit market data and derived data to personal use. See the README, Data sources and terms.]
- Daily changes: correlation 0.50 to 0.86, best with flat wings.
- [Result withdrawn on 2026-12-05: it came from Deribit data, whose terms limit market data and derived data to personal use. See the README, Data sources and terms.]
- [Result withdrawn on 2026-12-05: it came from Deribit data, whose terms limit market data and derived data to personal use. See the README, Data sources and terms.]
- Raw trades for 180 days take about 100 MB in data/raw (git-ignored).
