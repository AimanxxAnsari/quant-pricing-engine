"""Market implied-volatility surface: clean the quotes, back out bid, ask and mid vols.

Input is a ``ChainSnapshot`` (one underlying, one moment). For each expiry the forward is the
chain's own, and prices quoted as a fraction of the forward are converted to currency by
multiplying by it (see ``option_chain``). Vols are Black-76 with no discounting.

Cleaning keeps a quote only if all of these hold, and counts each rejection by its first
failing reason, so the report can say what was thrown away and why:

1. both a bid and an ask (``no two-sided quote``);
2. bid <= ask (``crossed``);
3. at least ``min_expiry_days`` to expiry (``too close to expiry``): the last day before expiry
   is dominated by tick size and the 08:00 UTC settlement average;
4. out of the money: calls at or above the forward, puts below (``in the money``). In-the-money
   prices are mostly intrinsic value, so their vols are noisy, and each strike then has one
   vol, not two;
5. (ask - bid) / mid at most ``max_relative_spread`` (``spread too wide``);
6. a bid vol and an ask vol exist (``price outside no-arbitrage bounds``): for example a bid
   at or below intrinsic value.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np

from quant_pricing.errors import InvalidParameterError
from quant_pricing.implied_vol import black76_implied_vol
from quant_pricing.option_chain import ChainSnapshot
from quant_pricing.paths import FloatArray

DAYS_PER_YEAR = 365.0


@dataclass(frozen=True)
class QuoteFilter:
    """Thresholds for keeping a quote (the module docstring explains each one)."""

    min_expiry_days: float = 1.0
    max_relative_spread: float = 0.5

    def __post_init__(self) -> None:
        if self.min_expiry_days < 0 or self.max_relative_spread <= 0:
            raise InvalidParameterError("min_expiry_days >= 0 and max_relative_spread > 0")


@dataclass(frozen=True)
class SurfaceQuotes:
    """The kept quotes, one entry each. expiry in years; forward and strike in USD; vols are
    decimals. log_moneyness k = ln(K / F). ``rejected`` counts dropped quotes by reason."""

    currency: str
    taken_at_ms: int
    names: np.ndarray
    expiry_ms: np.ndarray
    expiry: FloatArray
    forward: FloatArray
    strike: FloatArray
    is_call: np.ndarray
    iv_bid: FloatArray
    iv_ask: FloatArray
    iv_mid: FloatArray
    mark_iv: FloatArray
    rejected: dict[str, int] = field(default_factory=dict)

    @property
    def log_moneyness(self) -> FloatArray:
        return np.asarray(np.log(self.strike / self.forward), dtype=float)

    @property
    def total_variance(self) -> FloatArray:
        """w = sigma_mid^2 T, the quantity SVI fits."""
        return np.asarray(self.iv_mid**2 * self.expiry, dtype=float)

    def expiries(self) -> np.ndarray:
        """Distinct expiries (Unix ms), earliest first."""
        return np.unique(self.expiry_ms)

    def slice(self, expiry_ms: int) -> SurfaceQuotes:
        """The quotes for one expiry, sorted by strike."""
        idx = np.flatnonzero(self.expiry_ms == expiry_ms)
        idx = idx[np.argsort(self.strike[idx])]
        return replace(self, **{n: getattr(self, n)[idx] for n in _ARRAYS}, rejected={})


_ARRAYS = (
    "names",
    "expiry_ms",
    "expiry",
    "forward",
    "strike",
    "is_call",
    "iv_bid",
    "iv_ask",
    "iv_mid",
    "mark_iv",
)


def build_surface(chain: ChainSnapshot, flt: QuoteFilter | None = None) -> SurfaceQuotes:
    """Clean ``chain`` and compute bid, ask and mid implied vols for the quotes kept."""
    flt = flt or QuoteFilter()
    t, f, k, call = chain.expiry, chain.forward, chain.strike, chain.is_call
    mid = 0.5 * (chain.bid + chain.ask)
    with np.errstate(invalid="ignore", divide="ignore"):
        checks = [
            ("no two-sided quote", (chain.bid > 0) & (chain.ask > 0)),
            ("crossed", chain.bid <= chain.ask),
            ("too close to expiry", t * DAYS_PER_YEAR >= flt.min_expiry_days),
            ("in the money", call == (k >= f)),
            ("spread too wide", (chain.ask - chain.bid) / mid <= flt.max_relative_spread),
        ]
    keep = np.ones(t.shape, dtype=bool)
    rejected: Counter[str] = Counter()
    for reason, ok in checks:
        rejected[reason] = int(np.sum(keep & ~ok))
        keep &= ok
    idx = np.flatnonzero(keep)
    vols = [
        black76_implied_vol(p[idx] * f[idx], f[idx], k[idx], t[idx], call[idx], strict=False)
        for p in (chain.bid, chain.ask, mid)
    ]
    priced = np.isfinite(vols[0]) & np.isfinite(vols[1]) & np.isfinite(vols[2])
    rejected["price outside no-arbitrage bounds"] = int(np.sum(~priced))
    idx, vols = idx[priced], [v[priced] for v in vols]
    return SurfaceQuotes(
        currency=chain.currency,
        taken_at_ms=chain.taken_at_ms,
        names=chain.names[idx],
        expiry_ms=chain.expiry_ms[idx],
        expiry=t[idx],
        forward=f[idx],
        strike=k[idx],
        is_call=call[idx],
        iv_bid=vols[0],
        iv_ask=vols[1],
        iv_mid=vols[2],
        mark_iv=chain.mark_iv[idx],
        rejected=dict(rejected),
    )


def atm_vol(quotes: SurfaceQuotes) -> float:
    """At-the-money mid vol of one expiry slice: linear in k between the two strikes on either
    side of the forward. NaN if the slice has no strikes on both sides."""
    k, v = quotes.log_moneyness, quotes.iv_mid
    below, above = k[k < 0], k[k >= 0]
    if below.size == 0 or above.size == 0:
        return float("nan")
    i, j = np.flatnonzero(k == below.max())[0], np.flatnonzero(k == above.min())[0]
    if k[j] == 0:
        return float(v[j])
    w = -k[i] / (k[j] - k[i])
    return float((1 - w) * v[i] + w * v[j])


def parity_forward(chain: ChainSnapshot, expiry_ms: int, strikes: int = 4) -> float:
    """Forward implied by put-call parity on mid prices, from the ``strikes`` strikes nearest
    the chain's forward that have two-sided calls and puts. NaN if there are none.

    In coins, with no discounting, c - p = (F - K) / F, so F = K / (1 - (c - p)). The median
    over strikes is the estimate. A check on the chain's own forward, not used for pricing.
    """
    sel = (chain.expiry_ms == expiry_ms) & (chain.bid > 0) & (chain.ask > 0)
    mid = 0.5 * (chain.bid + chain.ask)
    calls = dict(zip(chain.strike[sel & chain.is_call], mid[sel & chain.is_call], strict=True))
    puts = dict(zip(chain.strike[sel & ~chain.is_call], mid[sel & ~chain.is_call], strict=True))
    both = sorted(set(calls) & set(puts))
    if not both:
        return float("nan")
    f0 = float(np.median(chain.forward[chain.expiry_ms == expiry_ms]))
    nearest = sorted(both, key=lambda k: abs(k - f0))[:strikes]
    return float(np.median([k / (1.0 - (calls[k] - puts[k])) for k in nearest]))
