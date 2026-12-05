"""The market surface builder on synthetic option chains priced from a known smile."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pytest

from quant_pricing import Black76, OptionKind, VanillaOption
from quant_pricing.analytic import AnalyticEngine
from quant_pricing.option_chain import ChainSnapshot
from quant_pricing.vol_surface import QuoteFilter, atm_vol, build_surface, parity_forward

NOW = dt.datetime(2026, 11, 29, 12, 0, tzinfo=dt.UTC)
NOW_MS = int(NOW.timestamp() * 1000)


def _b76(f: float, k: float, t: float, vol: float, call: bool) -> float:
    kind = OptionKind.CALL if call else OptionKind.PUT
    return AnalyticEngine().price(VanillaOption(kind, k, t), Black76(forward=f, rate=0.0, vol=vol))


def _smile(k: float, days: float) -> float:
    return 0.5 + 0.25 * k**2 / math.sqrt(days / 30) - 0.05 * k


def synthetic_chain(spot: float = 60000.0, days: tuple[int, ...] = (7, 30, 90)) -> ChainSnapshot:
    """A chain priced from a known smile: mid = the model price, quoted as a fraction of the
    forward, bid and ask 1% either side."""
    rows = []
    for d in days:
        expiry = NOW + dt.timedelta(days=d)
        t = (expiry - NOW).total_seconds() / (365 * 86400)
        f = spot * math.exp(0.05 * t)
        for k in np.round(f * np.exp(np.linspace(-0.6, 0.6, 13)), -2):
            for call in (True, False):
                vol = _smile(math.log(k / f), t * 365)
                frac = _b76(f, float(k), t, vol, call) / f
                name = f"X-{d}D-{int(k)}-{'C' if call else 'P'}"
                ms = int(expiry.timestamp() * 1000)
                rows.append((name, ms, float(k), call, frac, round(vol, 4), f))
    cols = list(zip(*rows, strict=True))
    mid = np.array(cols[4], dtype=float)
    return ChainSnapshot(
        currency="X", taken_at_ms=NOW_MS, names=np.array(cols[0]), expiry_ms=np.array(cols[1]),
        strike=np.array(cols[2], dtype=float), is_call=np.array(cols[3]), bid=mid * 0.99,
        ask=mid * 1.01, mark=mid, mark_iv=np.array(cols[5], dtype=float),
        forward=np.array(cols[6], dtype=float), open_interest=np.ones(len(rows)),
    )  # fmt: skip


def test_surface_recovers_the_smile_it_was_priced_from() -> None:
    chain = synthetic_chain()
    surf = build_surface(chain)
    assert surf.rejected["in the money"] == len(chain.names) // 2
    expected = [_smile(k, t * 365) for k, t in zip(surf.log_moneyness, surf.expiry, strict=True)]
    np.testing.assert_allclose(surf.iv_mid, expected, rtol=0, atol=1e-10)
    np.testing.assert_allclose(surf.iv_mid, surf.mark_iv, atol=5e-5)  # mark_iv is rounded
    assert np.all(surf.iv_bid < surf.iv_mid) and np.all(surf.iv_mid < surf.iv_ask)
    np.testing.assert_allclose(surf.total_variance, surf.iv_mid**2 * surf.expiry)


def test_cleaning_rules_count_each_rejection_once() -> None:
    chain = synthetic_chain(days=(30,))
    otm = np.flatnonzero(chain.is_call == (chain.strike >= chain.forward))
    chain.bid[otm[0]] = np.nan  # no two-sided quote
    chain.bid[otm[1]], chain.ask[otm[1]] = 0.02, 0.01  # crossed
    chain.bid[otm[2]] = chain.ask[otm[2]] * 0.2  # spread too wide
    chain.bid[otm[3]] = chain.ask[otm[3]] = 5.0  # above the no-arbitrage bound
    surf = build_surface(chain)
    r = surf.rejected
    assert (r["no two-sided quote"], r["crossed"], r["spread too wide"]) == (1, 1, 1)
    assert r["price outside no-arbitrage bounds"] == 1
    assert len(surf.names) == len(otm) - 4
    short = build_surface(chain, QuoteFilter(min_expiry_days=40))
    assert short.rejected["too close to expiry"] == len(chain.names) - 2  # 2 had no quote


def test_parity_forward_and_atm_vol() -> None:
    chain = synthetic_chain()
    surf = build_surface(chain)
    for e in surf.expiries():
        sl = surf.slice(int(e))
        assert parity_forward(chain, int(e)) == pytest.approx(sl.forward[0], rel=1e-12)
        # linear interpolation across a convex smile: a little above the true ATM vol
        assert 0 < atm_vol(sl) - _smile(0.0, sl.expiry[0] * 365) < 5e-3
