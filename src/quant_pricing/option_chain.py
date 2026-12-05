"""An option chain at one moment: the input to the market surface builder (``vol_surface``).

The engine fetches no option data; chains are built in code (tests and synthetic studies).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np

from quant_pricing.paths import FloatArray

MS_PER_YEAR = 365.0 * 24 * 3600 * 1000


@dataclass(frozen=True)
class ChainSnapshot:
    """Every option on one underlying at one moment, one array entry per instrument.

    Prices (bid, ask, mark) are quoted as a fraction of the expiry's forward (an inverse
    quote), NaN where there is no quote; the price in currency is price x forward. mark_iv is
    a decimal (0.55 for 55%). expiry_ms and taken_at_ms are Unix milliseconds.
    """

    currency: str
    taken_at_ms: int
    names: np.ndarray
    expiry_ms: np.ndarray
    strike: FloatArray
    is_call: np.ndarray
    bid: FloatArray
    ask: FloatArray
    mark: FloatArray
    mark_iv: FloatArray
    forward: FloatArray
    open_interest: FloatArray

    @property
    def expiry(self) -> FloatArray:
        """Years from the snapshot to each expiry (ACT/365)."""
        return np.asarray((self.expiry_ms - self.taken_at_ms) / MS_PER_YEAR, dtype=float)

    @property
    def taken_at(self) -> dt.datetime:
        return dt.datetime.fromtimestamp(self.taken_at_ms / 1000, tz=dt.UTC)
