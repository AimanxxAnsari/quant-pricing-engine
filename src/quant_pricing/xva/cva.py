"""CVA with netting and variation margin.

**Credit.** A flat hazard rate lambda from a CDS spread s and recovery R by the credit triangle,
lambda = s / (1 - R); survival Q(t) = exp(-lambda t). Default is independent of rates (no
wrong-way risk), so

    CVA = (1 - R) E[ sum_i D(0, t_i) E(t_i) (Q(t_{i-1}) - Q(t_i)) ]

with E(t) the (collateralised) exposure on the simulation grid, which holds every payment
date so the saw-tooth is resolved. The estimator is a mean over paths, so it has a standard
error.

**Variation margin** (two-way CSA, symmetric threshold H, no minimum transfer amount). The
collateral held at t was called on the value one margin period of risk delta earlier, the
last time the counterparty was still paying:

    C(t) = (V(t - delta) - H)^+ - (-V(t - delta) - H)^+,    E(t) = (V(t) - C(t))^+.

H = infinity is no collateral; H = 0 with delta = 0 removes all exposure. Cash flows paid
between t - delta and t are ignored (the "classical" model; the advanced model of Andersen,
Pykhtin and Sokol would add them).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from quant_pricing.errors import InvalidParameterError
from quant_pricing.paths import FloatArray
from quant_pricing.xva.exposure import Paths


@dataclass(frozen=True)
class Credit:
    spread: float  # CDS spread, decimal a year (0.01 = 100 bp)
    recovery: float = 0.4

    def __post_init__(self) -> None:
        if self.spread < 0 or not 0 <= self.recovery < 1:
            raise InvalidParameterError("need spread >= 0 and 0 <= recovery < 1")

    @property
    def hazard(self) -> float:
        return self.spread / (1 - self.recovery)

    def survival(self, t: FloatArray) -> FloatArray:
        out: FloatArray = np.exp(-self.hazard * np.asarray(t, dtype=float))
        return out


@dataclass(frozen=True)
class Csa:
    threshold: float = math.inf
    mpor: float = 0.0  # margin period of risk, years

    def __post_init__(self) -> None:
        if self.threshold < 0 or self.mpor < 0:
            raise InvalidParameterError("threshold and margin period must be non-negative")


@dataclass(frozen=True)
class CvaResult:
    value: float
    std_error: float
    exposure: FloatArray  # E[D(0, t) E(t)] at the CVA times (discounted collateralised EE)


def with_lags(times: FloatArray, mpor: float) -> FloatArray:
    """Simulation grid: 0, the exposure ``times`` and every t - mpor (> 0), sorted, so each
    collateral call date is simulated. Exposure is only measured at ``times``."""
    t = np.asarray(times, dtype=float)
    pts = np.sort(np.concatenate([[0.0], t, t[t > mpor] - mpor]))
    keep = np.r_[True, np.diff(pts) > 1e-12]
    return np.asarray(pts[keep], dtype=float)


def grid_indices(grid: FloatArray, times: FloatArray) -> np.ndarray:
    g, t = np.asarray(grid), np.asarray(times, dtype=float)
    idx = np.minimum(np.searchsorted(g, t - 1e-12), g.size - 1)
    if np.any(np.abs(g[idx] - t) > 1e-9):
        raise InvalidParameterError("times must be on the simulation grid (see with_lags)")
    return idx


def collateralised(values: FloatArray, grid: FloatArray, csa: Csa,
                   times: FloatArray) -> FloatArray:  # fmt: skip
    """Exposure after variation margin at ``times``: shape (paths, len(times))."""
    v = np.asarray(values)
    at = grid_indices(grid, times)
    if math.isinf(csa.threshold):
        out_inf: FloatArray = np.maximum(v[:, at], 0.0)
        return out_inf
    called = v[:, grid_indices(grid, np.maximum(np.asarray(times) - csa.mpor, 0.0))]
    h = csa.threshold
    coll = np.maximum(called - h, 0.0) - np.maximum(-called - h, 0.0)
    out: FloatArray = np.maximum(v[:, at] - coll, 0.0)
    return out


def cva(exposure: FloatArray, sim: Paths, credit: Credit, times: FloatArray) -> CvaResult:
    """CVA from exposure measured at ``times`` (paths x len(times)); each default bucket runs
    from the previous time (0 for the first)."""
    t = np.asarray(times, dtype=float)
    if exposure.shape[1] != t.size or np.any(t <= 0) or np.any(np.diff(t) <= 0):
        raise InvalidParameterError("one exposure column per increasing positive time")
    idx = grid_indices(sim.grid, t)
    q = credit.survival(np.r_[0.0, t])
    dpd = q[:-1] - q[1:]
    disc_exp = np.exp(sim.log_disc[:, idx]) * exposure
    loss = (1 - credit.recovery) * disc_exp @ dpd
    return CvaResult(float(loss.mean()), float(loss.std(ddof=1) / math.sqrt(loss.size)),
                     disc_exp.mean(axis=0))  # fmt: skip


def cva_from_profile(times: FloatArray, discounted_ee: FloatArray, credit: Credit) -> float:
    """CVA from a deterministic discounted-EE profile on ``times`` (same bucketing as ``cva``),
    used with exact swaption values as a semi-analytic check."""
    t = np.asarray(times, dtype=float)
    q = credit.survival(np.r_[0.0, t])
    return float((1 - credit.recovery) * np.dot(np.asarray(discounted_ee), q[:-1] - q[1:]))
