"""Heston calibration through the grid surrogate (Horvath, Muguruza and Tomas 2021).

Least squares on the surrogate's grid instead of on COS prices: each evaluation is one
forward pass. The parameters are bounded by the surrogate's training box, because outside it
the network has no data (see the Black-Scholes study for how fast errors grow there).

``target`` is a full grid of implied vols (``GRID_T`` x ``GRID_X``, flattened) and ``mask``
selects the points to fit, so market data only need to cover part of the grid.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.optimize import least_squares

from quant_pricing.errors import ConvergenceError, InvalidParameterError
from quant_pricing.heston import HestonParams
from quant_pricing.ml.heston_surrogate import GRID_T, GRID_X, ParamBox
from quant_pricing.paths import FloatArray

GRID_SIZE = len(GRID_T) * len(GRID_X)


class GridModel(Protocol):
    """Anything that maps parameters (n, 5) to grid vols (n, GRID_SIZE): the surrogate, or an
    exact pricer wrapped the same way (used to test the calibration itself)."""

    def vols(self, params: FloatArray) -> FloatArray: ...


@dataclass(frozen=True)
class SurrogateFit:
    params: HestonParams
    rmse_vol_pts: float  # surrogate against the target on the masked points
    evaluations: int  # forward passes, all starts
    seconds: float


def default_starts(box: ParamBox, n: int = 4, seed: int = 0) -> list[HestonParams]:
    """The box's centre and ``n - 1`` random points in it."""
    centre = 0.5 * (box.lower + box.upper)
    rows = [centre, *box.sample(n - 1, seed)] if n > 1 else [centre]
    return [HestonParams(*(float(v) for v in r)) for r in rows]


def calibrate_surrogate(sur: GridModel, target: FloatArray, mask: np.ndarray, box: ParamBox,
                        starts: list[HestonParams] | None = None) -> SurrogateFit:  # fmt: skip
    t_vol, m = np.asarray(target, dtype=float), np.asarray(mask, dtype=bool)
    if t_vol.shape != (GRID_SIZE,) or m.shape != (GRID_SIZE,) or m.sum() < 5:
        raise InvalidParameterError("target and mask need the grid's size, with 5+ points")
    if not np.all(np.isfinite(t_vol[m])):
        raise InvalidParameterError("target vols must be finite where the mask is set")

    def residual(x: FloatArray) -> FloatArray:
        out: FloatArray = sur.vols(x)[0][m] - t_vol[m]
        return out

    t0 = time.perf_counter()
    best, evaluations = None, 0
    for s in starts or default_starts(box):
        x0 = np.clip(np.array(s.as_tuple()), box.lower, box.upper)
        res = least_squares(residual, x0, bounds=(box.lower, box.upper), x_scale="jac",
                            xtol=1e-12, ftol=1e-12, gtol=1e-12)  # fmt: skip
        evaluations += int(res.nfev) * (1 + len(x0))  # finite-difference Jacobians included
        if best is None or res.cost < best.cost:
            best = res
    if best is None or not best.success:
        raise ConvergenceError("surrogate calibration failed")
    rmse = float(100 * np.sqrt(np.mean(best.fun**2)))
    params = HestonParams(*(float(v) for v in best.x))
    return SurrogateFit(params, rmse, evaluations, time.perf_counter() - t0)
