"""A grid-based Heston surrogate (Horvath, Muguruza and Tomas 2021).

The network maps the five Heston parameters to Black-76 implied vols on a fixed grid of
expiries and strikes, so one forward pass gives the whole surface and calibration can fit the
network instead of the pricer. Training data come from the C++ COS pricer.

Grid: expiries ``GRID_T`` (1 month to 2 years); at each, 11 strikes at log-moneyness
k = 0.5 x sqrt(T) for x in [-2, 2], i.e. +-2 standard deviations at a 50% vol (crypto-like).
Forward 1, rates 0 (prices in forward terms).

Parameter box (``ParamBox``) covers the S3 BTC and ETH calibrations, whose vol of vol sits at
the calibration bound of 6. Parameter sets whose grid has a price COS cannot turn into a vol
(an out-of-the-money price below what COS resolves) are dropped and counted.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from quant_pricing.cpp import heston_cos_prices
from quant_pricing.errors import ConvergenceError, InvalidParameterError
from quant_pricing.heston import Heston, HestonParams
from quant_pricing.implied_vol import black76_implied_vol
from quant_pricing.ml.net import DTYPE, Mlp
from quant_pricing.paths import FloatArray

GRID_T = (1 / 12, 2 / 12, 3 / 12, 6 / 12, 9 / 12, 1.0, 1.5, 2.0)
GRID_X = tuple(float(x) for x in np.linspace(-2.0, 2.0, 11))
NAMES = ("v0", "kappa", "theta", "xi", "rho")


def grid_log_moneyness(t: float) -> FloatArray:
    out: FloatArray = 0.5 * np.array(GRID_X) * np.sqrt(t)
    return out


@dataclass(frozen=True)
class ParamBox:
    v0: tuple[float, float] = (0.05, 0.8)
    kappa: tuple[float, float] = (0.5, 20.0)
    theta: tuple[float, float] = (0.05, 0.8)
    xi: tuple[float, float] = (0.3, 6.0)
    rho: tuple[float, float] = (-0.9, 0.3)

    def __post_init__(self) -> None:
        for name in NAMES:
            lo, hi = getattr(self, name)
            if not lo < hi:
                raise InvalidParameterError(f"{name}: need low < high")

    @property
    def lower(self) -> FloatArray:
        return np.array([getattr(self, n)[0] for n in NAMES])

    @property
    def upper(self) -> FloatArray:
        return np.array([getattr(self, n)[1] for n in NAMES])

    def sample(self, n: int, seed: int) -> FloatArray:
        u = np.random.default_rng(seed).random((n, len(NAMES)))
        out: FloatArray = self.lower + u * (self.upper - self.lower)
        return out


def vol_grid(p: HestonParams) -> FloatArray:
    """Implied vols on the grid, flattened expiry by expiry (len(GRID_T) x len(GRID_X)); NaN
    where a price has no vol. Raises ConvergenceError where COS refuses (it would need too
    many terms)."""
    model = Heston(1.0, 0.0, p)
    rows = []
    for t in GRID_T:
        k = np.exp(grid_log_moneyness(t))
        price = heston_cos_prices(model, k, t, k >= 1.0)
        rows.append(black76_implied_vol(price, 1.0, k, t, k >= 1.0, strict=False))
    return np.concatenate(rows)


def _priced(row: FloatArray) -> tuple[FloatArray | None, str]:
    try:
        v = vol_grid(HestonParams(*row))
    except ConvergenceError:
        return None, "cos"
    return (v, "") if np.all(np.isfinite(v)) else (None, "vol")


@dataclass(frozen=True)
class Dataset:
    params: FloatArray  # (n, 5), only the sets whose whole grid priced
    vols: FloatArray  # (n, len(GRID_T) * len(GRID_X))
    no_vol: int  # sets dropped: some grid price had no implied vol
    cos_refused: int  # sets dropped: COS would have needed too many terms


def dataset(box: ParamBox, n: int, seed: int, cache: Path | None = None) -> Dataset:
    """n parameter sets from ``box`` priced on the grid; cached as .npz in ``cache`` (keyed by
    the box, n and seed) so a study can be rerun without repricing."""
    if n < 1:
        raise InvalidParameterError("need at least one parameter set")
    key = hashlib.sha256(json.dumps([asdict(box), n, seed, GRID_T, GRID_X]).encode()).hexdigest()
    path = None if cache is None else cache / f"heston_grid_{key[:16]}.npz"
    if path is not None and path.exists():
        z = np.load(path)
        return Dataset(z["params"], z["vols"], int(z["no_vol"]), int(z["cos_refused"]))
    params = box.sample(n, seed)
    priced = [_priced(row) for row in params]
    keep = [v is not None for v, _ in priced]
    vols = np.array([v for v, _ in priced if v is not None]).reshape(-1, len(GRID_T) * len(GRID_X))
    out = Dataset(params[keep], vols, sum(r == "vol" for _, r in priced),
                  sum(r == "cos" for _, r in priced))  # fmt: skip
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, params=out.params, vols=out.vols, no_vol=out.no_vol,
                 cos_refused=out.cos_refused)  # fmt: skip
    return out


@dataclass(frozen=True)
class Surrogate:
    """A trained network with numpy in, numpy out: parameters (n, 5) -> vols (n, grid)."""

    model: Mlp

    def vols(self, params: FloatArray) -> FloatArray:
        x = torch.as_tensor(np.atleast_2d(params), dtype=DTYPE)
        with torch.no_grad():
            out: FloatArray = self.model(x).numpy()
        return out
