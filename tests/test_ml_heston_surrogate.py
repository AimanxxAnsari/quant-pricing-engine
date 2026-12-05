"""Heston grid surrogate data: the C++ grid equals the Python COS pricer, the dataset is
deterministic and cached, refusals are counted, and a trained surrogate returns the grid
shape. Skipped without the ``ml`` group."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from quant_pricing.errors import InvalidParameterError  # noqa: E402
from quant_pricing.heston import Heston, HestonParams, cos_prices  # noqa: E402
from quant_pricing.implied_vol import black76_implied_vol  # noqa: E402
from quant_pricing.ml.heston_surrogate import (  # noqa: E402
    GRID_T,
    GRID_X,
    ParamBox,
    Surrogate,
    dataset,
    grid_log_moneyness,
    vol_grid,
)
from quant_pricing.ml.net import DTYPE, TrainConfig, fit  # noqa: E402

BTC_LIKE = HestonParams(0.34, 13.5, 0.277, 6.0, -0.38)


def test_grid_matches_the_python_cos_pricer() -> None:
    got = vol_grid(BTC_LIKE).reshape(len(GRID_T), len(GRID_X))
    for i, t in enumerate(GRID_T):
        k = np.exp(grid_log_moneyness(t))
        price = cos_prices(Heston(1.0, 0.0, BTC_LIKE), k, t, k >= 1.0)
        ref = black76_implied_vol(price, 1.0, k, t, k >= 1.0, strict=False)
        assert np.allclose(got[i], ref, rtol=0, atol=1e-9)


def test_flat_variance_gives_a_nearly_flat_surface() -> None:
    # tiny vol of vol and v0 = theta: Heston is close to Black-Scholes at sqrt(theta)
    v = vol_grid(HestonParams(0.09, 2.0, 0.09, 1e-3, 0.0))
    assert np.allclose(v, 0.3, atol=1e-3)


def test_dataset_is_deterministic_and_cached(tmp_path: Path) -> None:
    box = ParamBox()
    a = dataset(box, 40, 3, tmp_path)
    assert len(list(tmp_path.glob("heston_grid_*.npz"))) == 1
    b = dataset(box, 40, 3, tmp_path)  # from the cache
    c = dataset(box, 40, 3)  # recomputed
    assert np.array_equal(a.params, b.params) and np.array_equal(a.vols, c.vols)
    assert a.params.shape[0] + a.no_vol + a.cos_refused == 40
    assert a.vols.shape == (a.params.shape[0], len(GRID_T) * len(GRID_X))


def test_surrogate_returns_the_grid_shape() -> None:
    d = dataset(ParamBox(), 64, 4)
    x = torch.as_tensor(d.params, dtype=DTYPE)
    y = torch.as_tensor(d.vols, dtype=DTYPE)
    model, _ = fit(x, y, TrainConfig(hidden=16, depth=2, steps=20, seed=5))
    out = Surrogate(model).vols(d.params[:3])
    assert out.shape == (3, len(GRID_T) * len(GRID_X)) and np.all(np.isfinite(out))


def test_validation() -> None:
    with pytest.raises(InvalidParameterError):
        ParamBox(rho=(0.5, -0.5))
    with pytest.raises(InvalidParameterError):
        dataset(ParamBox(), 0, 1)
