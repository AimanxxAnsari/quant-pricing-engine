"""Calibration through a grid model: with the exact COS grid in place of the network it must
recover the true parameters (so any error in the study belongs to the surrogate), it fits a
partial grid, and it validates its inputs. Skipped without the ``ml`` group."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")

from quant_pricing.errors import InvalidParameterError  # noqa: E402
from quant_pricing.heston import HestonParams  # noqa: E402
from quant_pricing.ml.calibration import GRID_SIZE, calibrate_surrogate  # noqa: E402
from quant_pricing.ml.heston_surrogate import GRID_T, GRID_X, ParamBox, vol_grid  # noqa: E402
from quant_pricing.paths import FloatArray  # noqa: E402

BOX = ParamBox()
TRUE = HestonParams(0.30, 4.0, 0.20, 2.5, -0.5)


class ExactGrid:
    def vols(self, params: FloatArray) -> FloatArray:
        return np.array([vol_grid(HestonParams(*row)) for row in np.atleast_2d(params)])


def test_exact_grid_recovers_the_parameters() -> None:
    target = vol_grid(TRUE)
    fit = calibrate_surrogate(ExactGrid(), target, np.ones(GRID_SIZE, bool), BOX,
                              starts=[HestonParams(0.4, 2.0, 0.4, 1.0, 0.0)])  # fmt: skip
    assert np.allclose(fit.params.as_tuple(), TRUE.as_tuple(), rtol=1e-5, atol=1e-6)
    assert fit.rmse_vol_pts < 1e-6


def test_partial_grid_still_recovers_the_parameters() -> None:
    mask = np.zeros((len(GRID_T), len(GRID_X)), bool)
    mask[:5, 2:9] = True  # short expiries, inner strikes, as with market data
    fit = calibrate_surrogate(ExactGrid(), vol_grid(TRUE), mask.ravel(), BOX,
                              starts=[HestonParams(0.4, 2.0, 0.4, 1.0, 0.0)])  # fmt: skip
    assert np.allclose(fit.params.as_tuple(), TRUE.as_tuple(), rtol=1e-4, atol=1e-5)


def test_validation() -> None:
    good = vol_grid(TRUE)
    with pytest.raises(InvalidParameterError):
        calibrate_surrogate(ExactGrid(), good[:10], np.ones(10, bool), BOX)
    with pytest.raises(InvalidParameterError):
        calibrate_surrogate(ExactGrid(), good, np.zeros(GRID_SIZE, bool), BOX)
    bad = good.copy()
    bad[0] = np.nan
    with pytest.raises(InvalidParameterError):
        calibrate_surrogate(ExactGrid(), bad, np.ones(GRID_SIZE, bool), BOX)
