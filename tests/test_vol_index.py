"""The 30-day vol index maths (offline, known answers)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quant_pricing import Black76, OptionKind, VanillaOption
from quant_pricing.analytic import AnalyticEngine
from quant_pricing.errors import InvalidParameterError
from quant_pricing.vol_index import Smile, parity_forward, thirty_day_index, variance_swap_vol


def test_flat_smile_gives_its_own_vol() -> None:
    s = Smile(30 / 365, np.array([-0.2, 0.0, 0.2]), np.full(3, 0.5))
    assert variance_swap_vol(s, "flat") == pytest.approx(0.5, abs=1e-5)
    # truncating at +/- 0.2 (about 1.4 sd) loses the tails: the variance comes out lower
    assert variance_swap_vol(s, "truncate") < 0.5


def test_interpolation_to_thirty_days_is_in_total_variance() -> None:
    near = Smile(20 / 365, np.array([-3.0, 3.0]), np.full(2, 0.4))
    far = Smile(40 / 365, np.array([-3.0, 3.0]), np.full(2, 0.6))
    expected = math.sqrt((20 * 0.16 * 10 + 40 * 0.36 * 10) / 20 / 30) * 100
    # rel 1e-4: the quotes at +/- 3 stretch the integration grid well past where it matters,
    # so its spacing (not the formula) limits the accuracy here
    assert thirty_day_index(near, far, wings="flat") == pytest.approx(expected, rel=1e-4)
    with pytest.raises(InvalidParameterError):
        thirty_day_index(far, near)


def test_skew_raises_the_variance_swap_above_atm_vol() -> None:
    k = np.linspace(-0.6, 0.6, 13)
    s = Smile(30 / 365, k, 0.5 + 0.4 * k**2 - 0.1 * k)
    assert variance_swap_vol(s, "truncate") > 0.5


def test_parity_forward_recovers_the_forward() -> None:
    f, t, vol = 60000.0, 0.1, 0.5
    ks = np.array([55000.0, 60000.0, 65000.0])
    eng = AnalyticEngine()
    c = [eng.price(VanillaOption(OptionKind.CALL, k, t), Black76(f, 0.0, vol)) / f for k in ks]
    p = [eng.price(VanillaOption(OptionKind.PUT, k, t), Black76(f, 0.0, vol)) / f for k in ks]
    assert parity_forward(ks, c, p) == pytest.approx(f, rel=1e-12)
