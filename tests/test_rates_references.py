"""Curves against published numbers from outside this repo.

* Smith-Wilson against EIOPA's Swiss franc risk-free curve for 31 May 2019 (source: EIOPA,
  risk-free interest rate term structures, reproduced with acknowledgement; file
  EIOPA_RFR_20190531_Term_Structures.xlsx, tab RFR_spot_no_VA; UFR 2.9%, alpha 0.128562). The
  rates are annually compounded and printed to 0.1 bp. Fitting through EIOPA's liquid maturities
  (1 to 10, 12, 15, 20 and 25 years) gives back its extrapolated curve from 26 to 65 years.
* Monotone convex against the test cases of tf-quant-finance's Hagan-West implementation
  (tf_quant_finance/rates/hagan_west/monotone_convex_test.py), an independent code base.
"""

from __future__ import annotations

import numpy as np
import pytest

from quant_pricing.rates.curve import DiscountCurve, Extrapolation, Interpolation, SmithWilson

# EIOPA CHF spot rates, years 1 to 25, then the extrapolated years 26 to 65
CHF_1_25 = np.array([
    -0.00803, -0.00814, -0.00778, -0.00725, -0.00652, -0.00565, -0.0048, -0.00391, -0.00313,
    -0.00214, -0.0014, -0.00067, -0.00008, 0.00051, 0.00108, 0.00157, 0.00197, 0.00228, 0.0025,
    0.00264, 0.00271, 0.00274, 0.0028, 0.00291, 0.00309,
])  # fmt: skip
CHF_26_65 = np.array([
    0.00337, 0.00372, 0.00412, 0.00455, 0.00501, 0.00548, 0.00596, 0.00644, 0.00692, 0.00739,
    0.00786, 0.00831, 0.00876, 0.00919, 0.00961, 0.01002, 0.01042, 0.01081, 0.01118, 0.01154,
    0.01189, 0.01223, 0.01255, 0.01287, 0.01318, 0.01347, 0.01376, 0.01403, 0.0143, 0.01456,
    0.01481, 0.01505, 0.01528, 0.01551, 0.01573, 0.01594, 0.01615, 0.01635, 0.01655, 0.01673,
])  # fmt: skip
LIQUID = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25])
EIOPA_SW = SmithWilson(ufr=0.029, alpha=0.128562)


def _annual(curve: DiscountCurve, t: np.ndarray) -> np.ndarray:
    return np.asarray(curve.discount(t)) ** (-1.0 / t) - 1.0


def _eiopa_curve(years: np.ndarray) -> DiscountCurve:
    t = years.astype(float)
    df = (1.0 + CHF_1_25[years - 1]) ** -t
    return DiscountCurve(
        tuple(t), tuple(df), Interpolation.LOG_LINEAR_DF, Extrapolation.SMITH_WILSON, EIOPA_SW
    )


def test_smith_wilson_matches_eiopa_extrapolation() -> None:
    got = _annual(_eiopa_curve(LIQUID), np.arange(26.0, 66.0))
    # inputs and outputs are rounded to 0.1 bp; the worst gap is 0.09 bp
    assert np.max(np.abs(got - CHF_26_65)) < 0.15e-4


def test_smith_wilson_through_every_year_is_close_but_not_eiopa() -> None:
    # Fitting all 25 years instead of the liquid ones changes the tail by up to 0.3 bp: the
    # extrapolation depends on which pillars it is fitted through, as EIOPA's method says.
    got = _annual(_eiopa_curve(np.arange(1, 26)), np.arange(26.0, 66.0))
    gap = np.max(np.abs(got - CHF_26_65))
    assert 0.15e-4 < gap < 0.5e-4


def test_smith_wilson_reproduces_eiopa_pillars() -> None:
    got = _annual(_eiopa_curve(LIQUID), LIQUID.astype(float))
    assert np.max(np.abs(got - CHF_1_25[LIQUID - 1])) < 1e-14


# --- monotone convex against tf-quant-finance -------------------------------------------------


def _from_discrete_forwards(times: list[float], fd: list[float]) -> DiscountCurve:
    t = np.array(times)
    tau = np.diff(np.r_[0.0, t])
    df = np.exp(-np.cumsum(np.array(fd) * tau))
    return DiscountCurve(tuple(t), tuple(df), Interpolation.MONOTONE_CONVEX)


def _from_yields(times: list[float], y: list[float]) -> DiscountCurve:
    t = np.array(times)
    return DiscountCurve(tuple(t), tuple(np.exp(-np.array(y) * t)), Interpolation.MONOTONE_CONVEX)


@pytest.mark.parametrize(
    ("curve", "times", "expected"),
    [
        (
            _from_discrete_forwards([0.25, 0.5, 1.0, 2.0, 3.0], [0.05, 0.051, 0.052, 0.053, 0.055]),
            [0.25, 0.5, 1.0, 2.0, 3.0, 1.1],
            [0.0505, 0.05133333, 0.05233333, 0.054, 0.0555, 0.05241],
        ),
        (
            _from_yields([1.0, 2.0, 3.0, 4.0, 5.0], [0.0275, 0.04, 0.0475, 0.05, 0.0475]),
            [0.3, 1.3, 2.1, 4.5],
            [0.0229375, 0.05010625, 0.0609, 0.03625],
        ),
    ],
)
def test_monotone_convex_forwards_match_tf_quant_finance(
    curve: DiscountCurve, times: list[float], expected: list[float]
) -> None:
    got = [curve.instantaneous_forward_mc(t) for t in times]
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_monotone_convex_yields_match_tf_quant_finance() -> None:
    curve = _from_discrete_forwards([1.0, 2.0, 3.0, 4.0], [0.05, 0.045, 0.041, 0.055])
    times = [0.25, 0.5, 1.0, 2.0, 3.0, 1.1, 2.5, 2.9, 3.6, 4.0]
    expected = [
        5.1171875, 5.09375, 5.0, 4.75, 4.533333, 4.9746, 4.624082, 4.535422, 4.661777, 4.775,
    ]  # fmt: skip
    np.testing.assert_allclose(np.asarray(curve.zero(times)) * 100, expected, rtol=1e-5)
