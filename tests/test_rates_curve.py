"""Discount curves: pillars, interpolation against QuantLib, monotone convex properties,
extrapolation."""

from __future__ import annotations

import math

import numpy as np
import pytest
import QuantLib as ql

from quant_pricing.errors import InvalidParameterError
from quant_pricing.rates.curve import DiscountCurve, Extrapolation, Interpolation, SmithWilson

DAYS = (91, 182, 365, 730, 1095, 1825, 2555, 3650, 5475, 7300, 10950)
T = tuple(d / 365 for d in DAYS)
Z = np.array([0.040, 0.041, 0.042, 0.039, 0.037, 0.036, 0.0365, 0.038, 0.040, 0.041, 0.039])
D = tuple(float(x) for x in np.exp(-Z * np.array(T)))


@pytest.mark.parametrize("method", list(Interpolation))
def test_every_interpolation_reprices_the_pillars(method: Interpolation) -> None:
    c = DiscountCurve(T, D, method)
    np.testing.assert_allclose(c.discount(T), D, rtol=0, atol=1e-15)
    assert c.discount(0.0)[0] == 1.0


def _quantlib(kind: str) -> ql.YieldTermStructure:
    ref = ql.Date(30, 11, 2026)
    ql.Settings.instance().evaluationDate = ref
    dates = [ref] + [ref + d for d in DAYS]
    dc = ql.Actual365Fixed()
    if kind == "discount":
        curve = ql.DiscountCurve(dates, [1.0, *D], dc)
    else:  # zero rates, flat before the first pillar as in our curve
        curve = ql.ZeroCurve(dates, [float(Z[0]), *Z], dc, ql.NullCalendar(), ql.Linear(),
                             ql.Continuous)  # fmt: skip
    curve.enableExtrapolation()
    return curve


@pytest.mark.parametrize(
    ("method", "kind"),
    [(Interpolation.LOG_LINEAR_DF, "discount"), (Interpolation.LINEAR_ZERO, "zero")],
)
def test_log_linear_and_linear_zero_match_quantlib(method: Interpolation, kind: str) -> None:
    ours, theirs = DiscountCurve(T, D, method), _quantlib(kind)
    for t in np.linspace(0.01, 29.9, 400):
        assert ours.discount(t)[0] == pytest.approx(theirs.discount(float(t)), abs=1e-13)


def test_log_linear_extrapolates_with_a_flat_forward_like_quantlib() -> None:
    ours, theirs = DiscountCurve(T, D), _quantlib("discount")
    for t in (31.0, 40.0, 60.0):
        assert ours.discount(t)[0] == pytest.approx(theirs.discount(t), rel=1e-12)
    assert ours.forward(35.0) == pytest.approx(ours.forward(55.0), abs=1e-9)


def test_monotone_convex_forward_is_continuous_and_reprices_on_random_curves() -> None:
    rng = np.random.default_rng(3)
    for _ in range(100):
        z = 0.02 + 0.03 * rng.random(len(T))
        d = tuple(float(x) for x in np.exp(-z * np.array(T)))
        c = DiscountCurve(T, d, Interpolation.MONOTONE_CONVEX)
        jumps = [abs(c.instantaneous_forward_mc(t - 1e-10) - c.instantaneous_forward_mc(t + 1e-10))
                 for t in T[:-1]]  # fmt: skip
        assert max(jumps) < 1e-8
        np.testing.assert_allclose(c.discount(T), d, rtol=0, atol=1e-15)
        assert c.instantaneous_forward_mc(4.0) == pytest.approx(c.forward(4.0), abs=1e-8)


def test_monotone_convex_keeps_forwards_positive_where_splines_do_not() -> None:
    # zero rates that dip sharply: the discrete forwards are positive but small in one interval
    t = (1.0, 2.0, 3.0, 4.0, 5.0)
    z = np.array([0.050, 0.051, 0.0345, 0.035, 0.036])
    d = tuple(float(x) for x in np.exp(-z * np.array(t)))
    fd = -np.diff(np.r_[0.0, np.log(d)]) / np.diff(np.r_[0.0, t])
    assert fd.min() > 0
    grid = np.linspace(0.01, 4.99, 500)
    spline = DiscountCurve(t, d, Interpolation.CUBIC_ZERO)
    convex = DiscountCurve(t, d, Interpolation.MONOTONE_CONVEX)
    assert min(spline.forward(x) for x in grid) < 0
    assert min(convex.instantaneous_forward_mc(x) for x in grid) >= 0


def test_smith_wilson_fits_the_pillars_and_tends_to_the_ufr() -> None:
    sw = SmithWilson(ufr=0.0345, alpha=0.1)
    c = DiscountCurve(T, D, extrapolation=Extrapolation.SMITH_WILSON, smith_wilson=sw)
    # the Smith-Wilson function itself goes through every pillar (used beyond the last one)
    assert c.log_discount(T[-1] + 1e-12) == pytest.approx(math.log(D[-1]), abs=1e-10)
    assert c.forward(200.0) == pytest.approx(math.log1p(0.0345), abs=1e-5)
    with pytest.raises(InvalidParameterError):
        SmithWilson(ufr=0.03, alpha=0.0)


def test_curve_inputs_are_validated() -> None:
    with pytest.raises(InvalidParameterError):
        DiscountCurve((1.0, 0.5), (0.99, 0.98))
    with pytest.raises(InvalidParameterError):
        DiscountCurve((1.0,), (-0.5,))
    with pytest.raises(InvalidParameterError):
        DiscountCurve(T, D).log_discount(-1.0)
