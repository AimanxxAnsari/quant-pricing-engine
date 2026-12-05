"""CVA: credit triangle, the default-bucket sum, Monte Carlo against a semi-analytic CVA from
Jamshidian swaptions, collateral limits and netting."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quant_pricing.errors import InvalidParameterError
from quant_pricing.rates.calendars import Calendar
from quant_pricing.rates.instruments import OisSwap
from quant_pricing.rates.risk import SwapPosition
from quant_pricing.xva.cva import (
    Credit,
    Csa,
    collateralised,
    cva,
    cva_from_profile,
    grid_indices,
    with_lags,
)
from quant_pricing.xva.exposure import build_grid, sim_swap, simulate, swap_values
from tests.test_xva_exposure import CD, MODEL, SW

CREDIT = Credit(0.01, 0.4)
MPOR = 14 / 365
TIMES = build_grid(np.arange(1, 121) / 12, [SW])[1:]
TIMES = TIMES[TIMES < SW.maturity - 1e-9]
GRID = with_lags(TIMES, MPOR)
SIM = simulate(MODEL, GRID, 60_000, 5)
VALUES = swap_values(MODEL, SW, SIM)


def test_credit_triangle() -> None:
    assert CREDIT.hazard == pytest.approx(0.01 / 0.6)
    assert CREDIT.survival(np.array([2.0]))[0] == pytest.approx(math.exp(-2 * 0.01 / 0.6))


def test_constant_profile_has_a_closed_form() -> None:
    t = np.linspace(0.1, 10.0, 100)
    got = cva_from_profile(t, np.full(t.size, 1000.0), CREDIT)
    assert got == pytest.approx(0.6 * 1000 * (1 - math.exp(-CREDIT.hazard * 10)), rel=1e-12)


def test_monte_carlo_cva_matches_jamshidian_on_reset_dates() -> None:
    resets = np.array([*SW.starts[1:], SW.maturity])
    grid = build_grid(resets, [SW])
    sim = simulate(MODEL, grid, 60_000, 6)
    v = swap_values(MODEL, SW, sim)
    mc = cva(np.maximum(v[:, grid_indices(grid, resets)], 0.0), sim, CREDIT, resets)
    exact = [
        1e7 * MODEL.swaption(t, np.array(SW.ends[j + 1 :]), np.array(SW.accruals[j + 1 :]),
                             SW.rate, True)
        for j, t in enumerate(SW.starts[1:])
    ] + [0.0]  # fmt: skip
    assert abs(mc.value - cva_from_profile(resets, np.array(exact), CREDIT)) < 4 * mc.std_error


def test_collateral_limits() -> None:
    plain = cva(np.maximum(VALUES[:, grid_indices(GRID, TIMES)], 0.0), SIM, CREDIT, TIMES)
    no_csa = cva(collateralised(VALUES, GRID, Csa(), TIMES), SIM, CREDIT, TIMES)
    assert no_csa.value == plain.value
    huge = cva(collateralised(VALUES, GRID, Csa(1e12, MPOR), TIMES), SIM, CREDIT, TIMES)
    assert huge.value == pytest.approx(plain.value, rel=1e-12)
    perfect = collateralised(VALUES, GRID, Csa(0.0, 0.0), TIMES)
    assert np.all(perfect == 0.0)  # full collateral posted instantly: nothing at risk
    lagged = cva(collateralised(VALUES, GRID, Csa(0.0, MPOR), TIMES), SIM, CREDIT, TIMES)
    assert 0 < lagged.value < 0.2 * plain.value  # only two weeks' moves remain


def test_netting_never_raises_cva() -> None:
    rec = sim_swap(SwapPosition(OisSwap(CD, "5Y", 0.047, Calendar("UK")), 1e7, payer=False), CD)
    times = build_grid(np.arange(1, 121) / 12, [SW, rec])[1:]
    times = times[times < SW.maturity - 1e-9]
    sim = simulate(MODEL, build_grid(times, [SW, rec]), 20_000, 7)
    a, b = swap_values(MODEL, SW, sim), swap_values(MODEL, rec, sim)
    at = grid_indices(sim.grid, times)

    def c(v: np.ndarray) -> float:
        return cva(np.maximum(v[:, at], 0.0), sim, CREDIT, times).value

    assert c(a + b) <= c(a) + c(b)


def test_validation() -> None:
    with pytest.raises(InvalidParameterError):
        Credit(-0.01)
    with pytest.raises(InvalidParameterError):
        Credit(0.01, 1.0)
    with pytest.raises(InvalidParameterError):
        Csa(-1.0)
    with pytest.raises(InvalidParameterError, match="grid"):
        collateralised(VALUES, GRID, Csa(0.0, 3 / 365), TIMES)
    with pytest.raises(InvalidParameterError, match="increasing"):
        cva(np.zeros((10, 2)), SIM, CREDIT, np.array([1.0, 0.5]))
