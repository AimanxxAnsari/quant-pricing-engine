"""Delta hedging against its known answers: zero mean when implied = realised, error falling
like 1/sqrt(rebalances), the P&L locked in when hedging at the true vol, and the gamma formula."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from quant_pricing import BlackScholes, Exercise, OptionKind, VanillaOption
from quant_pricing.analytic import AnalyticEngine
from quant_pricing.errors import InvalidParameterError, UnsupportedProductError
from quant_pricing.hedging import bs_delta_gamma, delta_hedge
from quant_pricing.paths import gbm_paths, normals

IMPLIED = BlackScholes(spot=100.0, rate=0.03, vol=0.20, dividend=0.01)
CALL = VanillaOption(OptionKind.CALL, 100.0, 0.25)


def _paths(vol: float, steps: int, n: int = 20_000, seed: int = 1) -> np.ndarray:
    return gbm_paths(replace(IMPLIED, vol=vol), CALL.expiry, steps, normals(n, steps, seed))


def test_vectorised_greeks_match_the_analytic_engine() -> None:
    spots = np.array([80.0, 100.0, 125.0])
    for kind in (OptionKind.CALL, OptionKind.PUT):
        o = VanillaOption(kind, 100.0, 0.25)
        d, g = bs_delta_gamma(spots, 100.0, 0.25, IMPLIED, o.sign)
        for i, s in enumerate(spots):
            exact = AnalyticEngine().greeks(o, replace(IMPLIED, spot=float(s)))
            assert d[i] == pytest.approx(exact.delta, rel=1e-12)
            assert g[i] == pytest.approx(exact.gamma, rel=1e-12)


def test_fair_vol_gives_zero_mean_and_the_derman_kamal_error() -> None:
    # Derman and Kamal (1999): hedging error std ~ sqrt(pi / 4) sigma vega / sqrt(N)
    vega = AnalyticEngine().greeks(CALL, IMPLIED).vega
    ratios = []
    for steps in (64, 256, 1024):
        res = delta_hedge(_paths(0.20, steps), CALL, IMPLIED)
        se = res.pnl.std() / math.sqrt(res.pnl.size)
        assert abs(res.pnl.mean()) < 4 * se + 2e-3  # small discrete-hedging bias allowed
        ratios.append(res.pnl.std() / (math.sqrt(math.pi / 4) * 0.20 * vega / math.sqrt(steps)))
    assert np.allclose(ratios, 1.0, atol=0.05)


def test_hedging_at_the_true_vol_locks_in_the_price_difference() -> None:
    locked = AnalyticEngine().price(CALL, IMPLIED) - AnalyticEngine().price(
        CALL, replace(IMPLIED, vol=0.25)
    )
    assert locked < 0  # sold too cheap
    stds = {}
    for steps in (64, 1024):
        paths = _paths(0.25, steps, n=4000)
        true = delta_hedge(paths, CALL, IMPLIED, hedge_vol=0.25)
        implied = delta_hedge(paths, CALL, IMPLIED)
        assert true.pnl.mean() == pytest.approx(locked, abs=0.02)
        stds[steps] = (true.pnl.std(), implied.pnl.std())
    # at the true vol the error keeps shrinking; at the wrong vol it levels off (path dependence)
    assert stds[1024][0] / stds[64][0] == pytest.approx(0.25, abs=0.03)
    assert stds[1024][1] / stds[64][1] > 0.6
    assert stds[1024][1] > 3 * stds[1024][0]


def test_hedging_at_implied_vol_follows_the_gamma_formula_path_by_path() -> None:
    paths = _paths(0.25, 256, n=4000)
    res = delta_hedge(paths, CALL, IMPLIED)
    assert np.corrcoef(res.pnl, res.gamma_pnl)[0, 1] > 0.99
    assert np.mean(np.abs(res.pnl - res.gamma_pnl)) < 0.05 * res.pnl.std()
    # same expected loss as hedging at the true vol, but path dependent
    locked = AnalyticEngine().price(CALL, IMPLIED) - AnalyticEngine().price(
        CALL, replace(IMPLIED, vol=0.25)
    )
    se = res.pnl.std() / math.sqrt(res.pnl.size)
    assert abs(res.pnl.mean() - locked) < 4 * se + 0.01


def test_seller_earns_when_implied_exceeds_realised() -> None:
    res = delta_hedge(_paths(0.12, 64, n=4000), VanillaOption(OptionKind.PUT, 95.0, 0.25), IMPLIED)
    assert res.pnl.mean() > 0 and (res.pnl > 0).mean() > 0.8


def test_bad_inputs_fail_loudly() -> None:
    paths = _paths(0.2, 8, n=10)
    with pytest.raises(UnsupportedProductError):
        delta_hedge(paths, replace(CALL, exercise=Exercise.AMERICAN), IMPLIED)
    with pytest.raises(InvalidParameterError):
        delta_hedge(paths * 1.01, CALL, IMPLIED)  # does not start at the spot
    with pytest.raises(InvalidParameterError):
        delta_hedge(paths[:, :1], CALL, IMPLIED)
    with pytest.raises(InvalidParameterError):
        delta_hedge(paths, CALL, IMPLIED, hedge_vol=0.0)
