"""Monte Carlo against the closed forms: unbiased, the right error rate, variance reduction
that works, Greeks by two estimators, and the Euler scheme's known convergence orders."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quant_pricing import (
    Bachelier,
    Black76,
    BlackScholes,
    Exercise,
    Model,
    OptionKind,
    VanillaOption,
)
from quant_pricing.analytic import AnalyticEngine
from quant_pricing.errors import InvalidParameterError, UnsupportedProductError
from quant_pricing.montecarlo import RQMC_REPS, MonteCarloEngine
from quant_pricing.paths import gbm_paths, normals

EXACT = AnalyticEngine()
BS = BlackScholes(spot=100.0, rate=0.05, vol=0.2, dividend=0.01)
MODELS = [BS, Black76(80.0, 0.04, 0.35), Bachelier(-5.0, 0.02, 20.0)]
VARIANTS = [
    {},
    {"antithetic": True},
    {"control_variate": True},
    {"sobol": True},
    {"antithetic": True, "control_variate": True, "sobol": True},
]


def _strike(model: Model) -> float:
    return model.spot if isinstance(model, BlackScholes) else model.forward + 3.0


@pytest.mark.parametrize("model", MODELS, ids=lambda m: type(m).__name__)
@pytest.mark.parametrize("variant", VARIANTS, ids=lambda v: "+".join(v) or "plain")
@pytest.mark.parametrize("kind", [OptionKind.CALL, OptionKind.PUT])
def test_unbiased_for_every_model_and_variant(
    model: Model, variant: dict[str, bool], kind: OptionKind
) -> None:
    option = VanillaOption(kind, _strike(model), 0.75)
    est = MonteCarloEngine(n_paths=RQMC_REPS * 2 * 2048, **variant).estimate(option, model)
    assert est.std_error > 0
    assert est.within(EXACT.price(option, model), 4.0)


def test_standard_error_falls_like_one_over_root_n() -> None:
    option = VanillaOption(OptionKind.CALL, 105.0, 1.0)
    se = [MonteCarloEngine(n_paths=n, seed=1).estimate(option, BS).std_error
          for n in (20_000, 80_000, 320_000)]  # fmt: skip
    assert se[1] / se[0] == pytest.approx(0.5, abs=0.03)
    assert se[2] / se[1] == pytest.approx(0.5, abs=0.03)


def test_variance_reduction_reduces_the_error() -> None:
    option = VanillaOption(OptionKind.CALL, 100.0, 1.0)
    n = RQMC_REPS * 2 * 4096
    se = {
        name: MonteCarloEngine(n_paths=n, **v).estimate(option, BS).std_error
        for name, v in {
            "plain": {},
            "antithetic": {"antithetic": True},
            "control": {"control_variate": True},
            "sobol": {"sobol": True},
        }.items()
    }
    assert se["antithetic"] < 0.8 * se["plain"]
    assert se["control"] < 0.5 * se["plain"]  # the terminal price explains most of a call
    assert se["sobol"] < 0.1 * se["plain"]  # one dimension: QMC error is close to 1/N


def test_same_seed_same_answer_and_input_checks() -> None:
    option = VanillaOption(OptionKind.PUT, 95.0, 0.5)
    assert MonteCarloEngine(seed=3).price(option, BS) == MonteCarloEngine(seed=3).price(option, BS)
    assert MonteCarloEngine(seed=3).price(option, BS) != MonteCarloEngine(seed=4).price(option, BS)
    with pytest.raises(InvalidParameterError):
        MonteCarloEngine(n_paths=1001, antithetic=True)
    with pytest.raises(InvalidParameterError):
        MonteCarloEngine(n_paths=RQMC_REPS * 1000, sobol=True)
    with pytest.raises(UnsupportedProductError):
        MonteCarloEngine().price(VanillaOption(OptionKind.PUT, 95.0, 0.5, Exercise.AMERICAN), BS)
    assert MonteCarloEngine().price(VanillaOption(OptionKind.PUT, 95.0, 0.0), BS) == 0.0


@pytest.mark.parametrize("strike", [80.0, 100.0, 125.0])
@pytest.mark.parametrize("kind", [OptionKind.CALL, OptionKind.PUT])
def test_pathwise_and_likelihood_ratio_greeks(strike: float, kind: OptionKind) -> None:
    option = VanillaOption(kind, strike, 0.8)
    exact = EXACT.greeks(option, BS)
    est = MonteCarloEngine(n_paths=400_000, seed=11).greeks(option, BS)
    for method, greeks in est.items():
        for name, e in greeks.items():
            assert e.within(getattr(exact, name), 4.5), (method, name, e, getattr(exact, name))
    # the pathwise estimator uses more information, so it is less noisy
    for name in ("delta", "vega"):
        assert est["pathwise"][name].std_error < est["likelihood ratio"][name].std_error


def test_exact_paths_match_the_lognormal_moments() -> None:
    z = normals(200_000, 4, seed=5)
    s = gbm_paths(BS, 1.0, 4, z, "exact")
    expected = BS.forward(1.0)
    se = s[:, -1].std() / math.sqrt(len(s))
    assert abs(s[:, -1].mean() - expected) < 4 * se
    assert np.all(s[:, 0] == BS.spot)


def test_euler_weak_order_one_and_strong_order_one_half() -> None:
    # Euler's expected terminal price is exactly S (1 + mu dt)^n; its error vs S e^{mu T} ~ dt
    mu = BS.rate - BS.dividend
    weak = [abs(BS.spot * (1 + mu / n) ** n - BS.forward(1.0)) for n in (8, 16, 32, 64)]
    slopes = np.diff(np.log(weak)) / np.diff(np.log([1 / 8, 1 / 16, 1 / 32, 1 / 64]))
    assert np.allclose(slopes, 1.0, atol=0.05)
    # pathwise error on the same Brownian paths: sum fine normals onto coarse grids
    fine, n_paths = 512, 4000
    z = normals(n_paths, fine, seed=9)
    exact = gbm_paths(BS, 1.0, fine, z, "exact")[:, -1]
    errors = []
    for steps in (8, 32, 128):
        k = fine // steps
        zc = z.reshape(n_paths, steps, k).sum(axis=2) / math.sqrt(k)
        errors.append(np.mean(np.abs(gbm_paths(BS, 1.0, steps, zc, "euler")[:, -1] - exact)))
    slope = np.polyfit(np.log([1 / 8, 1 / 32, 1 / 128]), np.log(errors), 1)[0]
    assert slope == pytest.approx(0.5, abs=0.1)
