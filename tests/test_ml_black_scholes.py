"""S7 Black-Scholes surrogate: the differentiable formula against the engine, autodiff Greeks
against the analytic ones, the arbitrage checks on the exact price, and the training loop
(deterministic, and accurate on a small problem). Skipped without the ``ml`` group."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from quant_pricing.analytic import AnalyticEngine  # noqa: E402
from quant_pricing.core import BlackScholes, OptionKind, VanillaOption  # noqa: E402
from quant_pricing.errors import InvalidParameterError  # noqa: E402
from quant_pricing.ml.black_scholes import Domain, arbitrage, call, greeks  # noqa: E402
from quant_pricing.ml.net import TrainConfig, fit  # noqa: E402

DOMAIN = Domain()
X = DOMAIN.sample(200, seed=1)


def _engine(m: float, t: float, v: float) -> tuple[float, float, float, float]:
    g = AnalyticEngine().greeks(VanillaOption(OptionKind.CALL, m, t), BlackScholes(1.0, 0.03, v))
    return g.price, g.delta, g.gamma, g.vega


def test_formula_and_autodiff_greeks_match_the_engine() -> None:
    gk = greeks(lambda x: call(x, DOMAIN.rate), X)
    ref = np.array([_engine(*row) for row in X.numpy()])
    for i, got in enumerate((gk.price, gk.delta, gk.gamma, gk.vega)):
        assert np.allclose(got, ref[:, i], rtol=1e-10, atol=1e-12)


def test_exact_price_has_no_arbitrage() -> None:
    a = arbitrage(lambda x: call(x, DOMAIN.rate), DOMAIN.sample(2000, seed=2), DOMAIN.rate)
    assert a.increasing_in_strike == a.not_convex == a.below_intrinsic == a.above_spot == 0.0


def test_training_is_deterministic_and_learns_a_small_problem() -> None:
    x = DOMAIN.sample(2000, seed=3)
    y = call(x, DOMAIN.rate)
    cfg = TrainConfig(hidden=32, depth=2, steps=600, batch=512, seed=4)
    m1, h1 = fit(x, y, cfg)
    m2, h2 = fit(x, y, cfg)
    assert h1 == h2  # same seed, same path
    test = DOMAIN.sample(500, seed=5)
    with torch.no_grad():
        err = (m1(test) - call(test, DOMAIN.rate)).abs().mean().item()
    assert err < 1e-2  # a short run: under 1% of spot on average (the study trains longer)
    assert h1[-1] < h1[0] / 100


def test_relu_network_has_zero_gamma() -> None:
    x = DOMAIN.sample(1000, seed=6)
    model, _ = fit(x, call(x, DOMAIN.rate), TrainConfig(hidden=16, depth=2, steps=50,
                                                        activation="relu", seed=7))  # fmt: skip
    assert np.all(greeks(model, DOMAIN.sample(100, seed=8)).gamma == 0.0)  # piecewise linear


def test_validation() -> None:
    with pytest.raises(InvalidParameterError):
        Domain(moneyness=(1.2, 0.8))
    with pytest.raises(InvalidParameterError):
        TrainConfig(activation="tanh")  # type: ignore[arg-type]
    with pytest.raises(InvalidParameterError):
        fit(X, call(X, 0.03)[:10], TrainConfig())
