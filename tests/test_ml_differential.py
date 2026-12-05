"""Differential ML data and training: pathwise payoffs and derivatives are unbiased for the
Black-Scholes price, delta and vega; the differential loss trains deterministically and
learns the Greeks. Skipped without the ``ml`` group."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from quant_pricing.analytic import AnalyticEngine  # noqa: E402
from quant_pricing.core import BlackScholes, OptionKind, VanillaOption  # noqa: E402
from quant_pricing.errors import InvalidParameterError  # noqa: E402
from quant_pricing.ml.differential import CallSetup, paths, samples  # noqa: E402
from quant_pricing.ml.net import DTYPE, Mlp, TrainConfig, fit  # noqa: E402

SETUP = CallSetup()


@pytest.mark.parametrize(("spot", "vol"), [(0.8, 0.2), (1.0, 0.3), (1.3, 0.45)])
def test_pathwise_labels_are_unbiased(spot: float, vol: float) -> None:
    n = 400_000
    x = torch.tensor([[spot, vol]], dtype=DTYPE).repeat(n, 1)
    z = torch.randn(n, generator=torch.Generator().manual_seed(11), dtype=DTYPE)
    y, d = paths(SETUP, x, z)
    g = AnalyticEngine().greeks(VanillaOption(OptionKind.CALL, 1.0, 1.0),
                                BlackScholes(spot, 0.03, vol))  # fmt: skip
    for sample, exact in ((y[:, 0], g.price), (d[:, 0], g.delta), (d[:, 1], g.vega)):
        se = sample.std().item() / math.sqrt(n)
        assert abs(sample.mean().item() - exact) < 4 * se


def test_exact_price_matches_the_engine() -> None:
    x = SETUP.inputs(50, 3)
    got = SETUP.price(x)[:, 0]
    for (s, v), c in zip(x.tolist(), got.tolist(), strict=True):
        ref = AnalyticEngine().price(VanillaOption(OptionKind.CALL, 1.0, 1.0),
                                     BlackScholes(s, 0.03, v))  # fmt: skip
        assert c == pytest.approx(ref, rel=1e-12, abs=1e-14)


def test_differential_training_beats_payoffs_alone_on_delta() -> None:
    x, y, d = samples(SETUP, 4096, 5)
    cfg = TrainConfig(hidden=32, depth=2, steps=1500, batch=1024, seed=6)
    test = SETUP.inputs(500, 7).requires_grad_(True)
    (exact,) = torch.autograd.grad(SETUP.price(test).sum(), test)

    def delta_error(model: Mlp) -> float:
        (g,) = torch.autograd.grad(model(test).sum(), test)
        return float((g[:, 0] - exact[:, 0]).abs().mean())

    plain, _ = fit(x, y, cfg)
    diff, h1 = fit(x, y, cfg, dydx=d)
    _, h2 = fit(x, y, cfg, dydx=d)
    assert h1 == h2  # deterministic with the derivative term too
    # one noisy path per sample: the derivatives cut the delta error by more than half
    assert delta_error(diff) < 0.5 * delta_error(plain)


def test_validation() -> None:
    x, y, d = samples(SETUP, 10, 1)
    with pytest.raises(InvalidParameterError, match="dydx"):
        fit(x, y, TrainConfig(steps=1), dydx=d[:, :1])
    with pytest.raises(InvalidParameterError):
        fit(x, y, TrainConfig(steps=1), dydx=d, weight=-1.0)
    with pytest.raises(InvalidParameterError):
        samples(SETUP, 1, 0)
    with pytest.raises(InvalidParameterError):
        CallSetup(spot=(1.5, 0.5))
