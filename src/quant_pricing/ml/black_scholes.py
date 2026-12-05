"""A neural surrogate of the Black-Scholes call: the known-answer testbed for S7.

By homogeneity C(S, K) = S c(m) with m = K / S, so the network learns c(m, T, sigma) for a
spot of 1 (rate fixed, no dividend). Greeks then come from autodiff of c:

    delta = c - m dc/dm,    gamma S = m^2 d2c/dm2,    vega = dc/dsigma

(gamma is given per unit spot: divide by S for a spot other than 1).

No-arbitrage shape of a call in the strike: c decreasing (dc/dm <= 0), convex
(d2c/dm2 >= 0), and between max(1 - m e^{-rT}, 0) and 1. ``arbitrage`` counts where a model
breaks each, on any grid of inputs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from quant_pricing.errors import InvalidParameterError
from quant_pricing.ml.net import DTYPE

Pricer = Callable[[torch.Tensor], torch.Tensor]  # (n, 3) of (m, T, sigma) -> (n, 1)


@dataclass(frozen=True)
class Domain:
    """Uniform box of (moneyness K/S, expiry in years, volatility)."""

    moneyness: tuple[float, float] = (0.7, 1.3)
    expiry: tuple[float, float] = (0.1, 2.0)
    vol: tuple[float, float] = (0.1, 0.5)
    rate: float = 0.03

    def __post_init__(self) -> None:
        for lo, hi in (self.moneyness, self.expiry, self.vol):
            if not 0 < lo < hi:
                raise InvalidParameterError("each range needs 0 < low < high")

    def sample(self, n: int, seed: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        u = torch.rand((n, 3), generator=g, dtype=DTYPE)
        lo = torch.tensor([self.moneyness[0], self.expiry[0], self.vol[0]], dtype=DTYPE)
        hi = torch.tensor([self.moneyness[1], self.expiry[1], self.vol[1]], dtype=DTYPE)
        return lo + u * (hi - lo)


def call(x: torch.Tensor, rate: float) -> torch.Tensor:
    """Exact Black-Scholes call per unit spot, differentiable: x = (m, T, sigma)."""
    m, t, v = x[:, 0], x[:, 1], x[:, 2]
    sd = v * torch.sqrt(t)
    d1 = (-torch.log(m) + (rate + 0.5 * v * v) * t) / sd
    c: torch.Tensor = torch.special.ndtr(d1) - m * torch.exp(-rate * t) * torch.special.ndtr(
        d1 - sd
    )
    return c.unsqueeze(1)


@dataclass(frozen=True)
class Greeks:
    price: np.ndarray
    delta: np.ndarray
    gamma: np.ndarray  # per unit spot
    vega: np.ndarray
    dc_dm: np.ndarray
    d2c_dm2: np.ndarray


def greeks(pricer: Pricer, x: torch.Tensor) -> Greeks:
    """Price and Greeks of ``pricer`` (exact formula or network) by autodiff."""
    x = x.detach().clone().requires_grad_(True)
    c = pricer(x)[:, 0]
    (g,) = torch.autograd.grad(c.sum(), x, create_graph=True)
    (h,) = torch.autograd.grad(g[:, 0].sum(), x)
    m = x[:, 0].detach()
    c_, cm, cv, cmm = c.detach(), g[:, 0].detach(), g[:, 2].detach(), h[:, 0].detach()
    return Greeks(c_.numpy(), (c_ - m * cm).numpy(), (m * m * cmm).numpy(), cv.numpy(),
                  cm.numpy(), cmm.numpy())  # fmt: skip


@dataclass(frozen=True)
class Arbitrage:
    """Share of grid points breaking each condition (tolerance ``tol``)."""

    increasing_in_strike: float
    not_convex: float
    below_intrinsic: float
    above_spot: float


def arbitrage(pricer: Pricer, x: torch.Tensor, rate: float, tol: float = 1e-6) -> Arbitrage:
    gk = greeks(pricer, x)
    m, t = x[:, 0].numpy(), x[:, 1].numpy()
    floor = np.maximum(1 - m * np.exp(-rate * t), 0.0)
    return Arbitrage(
        increasing_in_strike=float(np.mean(gk.dc_dm > tol)),
        not_convex=float(np.mean(gk.d2c_dm2 < -tol)),
        below_intrinsic=float(np.mean(gk.price < floor - tol)),
        above_spot=float(np.mean(gk.price > 1 + tol)),
    )
