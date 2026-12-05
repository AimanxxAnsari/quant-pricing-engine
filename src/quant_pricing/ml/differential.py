"""Training data for differential ML on the Black-Scholes call (Huge and Savine 2020).

Each sample is one simulated path, not a price: the label is the discounted payoff, which is
noisy, and its pathwise derivatives to the inputs. Both are unbiased: E[payoff | x] is the
price and E[d payoff / dx | x] its gradient, so a network fitted to them in least squares
learns the price and its Greeks without a single priced example.

Inputs x = (S0, sigma) with strike, expiry and rate fixed. With
S_T = S0 exp((r - sigma^2/2) T + sigma sqrt(T) Z) and D = exp(-rT):

    payoff = D (S_T - K)^+
    d payoff / dS0    = D 1{S_T > K} S_T / S0
    d payoff / dsigma = D 1{S_T > K} S_T (sqrt(T) Z - sigma T)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from quant_pricing.errors import InvalidParameterError
from quant_pricing.ml.net import DTYPE


@dataclass(frozen=True)
class CallSetup:
    strike: float = 1.0
    expiry: float = 1.0
    rate: float = 0.03
    spot: tuple[float, float] = (0.5, 1.6)
    vol: tuple[float, float] = (0.1, 0.5)

    def __post_init__(self) -> None:
        if not (self.strike > 0 and self.expiry > 0):
            raise InvalidParameterError("strike and expiry must be positive")
        for lo, hi in (self.spot, self.vol):
            if not 0 < lo < hi:
                raise InvalidParameterError("each range needs 0 < low < high")

    def inputs(self, n: int, seed: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        u = torch.rand((n, 2), generator=g, dtype=DTYPE)
        lo = torch.tensor([self.spot[0], self.vol[0]], dtype=DTYPE)
        hi = torch.tensor([self.spot[1], self.vol[1]], dtype=DTYPE)
        return lo + u * (hi - lo)

    def price(self, x: torch.Tensor) -> torch.Tensor:
        """Exact call price at x = (S0, sigma), differentiable."""
        s, v = x[:, 0], x[:, 1]
        sd = v * math.sqrt(self.expiry)
        d1 = (torch.log(s / self.strike) + (self.rate + 0.5 * v * v) * self.expiry) / sd
        disc = math.exp(-self.rate * self.expiry)
        c: torch.Tensor = s * torch.special.ndtr(d1) - self.strike * disc * torch.special.ndtr(
            d1 - sd
        )
        return c.unsqueeze(1)


def paths(setup: CallSetup, x: torch.Tensor, z: torch.Tensor
          ) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    """One path per row of x = (S0, sigma), driven by the normals z: the discounted payoff
    (n, 1) and its pathwise derivatives to S0 and sigma (n, 2)."""
    s0, v, t = x[:, 0], x[:, 1], setup.expiry
    st = s0 * torch.exp((setup.rate - 0.5 * v * v) * t + v * math.sqrt(t) * z)
    disc = math.exp(-setup.rate * t)
    itm = (st > setup.strike).to(DTYPE)
    payoff = disc * torch.clamp(st - setup.strike, min=0.0)
    d_s0 = disc * itm * st / s0
    d_vol = disc * itm * st * (math.sqrt(t) * z - v * t)
    return payoff.unsqueeze(1), torch.stack([d_s0, d_vol], dim=1)


def samples(setup: CallSetup, n: int, seed: int
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    """n random inputs, one path each: x (n, 2), payoff (n, 1), pathwise derivatives (n, 2)."""
    if n < 2:
        raise InvalidParameterError("need at least two samples")
    x = setup.inputs(n, seed)
    z = torch.randn(n, generator=torch.Generator().manual_seed(seed + 1), dtype=DTYPE)
    y, dydx = paths(setup, x, z)
    return x, y, dydx
