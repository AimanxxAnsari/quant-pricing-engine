"""A small fully connected network and a deterministic training loop.

Inputs and outputs are standardised inside the model (fixed from the training data), so the
network sees numbers of order one and callers use natural units. Everything is float64 on the
CPU, and training is deterministic for a given seed: same seed, same weights, same results.

The activation matters for Greeks: a ReLU network is piecewise linear, so its second derivative
(gamma) is zero almost everywhere; softplus is smooth (Huge and Savine use it for that reason).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from quant_pricing.errors import InvalidParameterError

Activation = Literal["softplus", "relu"]
DTYPE = torch.float64


@dataclass(frozen=True)
class TrainConfig:
    hidden: int = 64
    depth: int = 4  # hidden layers
    activation: Activation = "softplus"
    steps: int = 3000  # optimiser steps
    batch: int = 4096
    lr: float = 3e-3  # Adam, decayed by cosine annealing to lr / 100
    seed: int = 0

    def __post_init__(self) -> None:
        if self.hidden < 1 or self.depth < 1 or self.steps < 1 or self.batch < 1:
            raise InvalidParameterError("hidden, depth, steps and batch must be positive")
        if self.activation not in ("softplus", "relu") or not self.lr > 0:
            raise InvalidParameterError("activation softplus or relu, and lr > 0")


def deterministic(seed: int) -> None:
    """Seed torch and make its kernels deterministic (CPU)."""
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


class Mlp(nn.Module):
    """x (n, d_in) in natural units -> y (n, d_out) in natural units."""

    x_mean: torch.Tensor
    x_std: torch.Tensor
    y_mean: torch.Tensor
    y_std: torch.Tensor

    def __init__(self, x: torch.Tensor, y: torch.Tensor, cfg: TrainConfig) -> None:
        super().__init__()
        if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0] or x.shape[0] < 2:
            raise InvalidParameterError("x and y must be 2-d with the same number of rows (>= 2)")
        act: type[nn.Module] = nn.Softplus if cfg.activation == "softplus" else nn.ReLU
        layers: list[nn.Module] = []
        width = x.shape[1]
        for _ in range(cfg.depth):
            layers += [nn.Linear(width, cfg.hidden, dtype=DTYPE), act()]
            width = cfg.hidden
        layers.append(nn.Linear(width, y.shape[1], dtype=DTYPE))
        self.body = nn.Sequential(*layers)
        self.register_buffer("x_mean", x.mean(0))
        self.register_buffer("x_std", x.std(0).clamp_min(1e-12))
        self.register_buffer("y_mean", y.mean(0))
        self.register_buffer("y_std", y.std(0).clamp_min(1e-12))

    def scaled(self, x: torch.Tensor) -> torch.Tensor:
        """Output in standardised units (what the loss compares)."""
        out: torch.Tensor = self.body((x - self.x_mean) / self.x_std)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scaled(x) * self.y_std + self.y_mean


def fit(x: torch.Tensor, y: torch.Tensor, cfg: TrainConfig, dydx: torch.Tensor | None = None,
        weight: float = 1.0) -> tuple[Mlp, list[float]]:  # fmt: skip
    """Train on mean squared error in standardised units; returns the model and the loss at
    each step (on the step's batch).

    Differential training (Huge and Savine 2020): with ``dydx`` (n, d_in), the derivatives of a
    single output y to the inputs, the loss adds ``weight`` x the mean squared error of the
    network's own input derivatives, also in standardised units (dy/dx scaled by
    std(x) / std(y)), averaged over the inputs.
    """
    if dydx is not None and (y.shape[1] != 1 or dydx.shape != x.shape):
        raise InvalidParameterError("dydx needs one output and the shape of x")
    if weight < 0:
        raise InvalidParameterError("weight must be non-negative")
    deterministic(cfg.seed)
    model = Mlp(x, y, cfg)
    target = (y - model.y_mean) / model.y_std
    target_d = None if dydx is None else dydx * model.x_std / model.y_std
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.steps, eta_min=cfg.lr / 100)
    gen = torch.Generator().manual_seed(cfg.seed)
    n, history = x.shape[0], []
    for _ in range(cfg.steps):
        idx = torch.randperm(n, generator=gen)[: min(cfg.batch, n)]
        xb = x[idx].requires_grad_(target_d is not None)
        out = model.scaled(xb)
        loss = torch.mean((out - target[idx]) ** 2)
        if target_d is not None:
            (g,) = torch.autograd.grad(out.sum(), xb, create_graph=True)
            loss = loss + weight * torch.mean((g * model.x_std - target_d[idx]) ** 2)
        opt.zero_grad()
        torch.autograd.backward(loss)
        opt.step()
        sched.step()
        history.append(float(loss.detach()))
    if not math.isfinite(history[-1]):
        raise InvalidParameterError("training diverged (non-finite loss); lower the learning rate")
    model.eval()
    return model, history
