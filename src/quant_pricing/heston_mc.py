"""Heston Monte Carlo: Andersen's QE scheme and full-truncation Euler, as checks on COS.

The variance in Heston can touch zero (always, when the Feller condition fails), so a plain
Euler step can make it negative. Two ways to step v over dt:

* **Full-truncation Euler** (Lord, Koekkoek and van Dijk 2010): use v+ = max(v, 0) in the drift
  and diffusion. Simple, but biased at large steps.
* **Quadratic-exponential, QE** (Andersen 2008): match the exact conditional mean m and
  variance s^2 of v_{t+dt} given v_t. With psi = s^2 / m^2:
  psi <= 1.5: v' = a (b + Z)^2 (a scaled non-central chi-square with one degree of freedom),
  b^2 = 2/psi - 1 + sqrt(2/psi) sqrt(2/psi - 1), a = m / (1 + b^2);
  psi > 1.5: v' = 0 with probability p = (psi - 1) / (psi + 1), else exponential with rate
  beta = (1 - p) / m.

The log forward then steps with the trapezoidal rule (gamma1 = gamma2 = 1/2):

    ln F' = ln F + K0 + K1 v + K2 v' + sqrt(K3 v + K4 v') Z_F

K1 = dt/2 (kappa rho / xi - 1/2) - rho / xi, K2 = dt/2 (kappa rho / xi - 1/2) + rho / xi,
K3 = K4 = dt/2 (1 - rho^2), and K0 chosen per path so that E[F'] = F exactly (Andersen's
martingale correction): K0 = -ln M - (K1 + K3/2) v, with M = E[exp((K2 + K4/2) v')] in closed
form for each branch.

Each path uses one uniform per step for the variance (Z = Phi^{-1}(U) in the quadratic branch)
and one normal for the forward, from a seeded NumPy Generator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.special import ndtri

from quant_pricing.core import VanillaOption
from quant_pricing.errors import InvalidParameterError
from quant_pricing.heston import Heston, HestonParams, _check
from quant_pricing.montecarlo import Estimate
from quant_pricing.paths import FloatArray

PSI_CRITICAL = 1.5
Scheme = Literal["qe", "euler"]


def _qe_step(
    v: FloatArray, u: FloatArray, p: HestonParams, dt: float
) -> tuple[FloatArray, FloatArray]:
    """One QE variance step; returns (v', ln M) where M = E[exp(A v') | v] with
    A = K2 + K4 / 2, for the martingale correction."""
    ek = math.exp(-p.kappa * dt)
    m = p.theta + (v - p.theta) * ek
    s2 = v * p.xi**2 * ek * (1 - ek) / p.kappa + p.theta * p.xi**2 * (1 - ek) ** 2 / (2 * p.kappa)
    psi = s2 / np.maximum(m * m, 1e-300)
    k2 = 0.5 * dt * (p.kappa * p.rho / p.xi - 0.5) + p.rho / p.xi
    big_a = k2 + 0.25 * dt * (1 - p.rho**2)
    quad = psi <= PSI_CRITICAL
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 2.0 / psi
        b2 = np.where(quad, inv - 1 + np.sqrt(inv) * np.sqrt(np.maximum(inv - 1, 0)), 0.0)
        a = m / (1 + b2)
        z = ndtri(u)
        v_quad = a * (np.sqrt(b2) + z) ** 2
        prob = (psi - 1) / (psi + 1)
        beta = (1 - prob) / m
        v_exp = np.where(u <= prob, 0.0, np.log((1 - prob) / (1 - u)) / beta)
        log_m_quad = big_a * b2 * a / (1 - 2 * big_a * a) - 0.5 * np.log(1 - 2 * big_a * a)
        log_m_exp = np.log(prob + beta * (1 - prob) / (beta - big_a))
    v_new = np.where(quad, v_quad, v_exp)
    log_m = np.where(quad, log_m_quad, log_m_exp)
    if not np.all(np.isfinite(log_m)):
        raise InvalidParameterError(
            "QE martingale correction undefined: step too large for these parameters"
        )
    return np.asarray(v_new, dtype=float), np.asarray(log_m, dtype=float)


def terminal_forwards(
    model: Heston, expiry: float, steps: int, paths: int, seed: int, scheme: Scheme = "qe"
) -> FloatArray:
    """F_T on ``paths`` paths with ``steps`` equal time steps."""
    if expiry <= 0 or steps < 1 or paths < 2:
        raise InvalidParameterError("need expiry > 0, steps >= 1 and paths >= 2")
    p, dt = model.params, expiry / steps
    rng = np.random.default_rng(seed)
    v = np.full(paths, p.v0)
    x = np.zeros(paths)  # ln(F_t / F)
    k1 = 0.5 * dt * (p.kappa * p.rho / p.xi - 0.5) - p.rho / p.xi
    k2 = 0.5 * dt * (p.kappa * p.rho / p.xi - 0.5) + p.rho / p.xi
    k3 = 0.5 * dt * (1 - p.rho**2)
    for _ in range(steps):
        u, zf = rng.random(paths), rng.standard_normal(paths)
        if scheme == "qe":
            v_new, log_m = _qe_step(v, u, p, dt)
            k0 = -log_m - (k1 + 0.5 * k3) * v
            x += k0 + k1 * v + k2 * v_new + np.sqrt(k3 * (v + v_new)) * zf
        elif scheme == "euler":
            zv = ndtri(u)
            vp = np.maximum(v, 0.0)
            x += -0.5 * vp * dt + np.sqrt(vp * dt) * (p.rho * zv + math.sqrt(1 - p.rho**2) * zf)
            v_new = v + p.kappa * (p.theta - vp) * dt + p.xi * np.sqrt(vp * dt) * zv
        else:
            raise InvalidParameterError(f"unknown scheme {scheme!r}")
        v = v_new
    return np.asarray(model.forward * np.exp(x), dtype=float)


def log_forward_paths(
    params: HestonParams, times: FloatArray, steps_per_year: int, paths: int, seed: int
) -> FloatArray:
    """ln(F_t / F_0) at each of ``times`` (increasing, years), QE scheme with at least one step
    per interval and about ``steps_per_year`` overall. Shape (paths, len(times))."""
    t = np.asarray(times, dtype=float)
    if t.size == 0 or t[0] <= 0 or np.any(np.diff(t) <= 0) or paths < 2 or steps_per_year < 1:
        raise InvalidParameterError("need increasing positive times, paths >= 2, steps >= 1")
    p = params
    rng = np.random.default_rng(seed)
    v = np.full(paths, p.v0)
    x = np.zeros(paths)
    out = np.empty((paths, t.size))
    prev = 0.0
    for j, tj in enumerate(t):
        n = max(1, math.ceil((tj - prev) * steps_per_year))
        dt = (tj - prev) / n
        k1 = 0.5 * dt * (p.kappa * p.rho / p.xi - 0.5) - p.rho / p.xi
        k2 = 0.5 * dt * (p.kappa * p.rho / p.xi - 0.5) + p.rho / p.xi
        k3 = 0.5 * dt * (1 - p.rho**2)
        for _ in range(n):
            u, zf = rng.random(paths), rng.standard_normal(paths)
            v_new, log_m = _qe_step(v, u, p, dt)
            k0 = -log_m - (k1 + 0.5 * k3) * v
            x += k0 + k1 * v + k2 * v_new + np.sqrt(k3 * (v + v_new)) * zf
            v = v_new
        out[:, j] = x
        prev = tj
    return out


@dataclass(frozen=True)
class HestonMonteCarloEngine:
    """price(option, Heston) by simulation. steps: time steps over the option's life."""

    paths: int = 200_000
    steps: int = 50
    seed: int = 1
    scheme: Scheme = "qe"

    def estimate(self, option: VanillaOption, model: Heston) -> Estimate:
        m = _check(option, model)
        f_t = terminal_forwards(m, option.expiry, self.steps, self.paths, self.seed, self.scheme)
        pay = m.discount(option.expiry) * option.payoff(f_t)
        return Estimate(float(pay.mean()), float(pay.std(ddof=1) / math.sqrt(pay.size)))

    def price(self, option: VanillaOption, model: Heston) -> float:
        return self.estimate(option, model).value
