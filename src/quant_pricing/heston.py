"""The Heston model: characteristic function, COS pricing and the Lewis integral.

Dynamics, written for the forward F_t to expiry (so the drift is zero and rates only discount):

    dF_t / F_t = sqrt(v_t) dW_1,     dv_t = kappa (theta - v_t) dt + xi sqrt(v_t) dW_2,
    d<W_1, W_2> = rho dt

v0: initial variance, kappa: speed of mean reversion, theta: long-run variance, xi: vol of
variance, rho: correlation between price and variance shocks (negative: the usual skew). All
per year. The Feller condition 2 kappa theta >= xi^2 keeps v_t away from zero; it is reported,
not enforced, because fitted market parameters often break it.

**Characteristic function** of z = ln(F_T / F), phi(u) = E[exp(i u z)] = exp(C + D v0), with
beta = kappa - rho xi i u and d = sqrt(beta^2 + xi^2 (i u + u^2)). Heston's original form uses
g = (beta + d) / (beta - d) and exp(+d T); Albrecher, Mayer, Schoutens and Tistaert (2007,
"The little Heston trap") show that the complex log in it jumps across branches for long
expiries, giving wrong prices. Their form, used by default here:

    g = (beta - d) / (beta + d)
    D = (beta - d) / xi^2 * (1 - exp(-d T)) / (1 - g exp(-d T))
    C = kappa theta / xi^2 * ((beta - d) T - 2 ln((1 - g exp(-d T)) / (1 - g)))

**COS method** (Fang and Oosterlee 2008). The density of y = ln(F_T / K) is expanded in cosines
on [a, b]; a European put is then

    P = D K sum'_k Re[phi(u_k) exp(i u_k (x - a))] V_k,   u_k = k pi / (b - a),  x = ln(F / K)

with closed-form payoff coefficients V_k (``_put_coefficients``) and the first term halved.
Puts are priced and calls follow from parity, since the put payoff is bounded and so less
sensitive to the truncation range. The range follows Fang and Oosterlee:
[x + c1 -/+ L sqrt(c2 + sqrt(|c4|))], with c1, c2, c4 the first, second and fourth cumulants of z
(from the cumulant generating function by finite differences); the c4 term widens it for
Heston's fat tails. The width is the same for every strike, so phi(u_k) is computed once per
expiry. N must then be large enough that the top frequency pi N / (b - a) reaches the point
where phi has decayed to nothing; it is chosen that way by default. With a fixed N = 1,024,
one tested case (xi = 1, rho = -0.9) was still off by 4e-5, because phi decays slowly there.

**Lewis (2001)** gives an independent check, one numerical integral per price:

    C = D (F - sqrt(F K) / pi * int_0^inf Re[exp(i u x) phi(u - i/2)] / (u^2 + 1/4) du)

integrated adaptively up to the point where |phi| < 1e-14 (``cf_cutoff``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad

from quant_pricing.core import Exercise, VanillaOption
from quant_pricing.errors import ConvergenceError, InvalidParameterError, UnsupportedProductError
from quant_pricing.paths import FloatArray

ComplexArray = NDArray[np.complex128]
Formulation = Literal["little trap", "original"]
COS_MIN_TERMS = 256
COS_MAX_TERMS = 65536
CF_TAIL = 1e-14  # |phi(u)| below this is treated as zero (prices are relative to F ~ 1)
COS_RANGE_L = 12.0
CUMULANT_STEP = 1e-4
CUMULANT_STEP_4 = 0.02  # c4 needs a larger step; checked stable from 0.02 to 0.05


@dataclass(frozen=True)
class HestonParams:
    """v0, theta: variances (vol squared) per year; kappa: per year; xi: vol of variance;
    rho in (-1, 1)."""

    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float

    def __post_init__(self) -> None:
        vals = (self.v0, self.kappa, self.theta, self.xi, self.rho)
        if not all(math.isfinite(v) for v in vals):
            raise InvalidParameterError("Heston parameters must be finite")
        if self.v0 < 0 or self.kappa <= 0 or self.theta < 0 or self.xi <= 0:
            raise InvalidParameterError("Heston needs v0, theta >= 0 and kappa, xi > 0")
        if not -1 < self.rho < 1:
            raise InvalidParameterError("Heston needs -1 < rho < 1")

    @property
    def feller(self) -> bool:
        """2 kappa theta >= xi^2: the variance never reaches zero."""
        return 2 * self.kappa * self.theta >= self.xi**2

    def as_tuple(self) -> tuple[float, float, float, float, float]:
        return self.v0, self.kappa, self.theta, self.xi, self.rho


@dataclass(frozen=True)
class Heston:
    """Heston model for one forward: F (price units), rate r (continuously compounded,
    for discounting only) and the parameters."""

    forward: float
    rate: float
    params: HestonParams

    def __post_init__(self) -> None:
        if not self.forward > 0 or not math.isfinite(self.rate):
            raise InvalidParameterError("Heston needs a positive forward and a finite rate")

    def discount(self, t: float) -> float:
        return math.exp(-self.rate * t)


def _clog1p(z: ComplexArray) -> ComplexArray:
    """log(1 + z) accurate for small complex z (NumPy's complex log1p is not)."""
    x, y = z.real, z.imag
    return np.asarray(0.5 * np.log1p(2 * x + x * x + y * y) + 1j * np.arctan2(y, 1 + x))


def char_function(
    u: ArrayLike, t: float, p: HestonParams, formulation: Formulation = "little trap"
) -> ComplexArray:
    """E[exp(i u ln(F_T / F))] for complex ``u``."""
    uu = np.asarray(u, dtype=complex)
    beta = p.kappa - p.rho * p.xi * 1j * uu
    d = np.sqrt(beta**2 + p.xi**2 * (1j * uu + uu**2))
    if formulation == "little trap":
        # beta - d = -xi^2 q / (beta + d), so the 1 / xi^2 factors cancel exactly instead of
        # numerically; without this a small xi loses every digit
        q = 1j * uu + uu**2
        bd = beta + d
        g = -(p.xi**2) * q / bd**2  # (beta - d) / (beta + d)
        e = np.exp(-d * t)
        dd = -q / bd * (1 - e) / (1 - g * e)
        logs = (_clog1p(-g * e) - _clog1p(-g)) / p.xi**2
        cc = p.kappa * p.theta * (-q / bd * t - 2 * logs)
    elif formulation == "original":
        # Heston's form; the ratio (1 - g e^{dT}) / (1 - g) is rewritten with e^{-dT} so it does
        # not overflow, but its log is still taken on the principal branch, which is the trap.
        # It can also divide by zero; the NaN that follows is caught by the callers.
        with np.errstate(all="ignore"):
            g = (beta + d) / (beta - d)
            e = np.exp(-d * t)
            ratio = (e - g) / ((1 - g) * e)
            dd = (beta + d) / p.xi**2 * (e - 1) / (e - g)
            cc = p.kappa * p.theta / p.xi**2 * ((beta + d) * t - 2 * np.log(ratio))
    else:
        raise InvalidParameterError(f"unknown formulation {formulation!r}")
    return np.asarray(np.exp(cc + dd * p.v0), dtype=complex)


def cumulants(t: float, p: HestonParams) -> tuple[float, float, float]:
    """Mean, variance and fourth cumulant of ln(F_T / F), from the cumulant generating function
    K(s) = ln E[exp(s z)] = ln phi(-i s) by central differences (K(0) = 0). The mean and
    variance use a small step (accurate to about 1e-8); the fourth cumulant only sets the COS
    range, so it uses a larger step that keeps rounding noise down."""

    def k_at(s: float) -> float:
        return float(np.log(char_function(-1j * s, t, p)).real)

    h = CUMULANT_STEP
    mean = (k_at(h) - k_at(-h)) / (2 * h)
    var = (k_at(h) + k_at(-h)) / h**2
    h4 = CUMULANT_STEP_4
    ks = [k_at(j * h4) for j in (-2, -1, 1, 2)]
    c4 = (ks[0] - 4 * ks[1] - 4 * ks[2] + ks[3]) / h4**4
    if not (math.isfinite(mean) and var > 0 and math.isfinite(c4)):
        raise ConvergenceError(f"Heston cumulants came out as {mean}, {var}, {c4}")
    return mean, var, c4


def cf_cutoff(t: float, p: HestonParams, shift: complex = 0.0) -> float:
    """Smallest u (doubling from 10 / sd) with |phi(u + shift)| < CF_TAIL: past it the
    characteristic function is zero to the precision that matters."""
    u = 10.0 / math.sqrt(cumulants(t, p)[1])
    while abs(complex(char_function(u + shift, t, p))) > CF_TAIL:
        u *= 2
        if u > 1e9:
            raise ConvergenceError("Heston characteristic function does not decay")
    return u


def _put_coefficients(a: FloatArray, b: FloatArray, k: FloatArray) -> FloatArray:
    """V_k / K for a put on y = ln(F_T / K): 2 / (b - a) * (psi_k(a, 0) - chi_k(a, 0)).
    a, b: (n_strikes, 1); k: (1, N). Returns (n_strikes, N)."""
    w = k * math.pi / (b - a)
    # chi_k(a, 0) = int_a^0 e^y cos(w (y - a)) dy
    chi = (np.cos(-w * a) - np.exp(a) + w * np.sin(-w * a)) / (1 + w**2)
    # psi_k(a, 0) = int_a^0 cos(w (y - a)) dy
    with np.errstate(divide="ignore", invalid="ignore"):
        psi = np.where(k == 0, -a, np.sin(-w * a) / w)
    return np.asarray(2.0 / (b - a) * (psi - chi), dtype=float)


def cos_prices(
    model: Heston,
    strikes: ArrayLike,
    expiry: float,
    is_call: ArrayLike,
    n_terms: int | None = None,
    range_l: float = COS_RANGE_L,
) -> FloatArray:
    """European prices for many strikes on one expiry by the COS method.

    n_terms: number of cosine terms; by default the smallest number (at least COS_MIN_TERMS)
    whose top frequency pi N / (b - a) reaches ``cf_cutoff``, so the expansion uses all of the
    characteristic function that is not negligible."""
    k_arr = np.atleast_1d(np.asarray(strikes, dtype=float))
    call = np.broadcast_to(np.asarray(is_call, dtype=bool), k_arr.shape)
    if expiry <= 0 or np.any(~(k_arr > 0)) or (n_terms is not None and n_terms < 2):
        raise InvalidParameterError("COS needs expiry > 0, strikes > 0 and at least 2 terms")
    f = model.forward
    c1, c2, c4 = cumulants(expiry, model.params)
    x = np.log(f / k_arr)[:, None]
    # Fang and Oosterlee's range: the fourth cumulant widens it for Heston's fat tails
    half = range_l * math.sqrt(c2 + math.sqrt(abs(c4)))
    a, b = x + c1 - half, x + c1 + half
    if n_terms is None:
        needed = math.ceil(cf_cutoff(expiry, model.params) * 2 * half / math.pi)
        if needed > COS_MAX_TERMS:
            raise ConvergenceError(f"COS would need {needed} terms (cap {COS_MAX_TERMS})")
        n_terms = max(COS_MIN_TERMS, needed)
    k = np.arange(n_terms, dtype=float)[None, :]
    u = k * math.pi / (2 * half)  # b - a = 2 half for every strike
    phi = char_function(u, expiry, model.params)
    terms = (phi * np.exp(1j * u * (x - a))).real * _put_coefficients(a, b, k)
    terms[:, 0] *= 0.5
    put = model.discount(expiry) * k_arr * terms.sum(axis=1)
    call_price = put + model.discount(expiry) * (f - k_arr)
    return np.asarray(np.where(call, call_price, put), dtype=float)


def lewis_price(
    model: Heston,
    strike: float,
    expiry: float,
    is_call: bool,
    formulation: Formulation = "little trap",
) -> float:
    """One European price by the Lewis integral (adaptive quadrature to 1e-12)."""
    if expiry <= 0 or strike <= 0:
        raise InvalidParameterError("Lewis needs expiry > 0 and strike > 0")
    f, x = model.forward, math.log(model.forward / strike)

    def integrand(u: float) -> float:
        phi = complex(char_function(u - 0.5j, expiry, model.params, formulation))
        return float((np.exp(1j * u * x) * phi).real / (u * u + 0.25))

    # a finite upper limit: far out u^2 overflows and the integrand is zero to machine precision
    upper = cf_cutoff(expiry, model.params, -0.5j)
    value, err = quad(integrand, 0.0, upper, epsabs=1e-12, epsrel=1e-12, limit=1000)
    if not math.isfinite(value) or err > 1e-7:
        raise ConvergenceError(f"Lewis integral did not converge (error estimate {err:.1e})")
    call = model.discount(expiry) * (f - math.sqrt(f * strike) / math.pi * value)
    return call if is_call else call - model.discount(expiry) * (f - strike)


def _check(option: VanillaOption, model: object) -> Heston:
    if not isinstance(model, Heston):
        raise UnsupportedProductError("Heston engines price under a Heston model")
    if option.exercise is not Exercise.EUROPEAN:
        raise UnsupportedProductError("Heston engines price European options")
    return model


@dataclass(frozen=True)
class HestonCOSEngine:
    """price(option, Heston) by the COS method."""

    n_terms: int | None = None  # None: chosen from the characteristic function's decay
    range_l: float = COS_RANGE_L

    def price(self, option: VanillaOption, model: Heston) -> float:
        m = _check(option, model)
        if option.expiry == 0:
            return float(option.payoff(np.array([m.forward]))[0])
        return float(cos_prices(m, option.strike, option.expiry, option.sign > 0,
                                self.n_terms, self.range_l)[0])  # fmt: skip


@dataclass(frozen=True)
class HestonLewisEngine:
    """price(option, Heston) by the Lewis integral (slower; an independent check)."""

    formulation: Formulation = "little trap"

    def price(self, option: VanillaOption, model: Heston) -> float:
        m = _check(option, model)
        if option.expiry == 0:
            return float(option.payoff(np.array([m.forward]))[0])
        return lewis_price(m, option.strike, option.expiry, option.sign > 0, self.formulation)
