"""Type stubs for the compiled C++ core (cpp/bindings/module.cpp)."""

from enum import Enum

import numpy as np
from numpy.typing import NDArray

class OptionKind(Enum):
    CALL = ...
    PUT = ...

class Greeks:
    @property
    def price(self) -> float: ...
    @property
    def delta(self) -> float: ...
    @property
    def gamma(self) -> float: ...
    @property
    def vega(self) -> float: ...
    @property
    def theta(self) -> float: ...
    @property
    def rho(self) -> float: ...

def black_scholes_price(
    kind: OptionKind,
    spot: float,
    strike: float,
    expiry: float,
    rate: float,
    dividend: float,
    vol: float,
) -> float: ...
def black76_price(
    kind: OptionKind, forward: float, strike: float, expiry: float, rate: float, vol: float
) -> float: ...
def bachelier_price(
    kind: OptionKind, forward: float, strike: float, expiry: float, rate: float, normal_vol: float
) -> float: ...
def black_scholes_greeks(
    kind: OptionKind,
    spot: float,
    strike: float,
    expiry: float,
    rate: float,
    dividend: float,
    vol: float,
) -> Greeks: ...
def black76_greeks(
    kind: OptionKind, forward: float, strike: float, expiry: float, rate: float, vol: float
) -> Greeks: ...
def bachelier_greeks(
    kind: OptionKind, forward: float, strike: float, expiry: float, rate: float, normal_vol: float
) -> Greeks: ...

class Dynamics(Enum):
    LOGNORMAL = ...
    NORMAL = ...

class Estimate:
    @property
    def value(self) -> float: ...
    @property
    def std_error(self) -> float: ...

def inverse_normal_cdf(p: float) -> float: ...
def pcg64_raw(state_hi: int, state_lo: int, inc_hi: int, inc_lo: int, n: int) -> list[int]: ...
def mc_european(
    kind: OptionKind,
    forward: float,
    strike: float,
    expiry: float,
    vol: float,
    discount: float,
    dynamics: Dynamics,
    n_paths: int,
    seed: int,
    antithetic: bool,
    control_variate: bool,
) -> Estimate: ...
def mc_european_from_normals(
    kind: OptionKind,
    forward: float,
    strike: float,
    expiry: float,
    vol: float,
    discount: float,
    dynamics: Dynamics,
    z: NDArray[np.float64],
    antithetic: bool,
    control_variate: bool,
) -> Estimate: ...

class Scheme(Enum):
    EXPLICIT = ...
    IMPLICIT = ...
    CRANK_NICOLSON = ...

def binomial_price(
    kind: OptionKind,
    american: bool,
    spot: float,
    strike: float,
    expiry: float,
    rate: float,
    dividend: float,
    vol: float,
    steps: int,
) -> float: ...
def pde_price(
    kind: OptionKind,
    american: bool,
    spot: float,
    strike: float,
    expiry: float,
    rate: float,
    dividend: float,
    vol: float,
    scheme: Scheme,
    space_steps: int,
    time_steps: int,
    width: float,
    rannacher_steps: int,
) -> float: ...
def lsm_price(
    kind: OptionKind,
    american: bool,
    spot: float,
    strike: float,
    expiry: float,
    rate: float,
    dividend: float,
    vol: float,
    n_paths: int,
    steps: int,
    degree: int,
    seed: int,
) -> Estimate: ...
def lsm_price_from_normals(
    kind: OptionKind,
    american: bool,
    spot: float,
    strike: float,
    expiry: float,
    rate: float,
    dividend: float,
    vol: float,
    degree: int,
    z_fit: NDArray[np.float64],
    z_price: NDArray[np.float64],
) -> Estimate: ...
def black_scholes_prices(
    kind: OptionKind,
    spot: float,
    strikes: NDArray[np.float64],
    expiry: float,
    rate: float,
    dividend: float,
    vol: float,
) -> NDArray[np.float64]: ...
def heston_cos_prices(
    forward: float,
    rate: float,
    v0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    strikes: NDArray[np.float64],
    expiry: float,
    is_call: NDArray[np.bool_],
    n_terms: int = 0,
) -> list[float]: ...
def build_info() -> dict[str, str]: ...
