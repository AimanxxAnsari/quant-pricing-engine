"""Greeks by bump-and-reprice: works with any engine, so it checks the analytic Greeks and,
later, gives Greeks for engines that have no formula of their own.

Central differences, error O(h^2): f'(x) ~ (f(x + h) - f(x - h)) / 2h and
f''(x) ~ (f(x + h) - 2 f(x) + f(x - h)) / h^2. Steps are relative to the input's size. Too
small a step loses digits to rounding (error ~ machine epsilon / h); too large a step adds
truncation error (~ h^2). Relative steps of 1e-4 balance the two for prices near 1 to 100.
"""

from __future__ import annotations

from dataclasses import replace

from quant_pricing.analytic import Greeks
from quant_pricing.core import Bachelier, BlackScholes, Model, PricingEngine, VanillaOption
from quant_pricing.errors import InvalidParameterError

REL_STEP = 1e-4


def _underlying(model: Model) -> tuple[str, float]:
    return ("spot", model.spot) if isinstance(model, BlackScholes) else ("forward", model.forward)


def _vol(model: Model) -> tuple[str, float]:
    return ("normal_vol", model.normal_vol) if isinstance(model, Bachelier) else ("vol", model.vol)


def bump_greeks(
    engine: PricingEngine, option: VanillaOption, model: Model, rel_step: float = REL_STEP
) -> Greeks:
    """Delta, gamma, vega, theta and rho of ``engine``'s price by central differences."""
    if option.expiry <= 0:
        raise InvalidParameterError("bumped Greeks need expiry > 0")

    def p(o: VanillaOption = option, /, **changes: float) -> float:
        return engine.price(o, replace(model, **changes))  # type: ignore[arg-type]

    v0 = p()
    name, x = _underlying(model)
    hx = rel_step * max(abs(x), 1.0)
    up, down = p(**{name: x + hx}), p(**{name: x - hx})
    vname, vol = _vol(model)
    hv = rel_step * max(vol, 1.0)
    ht = rel_step * min(option.expiry, 1.0)
    shorter, longer = (
        replace(option, expiry=option.expiry - ht),
        replace(option, expiry=option.expiry + ht),
    )
    hr = rel_step
    return Greeks(
        price=v0,
        delta=(up - down) / (2 * hx),
        gamma=(up - 2 * v0 + down) / hx**2,
        vega=(p(**{vname: vol + hv}) - p(**{vname: max(vol - hv, 0.0)}))
        / (vol + hv - max(vol - hv, 0.0)),
        # calendar time moves forward, so the remaining life shrinks
        theta=(p(shorter) - p(longer)) / (2 * ht),
        rho=(p(rate=model.rate + hr) - p(rate=model.rate - hr)) / (2 * hr),
    )
