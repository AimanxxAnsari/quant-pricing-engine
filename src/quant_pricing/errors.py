"""The library's exceptions: one small family, so callers can catch exactly what they mean.

Each class also subclasses the built-in exception it stands for, so code that catches the
built-in keeps working. The rule is to fail loudly: a wrong price returned quietly is worse
than an exception.

    PricingError
    |-- PricingInputError (ValueError)        bad input at a public boundary
    |   |-- InvalidVolatilityError            negative, NaN or infinite volatility
    |   `-- InvalidParameterError             any other parameter outside its valid range
    |-- UnsupportedProductError               an engine asked to price something it cannot
    |   (NotImplementedError)                 (for example a closed form for an American put)
    `-- ConvergenceError (ArithmeticError)    a numerical method that did not converge
"""

from __future__ import annotations


class PricingError(Exception):
    """Base class for every error raised on purpose by the library."""


class PricingInputError(PricingError, ValueError):
    """Bad input passed to a public function or constructor."""


class InvalidVolatilityError(PricingInputError):
    """A volatility that is negative, NaN or infinite."""


class InvalidParameterError(PricingInputError):
    """A parameter outside its valid range (a negative expiry, a non-positive spot, ...)."""


class UnsupportedProductError(PricingError, NotImplementedError):
    """The engine has no method for this instrument and model combination."""


class ConvergenceError(PricingError, ArithmeticError):
    """A numerical method (root finder, iteration) failed to reach its tolerance."""
