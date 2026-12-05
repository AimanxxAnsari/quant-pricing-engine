// Exceptions thrown by the C++ core. They mirror quant_pricing.errors, and the Python bindings
// translate each one into its Python counterpart, so callers see the same error either way.
#pragma once

#include <stdexcept>
#include <string>

namespace qpe {

// Base class for every error thrown on purpose by the library.
class PricingError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Bad input at a public boundary.
class PricingInputError : public PricingError {
 public:
  using PricingError::PricingError;
};

// A volatility that is negative, NaN or infinite.
class InvalidVolatilityError : public PricingInputError {
 public:
  using PricingInputError::PricingInputError;
};

// Any other parameter outside its valid range.
class InvalidParameterError : public PricingInputError {
 public:
  using PricingInputError::PricingInputError;
};

// An engine asked to price something it cannot.
class UnsupportedProductError : public PricingError {
 public:
  using PricingError::PricingError;
};

// A numerical method that did not reach its tolerance.
class ConvergenceError : public PricingError {
 public:
  using PricingError::PricingError;
};

}  // namespace qpe
