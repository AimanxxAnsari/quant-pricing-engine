// Closed forms against textbook values and identities. The Python suite also checks these
// functions against the Python reference to 1e-12 through the bindings.
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <numbers>

#include "qpe/analytic.hpp"
#include "qpe/errors.hpp"

namespace {

using qpe::OptionKind;

TEST(BlackScholes, HullExample15_6) {
  // Hull, Options, Futures and Other Derivatives, Example 15.6: c = 4.76, p = 0.81
  EXPECT_NEAR(qpe::black_scholes_price(OptionKind::Call, 42, 40, 0.5, 0.10, 0.0, 0.20), 4.7594,
              1e-4);
  EXPECT_NEAR(qpe::black_scholes_price(OptionKind::Put, 42, 40, 0.5, 0.10, 0.0, 0.20), 0.8086,
              1e-4);
}

TEST(Black76, HullExample18_6) {
  EXPECT_NEAR(qpe::black76_price(OptionKind::Put, 20, 20, 4.0 / 12, 0.09, 0.25), 1.1166, 1e-4);
}

TEST(Bachelier, AtTheMoneyClosedForm) {
  const double expected = std::exp(-0.03 * 0.5) * 8.0 * std::sqrt(0.5 / (2 * std::numbers::pi));
  EXPECT_NEAR(qpe::bachelier_price(OptionKind::Call, 70, 70, 0.5, 0.03, 8.0), expected, 1e-13);
  // a negative forward is fine in the normal model (WTI, 20 April 2020)
  const double c = qpe::bachelier_price(OptionKind::Call, -37.6, -10, 1.0 / 12, 0.0, 30.0);
  const double p = qpe::bachelier_price(OptionKind::Put, -37.6, -10, 1.0 / 12, 0.0, 30.0);
  EXPECT_NEAR(c - p, -27.6, 1e-12);
}

class Parity : public ::testing::TestWithParam<double> {};

TEST_P(Parity, CallMinusPutIsTheDiscountedForward) {
  const double k = GetParam();
  const double s = 100, t = 0.8, r = 0.04, q = 0.015, vol = 0.3;
  const double c = qpe::black_scholes_price(OptionKind::Call, s, k, t, r, q, vol);
  const double p = qpe::black_scholes_price(OptionKind::Put, s, k, t, r, q, vol);
  EXPECT_NEAR(c - p, s * std::exp(-q * t) - k * std::exp(-r * t), 1e-12);
}

INSTANTIATE_TEST_SUITE_P(Strikes, Parity, ::testing::Values(1.0, 50.0, 100.0, 150.0, 1000.0));

TEST(BlackScholes, GreeksSatisfyThePde) {
  // theta + (r - q) S delta + 1/2 sigma^2 S^2 gamma - r V = 0
  const double s = 100, r = 0.05, q = 0.02, vol = 0.25;
  for (const double k : {80.0, 100.0, 120.0}) {
    for (const auto kind : {OptionKind::Call, OptionKind::Put}) {
      const auto g = qpe::black_scholes_greeks(kind, s, k, 0.7, r, q, vol);
      const double residual =
          g.theta + (r - q) * s * g.delta + 0.5 * vol * vol * s * s * g.gamma - r * g.price;
      EXPECT_NEAR(residual, 0.0, 1e-11);
    }
  }
}

TEST(BlackScholes, EdgeCases) {
  EXPECT_EQ(qpe::black_scholes_price(OptionKind::Call, 100, 90, 0.0, 0.05, 0.0, 0.25), 10.0);
  EXPECT_NEAR(qpe::black_scholes_price(OptionKind::Call, 100, 90, 1.0, 0.05, 0.0, 0.0),
              100 - 90 * std::exp(-0.05), 1e-12);
  EXPECT_GE(qpe::black_scholes_price(OptionKind::Call, 100, 1e6, 1.0, 0.05, 0.0, 0.2), 0.0);
}

TEST(Errors, BadInputsThrowTheRightType) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(qpe::black_scholes_price(OptionKind::Call, 100, 100, 1, 0, 0, -0.1),
               qpe::InvalidVolatilityError);
  EXPECT_THROW(qpe::black_scholes_price(OptionKind::Call, 0, 100, 1, 0, 0, 0.2),
               qpe::InvalidParameterError);
  EXPECT_THROW(qpe::black_scholes_price(OptionKind::Call, 100, nan, 1, 0, 0, 0.2),
               qpe::InvalidParameterError);
  EXPECT_THROW(qpe::black_scholes_price(OptionKind::Call, 100, 0, 1, 0, 0, 0.2),
               qpe::InvalidParameterError);
  EXPECT_THROW(qpe::black_scholes_greeks(OptionKind::Call, 100, 100, 0, 0, 0, 0.2),
               qpe::InvalidParameterError);
  EXPECT_THROW(qpe::black76_price(OptionKind::Call, -1, 100, 1, 0, 0.2),
               qpe::InvalidParameterError);
}

}  // namespace
