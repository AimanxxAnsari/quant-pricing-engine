// Random numbers and Monte Carlo: inverse normal values, generator reproducibility and moments,
// and Monte Carlo prices against the closed forms.
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "qpe/analytic.hpp"
#include "qpe/errors.hpp"
#include "qpe/montecarlo.hpp"
#include "qpe/random.hpp"

namespace {

using qpe::Dynamics;
using qpe::OptionKind;

TEST(InverseNormal, KnownQuantilesAndSymmetry) {
  EXPECT_DOUBLE_EQ(qpe::inverse_normal_cdf(0.5), 0.0);
  EXPECT_NEAR(qpe::inverse_normal_cdf(0.975), 1.959963984540054, 1e-15);
  EXPECT_NEAR(qpe::inverse_normal_cdf(0.025), -1.959963984540054, 1e-15);
  EXPECT_NEAR(qpe::inverse_normal_cdf(1e-10), -6.361340902404056, 1e-13);
  for (const double p : {1e-300, 1e-20, 0.01, 0.3, 0.7, 0.99}) {
    const double x = qpe::inverse_normal_cdf(p);
    EXPECT_TRUE(std::isfinite(x));
    // Mapping x back to p multiplies a relative error in x by about |x| (9 at p = 1e-20), and
    // libm's erfc differs between platforms in the last bits, so allow 1e-13 relative.
    EXPECT_NEAR(qpe::normal_cdf(x), p, 1e-13 * p);
  }
  EXPECT_THROW(qpe::inverse_normal_cdf(0.0), qpe::InvalidParameterError);
  EXPECT_THROW(qpe::inverse_normal_cdf(1.0), qpe::InvalidParameterError);
}

TEST(Pcg64, SameSeedSameStreamAndSensibleMoments) {
  qpe::Pcg64 a(7), b(7), c(8);
  EXPECT_EQ(a.next(), b.next());
  EXPECT_NE(a.next(), c.next());
  qpe::Pcg64 rng(2026);
  const int n = 400000;
  double sum = 0.0, sum2 = 0.0;
  for (int i = 0; i < n; ++i) {
    const double z = rng.normal();
    sum += z;
    sum2 += z * z;
  }
  EXPECT_NEAR(sum / n, 0.0, 5.0 / std::sqrt(n));
  EXPECT_NEAR(sum2 / n, 1.0, 5.0 * std::sqrt(2.0 / n));
}

class McAgainstClosedForm : public ::testing::TestWithParam<std::tuple<bool, bool>> {};

TEST_P(McAgainstClosedForm, WithinFourStandardErrors) {
  const auto [antithetic, control] = GetParam();
  const double f = 100.0, k = 105.0, t = 0.75, vol = 0.25, d = std::exp(-0.04 * t);
  for (const auto kind : {OptionKind::Call, OptionKind::Put}) {
    const qpe::EuropeanOnForward o{kind, f, k, t, vol, d, Dynamics::Lognormal};
    const auto est = qpe::mc_european(o, {200000, 11, antithetic, control});
    const double exact = qpe::black76_value(qpe::sign_of(kind), f, k, t, vol, d);
    EXPECT_GT(est.std_error, 0.0);
    EXPECT_NEAR(est.value, exact, 4.0 * est.std_error);
    const qpe::EuropeanOnForward n{kind, -5.0, -2.0, t, 20.0, d, Dynamics::Normal};
    const auto en = qpe::mc_european(n, {200000, 11, antithetic, control});
    EXPECT_NEAR(en.value, qpe::bachelier_value(qpe::sign_of(kind), -5.0, -2.0, t, 20.0, d),
                4.0 * std::max(en.std_error, 1e-12));
  }
}

INSTANTIATE_TEST_SUITE_P(Variants, McAgainstClosedForm,
                         ::testing::Combine(::testing::Bool(), ::testing::Bool()));

TEST(MonteCarlo, VarianceReductionAndErrors) {
  const qpe::EuropeanOnForward o{OptionKind::Call, 100, 100, 1.0, 0.2, 1.0, Dynamics::Lognormal};
  const double plain = qpe::mc_european(o, {100000, 3, false, false}).std_error;
  EXPECT_LT(qpe::mc_european(o, {100000, 3, true, false}).std_error, 0.8 * plain);
  EXPECT_LT(qpe::mc_european(o, {100000, 3, false, true}).std_error, 0.6 * plain);
  EXPECT_THROW(qpe::mc_european(o, {1001, 3, true, false}), qpe::InvalidParameterError);
  const qpe::EuropeanOnForward bad{OptionKind::Call, 100, 100, 1.0, -0.2, 1.0, Dynamics::Lognormal};
  EXPECT_THROW(qpe::mc_european(bad, {100, 3, false, false}), qpe::InvalidVolatilityError);
}

}  // namespace
