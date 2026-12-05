// Tree, PDE and Longstaff-Schwartz against closed forms, each other and theory.
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "qpe/analytic.hpp"
#include "qpe/errors.hpp"
#include "qpe/grids.hpp"
#include "qpe/lsm.hpp"

namespace {

using qpe::OptionKind;
using qpe::Scheme;

// Longstaff and Schwartz (2001), Table 1
const qpe::SpotOption kAmericanPut{OptionKind::Put, true, 36, 40, 1, 0.06, 0, 0.2};
const qpe::SpotOption kEuropeanPut{OptionKind::Put, false, 36, 40, 1, 0.06, 0, 0.2};

double exact_european_put() {
  return qpe::black_scholes_price(OptionKind::Put, 36, 40, 1, 0.06, 0, 0.2);
}

TEST(Grids, EuropeanMatchesClosedForm) {
  EXPECT_NEAR(qpe::binomial_price(kEuropeanPut, 2000), exact_european_put(), 2e-3);
  EXPECT_NEAR(qpe::pde_price(kEuropeanPut, {Scheme::CrankNicolson, 800, 800, 6, 2}),
              exact_european_put(), 1e-4);
  EXPECT_NEAR(qpe::pde_price(kEuropeanPut, {Scheme::Implicit, 800, 800, 6, 0}),
              exact_european_put(), 1e-3);
  EXPECT_NEAR(qpe::pde_price(kEuropeanPut, {Scheme::Explicit, 200, 2000, 6, 0}),
              exact_european_put(), 1e-3);
}

TEST(Grids, AmericanPutAgreesAcrossMethods) {
  const double tree = qpe::binomial_price(kAmericanPut, 5000);
  EXPECT_NEAR(tree, 4.4867, 2e-4);
  EXPECT_NEAR(qpe::pde_price(kAmericanPut, {Scheme::CrankNicolson, 1600, 1600, 6, 2}), tree, 1e-3);
  const auto lsm = qpe::lsm_price(kAmericanPut, {100000, 50, 3, 4});
  EXPECT_GT(lsm.value, tree - 0.03);
  EXPECT_LT(lsm.value, tree + 3 * lsm.std_error);
}

TEST(Grids, AmericanCallWithoutDividendsIsEuropean) {
  qpe::SpotOption call{OptionKind::Call, true, 100, 100, 1, 0.05, 0, 0.3};
  qpe::SpotOption euro = call;
  euro.american = false;
  EXPECT_NEAR(qpe::binomial_price(call, 1000), qpe::binomial_price(euro, 1000), 1e-12);
}

TEST(Grids, CrankNicolsonIsSecondOrder) {
  std::vector<double> err;
  for (const int n : {100, 200, 400, 800}) {
    err.push_back(std::fabs(qpe::pde_price(kEuropeanPut, {Scheme::CrankNicolson, n, n, 6, 2}) -
                            exact_european_put()));
  }
  for (std::size_t i = 0; i + 1 < err.size(); ++i) EXPECT_NEAR(err[i] / err[i + 1], 4.0, 0.15);
}

TEST(Lsm, PolyfitRecoversAnExactPolynomial) {
  std::vector<double> x, y;
  for (int i = 0; i < 50; ++i) {
    const double xi = 0.5 + 0.02 * i;
    x.push_back(xi);
    y.push_back(1.0 - 2.0 * xi + 0.5 * xi * xi * xi);
  }
  const auto beta = qpe::polyfit(x, y, 3);
  EXPECT_NEAR(beta[0], 1.0, 1e-10);
  EXPECT_NEAR(beta[1], -2.0, 1e-10);
  EXPECT_NEAR(beta[2], 0.0, 1e-10);
  EXPECT_NEAR(beta[3], 0.5, 1e-10);
}

TEST(Grids, BadInputsThrow) {
  EXPECT_THROW(qpe::pde_price(kEuropeanPut, {Scheme::Explicit, 400, 50, 6, 0}),
               qpe::InvalidParameterError);
  EXPECT_THROW(qpe::pde_price(kEuropeanPut, {Scheme::CrankNicolson, 101, 100, 6, 2}),
               qpe::InvalidParameterError);
  qpe::SpotOption flat = kAmericanPut;
  flat.vol = 0.0;
  EXPECT_THROW(qpe::binomial_price(flat, 100), qpe::InvalidParameterError);
  flat.vol = -0.1;
  EXPECT_THROW(qpe::binomial_price(flat, 100), qpe::InvalidVolatilityError);
  qpe::SpotOption now = kAmericanPut;
  now.expiry = 0.0;
  EXPECT_EQ(qpe::binomial_price(now, 10), 4.0);
  EXPECT_EQ(qpe::lsm_price(now, {1000, 5, 3, 1}).value, 4.0);
}

}  // namespace
