// Heston COS against the Lewis integral (reference values from the Python study,
// reports/heston.json), characteristic function identities, parity and input checks. The Python
// suite also checks these prices against quant_pricing.heston through the bindings.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <complex>

#include "qpe/errors.hpp"
#include "qpe/heston.hpp"

namespace {

const qpe::HestonParams kBench{0.0175, 1.5768, 0.0398, 0.5751, -0.5711};
const qpe::HestonParams kCrypto{0.30, 3.0, 0.25, 1.8, -0.35};
const std::array<double, 7> kStrikes{70, 80, 90, 100, 110, 120, 130};
const std::array<bool, 7> kIsCall{false, false, false, true, true, true, true};

TEST(Heston, CharacteristicFunctionIdentities) {
  for (const auto& p : {kBench, kCrypto}) {
    EXPECT_NEAR(std::abs(qpe::heston_char_function({0.0, 0.0}, 1.0, p) - 1.0), 0.0, 1e-15);
    // E[F_T] = F: phi(-i) = 1
    EXPECT_NEAR(std::abs(qpe::heston_char_function({0.0, -1.0}, 1.0, p) - 1.0), 0.0, 1e-12);
    const auto a = qpe::heston_char_function({3.0, 0.0}, 1.0, p);
    const auto b = qpe::heston_char_function({-3.0, 0.0}, 1.0, p);
    EXPECT_NEAR(std::abs(a - std::conj(b)), 0.0, 1e-14);
  }
}

TEST(Heston, CosMatchesLewisReference) {
  const std::array<double, 7> bench{0.5332869929248858, 1.236638756516868,  2.7095317747537706,
                                    5.785155434376179,  1.7871350019457992, 0.48282813789151646,
                                    0.14759365260906065};
  const std::array<double, 7> crypto{6.082289173611855, 9.193881534135315,  13.210436706682998,
                                     18.17975519366786, 14.086723645597814, 10.853828482200612,
                                     8.359191239590217};
  const auto b = qpe::heston_cos_prices(100, 0, kBench, kStrikes, 1.0, kIsCall);
  const auto c = qpe::heston_cos_prices(100, 0, kCrypto, kStrikes, 1.0, kIsCall);
  for (std::size_t i = 0; i < kStrikes.size(); ++i) {
    EXPECT_NEAR(b[i], bench[i], 1e-8);
    EXPECT_NEAR(c[i], crypto[i], 1e-8);
  }
}

TEST(Heston, PutCallParity) {
  const std::array<bool, 7> calls{true, true, true, true, true, true, true};
  const std::array<bool, 7> puts{};
  const auto c = qpe::heston_cos_prices(100, 0.05, kCrypto, kStrikes, 0.5, calls);
  const auto p = qpe::heston_cos_prices(100, 0.05, kCrypto, kStrikes, 0.5, puts);
  for (std::size_t i = 0; i < kStrikes.size(); ++i) {
    EXPECT_NEAR(c[i] - p[i], std::exp(-0.05 * 0.5) * (100 - kStrikes[i]), 1e-10);
  }
}

TEST(Heston, InputsAreValidated) {
  const std::array<double, 1> k{100};
  const std::array<bool, 1> call{true};
  EXPECT_THROW(qpe::validate({0.04, 0.0, 0.04, 0.5, 0.0}), qpe::InvalidParameterError);
  EXPECT_THROW(qpe::validate({0.04, 1.0, 0.04, 0.5, 1.0}), qpe::InvalidParameterError);
  EXPECT_THROW(qpe::heston_cos_prices(100, 0, kBench, k, 0.0, call), qpe::InvalidParameterError);
  const std::array<double, 1> bad{-1};
  EXPECT_THROW(qpe::heston_cos_prices(100, 0, kBench, bad, 1.0, call), qpe::InvalidParameterError);
}

}  // namespace
