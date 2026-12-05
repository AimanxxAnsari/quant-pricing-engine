// Longstaff-Schwartz (2001) for American options, mirroring quant_pricing.lsm: the exercise rule
// is regressed on one set of paths and applied to a second, independent set (low bias only).
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "qpe/grids.hpp"
#include "qpe/montecarlo.hpp"

namespace qpe {

struct LsmSettings {
  std::size_t n_paths;  // per set (fitting and pricing)
  int steps;            // exercise dates
  int degree;           // polynomial order, 1 to 8
  std::uint64_t seed;   // fitting set uses seed, pricing set seed + 1
};

// Draws its own normals with Pcg64.
Estimate lsm_price(const SpotOption& option, const LsmSettings& settings);

// Uses given normals, each set n_paths x steps in row-major order (for checking against Python).
Estimate lsm_price_from_normals(const SpotOption& option, int steps, int degree,
                                std::span<const double> z_fit, std::span<const double> z_price);

// Least-squares fit of a polynomial of the given degree by Householder QR: coefficients from
// the constant term up. Exposed for testing.
std::vector<double> polyfit(std::span<const double> x, std::span<const double> y, int degree);

}  // namespace qpe
