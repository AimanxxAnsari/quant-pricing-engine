// Monte Carlo pricing of European options, mirroring quant_pricing.montecarlo.
//
// One normal per path, exact terminal distribution:
//   lognormal (Black-Scholes, Black-76):  F_T = F exp(-sigma^2 T / 2 + sigma sqrt(T) Z)
//   normal (Bachelier):                   F_T = F + sigma sqrt(T) Z
// price = D mean(payoff). Antithetic pairs Z with -Z and averages each pair; the control
// variate subtracts b (X - E[X]) with X = D F_T and E[X] = D F. Standard errors come from the
// independent units (paths or pairs).
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "qpe/analytic.hpp"

namespace qpe {

enum class Dynamics { Lognormal, Normal };

struct Estimate {
  double value;
  double std_error;
};

struct EuropeanOnForward {
  OptionKind kind;
  double forward;
  double strike;
  double expiry;
  double vol;  // lognormal or normal, matching dynamics
  double discount;
  Dynamics dynamics;
};

struct McSettings {
  std::size_t n_paths;  // payoffs evaluated; even when antithetic
  std::uint64_t seed;
  bool antithetic;
  bool control_variate;
};

// Draws its own normals with Pcg64 (same answer on every compiler).
Estimate mc_european(const EuropeanOnForward& option, const McSettings& settings);

// Uses the given normals: n_paths / 2 of them with antithetic sampling, else n_paths. For
// checking against the Python engine on exactly the same random numbers.
Estimate mc_european_from_normals(const EuropeanOnForward& option, std::span<const double> z,
                                  bool antithetic, bool control_variate);

}  // namespace qpe
