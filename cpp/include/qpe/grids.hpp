// Binomial tree and finite-difference PDE for European and American options on a spot price
// with continuous dividend yield, mirroring quant_pricing.trees and quant_pricing.pde.
// (Black-76 is handled by the Python wrapper as Black-Scholes on the futures price with q = r.)
#pragma once

#include "qpe/analytic.hpp"

namespace qpe {

struct SpotOption {
  OptionKind kind;
  bool american;
  double spot;
  double strike;
  double expiry;
  double rate;
  double dividend;
  double vol;
};

// Cox-Ross-Rubinstein tree with `steps` time steps.
double binomial_price(const SpotOption& option, int steps);

enum class Scheme { Explicit, Implicit, CrankNicolson };

struct PdeSettings {
  Scheme scheme;
  int space_steps;  // even, >= 4
  int time_steps;   // >= 1
  double width;     // half-width of the grid in standard deviations of ln S_T
  int rannacher_steps;
};

// Theta-scheme in x = ln S with the strike on a node and cubic interpolation at the spot;
// American options by projection after each step.
double pde_price(const SpotOption& option, const PdeSettings& settings);

}  // namespace qpe
