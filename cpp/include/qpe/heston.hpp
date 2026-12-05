// Heston prices by the COS method: the same algorithm as quant_pricing.heston (see its
// docstring and docs/design/vol-surfaces.md).
//
// Forward dynamics dF/F = sqrt(v) dW1, dv = kappa (theta - v) dt + xi sqrt(v) dW2, corr rho.
// Characteristic function of ln(F_T / F) in Albrecher et al.'s "little trap" form, written so a
// small xi keeps its precision. COS range [x + c1 -/+ L sqrt(c2 + sqrt|c4|)] with cumulants by
// central differences; number of terms from the point where |phi| falls below 1e-14.
#pragma once

#include <complex>
#include <cstddef>
#include <span>
#include <vector>

namespace qpe {

struct HestonParams {
  double v0;
  double kappa;
  double theta;
  double xi;
  double rho;
};

// Throws InvalidParameterError unless v0, theta >= 0, kappa, xi > 0 and -1 < rho < 1.
void validate(const HestonParams& p);

// E[exp(i u ln(F_T / F))] for complex u.
std::complex<double> heston_char_function(std::complex<double> u, double expiry,
                                          const HestonParams& p);

struct Cumulants {
  double c1;
  double c2;
  double c4;
};
Cumulants heston_cumulants(double expiry, const HestonParams& p);

// Smallest u (doubling from 10 / sd) where |phi(u)| < 1e-14.
double heston_cf_cutoff(double expiry, const HestonParams& p);

// European prices for many strikes on one expiry. is_call has one entry per strike.
// n_terms = 0 picks the number of terms automatically (at least 256, at most 65,536).
std::vector<double> heston_cos_prices(double forward, double rate, const HestonParams& p,
                                      std::span<const double> strikes, double expiry,
                                      std::span<const bool> is_call, std::size_t n_terms = 0,
                                      double range_l = 12.0);

}  // namespace qpe
