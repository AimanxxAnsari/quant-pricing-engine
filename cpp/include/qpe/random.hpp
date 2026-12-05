// Random numbers that are the same on every compiler.
//
// Pcg64 is the PCG XSL-RR 128/64 generator (O'Neill 2014), the algorithm behind NumPy's PCG64:
// set to the same 128-bit state and increment, it gives the same 64-bit outputs (tested). The
// standard library's normal_distribution is not used because its algorithm is left to the
// implementation, so gcc and clang would give different numbers from the same seed.
#pragma once

#include <cstdint>

namespace qpe {

// 128-bit integers are a gcc and clang extension; __extension__ marks the use as deliberate
// so -Wpedantic stays quiet.
__extension__ typedef unsigned __int128 uint128;

class Pcg64 {
 public:
  using u128 = uint128;

  // Seeds state and increment from a 64-bit seed with SplitMix64 (the increment is made odd).
  explicit Pcg64(std::uint64_t seed) noexcept;
  // Exact state and increment, for checking against NumPy.
  Pcg64(u128 state, u128 increment) noexcept : state_(state), inc_(increment | 1) {}

  // Advance, then output from the new state (as NumPy does).
  std::uint64_t next() noexcept;
  // Uniform in the open interval (0, 1): 53 random bits, offset by half a step.
  double uniform() noexcept;
  // Standard normal by inverting the CDF of a uniform.
  double normal() noexcept;

 private:
  u128 state_;
  u128 inc_;
};

// Inverse of the standard normal CDF for p in (0, 1): Wichura's algorithm AS 241 (PPND16),
// accurate to about 1e-16. Throws InvalidParameterError outside (0, 1).
double inverse_normal_cdf(double p);

}  // namespace qpe
