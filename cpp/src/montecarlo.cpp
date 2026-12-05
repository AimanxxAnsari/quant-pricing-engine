#include "qpe/montecarlo.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "qpe/errors.hpp"
#include "qpe/random.hpp"

namespace qpe {
namespace {

// A control whose variance is below this share of its mean square is constant up to rounding
// (Bachelier with antithetic pairs); using it would divide noise by noise. Same as Python.
constexpr double kMinRelativeControlVariance = 1e-20;

void validate(const EuropeanOnForward& o) {
  if (!std::isfinite(o.forward) || !std::isfinite(o.strike) || !std::isfinite(o.discount)) {
    throw InvalidParameterError("forward, strike and discount must be finite");
  }
  if (!std::isfinite(o.vol) || o.vol < 0.0) {
    throw InvalidVolatilityError("vol must be finite and >= 0");
  }
  if (!std::isfinite(o.expiry) || o.expiry < 0.0) {
    throw InvalidParameterError("expiry must be >= 0 years");
  }
  if (o.dynamics == Dynamics::Lognormal && o.forward <= 0.0) {
    throw InvalidParameterError("lognormal dynamics need a positive forward");
  }
}

double payoff(int sign, double underlying, double strike) noexcept {
  return std::max(sign * (underlying - strike), 0.0);
}

double terminal(const EuropeanOnForward& o, double std_dev, double z) noexcept {
  if (o.dynamics == Dynamics::Normal) return o.forward + std_dev * z;
  return o.forward * std::exp(-0.5 * std_dev * std_dev + std_dev * z);
}

// Mean and standard error of y (adjusted by the control x when asked).
Estimate summarise(std::vector<double>& y, const std::vector<double>& x, double x_mean,
                   bool control_variate) {
  const auto n = static_cast<double>(y.size());
  if (control_variate) {
    double xbar = 0.0, ybar = 0.0, x2 = 0.0;
    for (std::size_t i = 0; i < y.size(); ++i) {
      xbar += x[i] - x_mean;
      ybar += y[i];
      x2 += x[i] * x[i];
    }
    xbar /= n;
    ybar /= n;
    double cov = 0.0, var = 0.0;
    for (std::size_t i = 0; i < y.size(); ++i) {
      const double xc = x[i] - x_mean;
      cov += (y[i] - ybar) * xc;
      var += (xc - xbar) * (xc - xbar);
    }
    cov /= n;
    var /= n;
    if (var > kMinRelativeControlVariance * (x2 / n)) {
      const double b = cov / var;
      for (std::size_t i = 0; i < y.size(); ++i) y[i] -= b * (x[i] - x_mean);
    }
  }
  double mean = 0.0;
  for (const double v : y) mean += v;
  mean /= n;
  double ss = 0.0;
  for (const double v : y) ss += (v - mean) * (v - mean);
  return Estimate{mean, std::sqrt(ss / (n - 1.0) / n)};
}

}  // namespace

Estimate mc_european_from_normals(const EuropeanOnForward& o, std::span<const double> z,
                                  bool antithetic, bool control_variate) {
  validate(o);
  if (z.size() < 2) throw InvalidParameterError("need at least two normals");
  const int sign = sign_of(o.kind);
  if (o.expiry == 0.0) return Estimate{payoff(sign, o.forward, o.strike), 0.0};
  const double std_dev = o.vol * std::sqrt(o.expiry);
  std::vector<double> y(z.size()), x(z.size());
  for (std::size_t i = 0; i < z.size(); ++i) {
    const double up = terminal(o, std_dev, z[i]);
    if (antithetic) {
      const double down = terminal(o, std_dev, -z[i]);
      y[i] = 0.5 * o.discount * (payoff(sign, up, o.strike) + payoff(sign, down, o.strike));
      x[i] = 0.5 * o.discount * (up + down);
    } else {
      y[i] = o.discount * payoff(sign, up, o.strike);
      x[i] = o.discount * up;
    }
  }
  return summarise(y, x, o.discount * o.forward, control_variate);
}

Estimate mc_european(const EuropeanOnForward& o, const McSettings& s) {
  if (s.n_paths < 2) throw InvalidParameterError("n_paths must be at least 2");
  if (s.antithetic && s.n_paths % 2 != 0) {
    throw InvalidParameterError("antithetic sampling needs an even number of paths");
  }
  const std::size_t draws = s.antithetic ? s.n_paths / 2 : s.n_paths;
  std::vector<double> z(draws);
  Pcg64 rng(s.seed);
  for (double& v : z) v = rng.normal();
  return mc_european_from_normals(o, z, s.antithetic, s.control_variate);
}

}  // namespace qpe
