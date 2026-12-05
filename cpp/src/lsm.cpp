#include "qpe/lsm.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>

#include "qpe/errors.hpp"
#include "qpe/random.hpp"

namespace qpe {
namespace {

double payoff(int sign, double s, double strike) noexcept {
  return std::max(sign * (s - strike), 0.0);
}

double polyval(const std::vector<double>& beta, double x) noexcept {
  double r = beta.back();
  for (std::size_t i = beta.size() - 1; i-- > 0;) r = r * x + beta[i];
  return r;
}

// Exact GBM paths, n x (steps + 1), row-major; column 0 is the spot.
std::vector<double> paths(const SpotOption& o, int steps, std::span<const double> z) {
  const auto n_steps = static_cast<std::size_t>(steps);
  const std::size_t n = z.size() / n_steps;
  const double dt = o.expiry / steps;
  const double drift = (o.rate - o.dividend - 0.5 * o.vol * o.vol) * dt;
  const double diffusion = o.vol * std::sqrt(dt);
  std::vector<double> s(n * (n_steps + 1));
  for (std::size_t p = 0; p < n; ++p) {
    double log_growth = 0.0;
    s[p * (n_steps + 1)] = o.spot;
    for (std::size_t i = 0; i < n_steps; ++i) {
      log_growth += drift + diffusion * z[p * n_steps + i];
      s[p * (n_steps + 1) + i + 1] = o.spot * std::exp(log_growth);
    }
  }
  return s;
}

void check(const SpotOption& o, int steps, int degree) {
  if (steps < 1 || degree < 1 || degree > 8) {
    throw InvalidParameterError("need steps >= 1 and 1 <= degree <= 8");
  }
  if (!std::isfinite(o.vol) || o.vol < 0.0) {
    throw InvalidVolatilityError("vol must be finite and >= 0");
  }
  if (!(o.spot > 0.0) || !(o.strike > 0.0) || !std::isfinite(o.expiry) || o.expiry < 0.0) {
    throw InvalidParameterError("need spot > 0, strike > 0 and expiry >= 0");
  }
}

}  // namespace

std::vector<double> polyfit(std::span<const double> x, std::span<const double> y, int degree) {
  const std::size_t n = x.size(), k = static_cast<std::size_t>(degree) + 1;
  if (n < k || y.size() != n)
    throw InvalidParameterError("polyfit needs at least degree + 1 points");
  // Vandermonde matrix, column-major: a[j * n + i] = x_i^j
  std::vector<double> a(n * k), b(y.begin(), y.end());
  for (std::size_t i = 0; i < n; ++i) {
    double p = 1.0;
    for (std::size_t j = 0; j < k; ++j, p *= x[i]) a[j * n + i] = p;
  }
  // Householder QR: reduce column j below the diagonal to zero, applying the same reflection to b
  for (std::size_t j = 0; j < k; ++j) {
    double norm = 0.0;
    for (std::size_t i = j; i < n; ++i) norm += a[j * n + i] * a[j * n + i];
    norm = std::sqrt(norm);
    if (norm == 0.0) throw InvalidParameterError("polyfit design matrix is rank deficient");
    const double alpha = a[j * n + j] > 0 ? -norm : norm;
    std::vector<double> v(n - j);
    for (std::size_t i = j; i < n; ++i) v[i - j] = a[j * n + i];
    v[0] -= alpha;
    double vv = 0.0;
    for (const double e : v) vv += e * e;
    if (vv == 0.0) continue;
    for (std::size_t c = j; c < k; ++c) {
      double dot = 0.0;
      for (std::size_t i = j; i < n; ++i) dot += v[i - j] * a[c * n + i];
      const double f = 2.0 * dot / vv;
      for (std::size_t i = j; i < n; ++i) a[c * n + i] -= f * v[i - j];
    }
    double dot = 0.0;
    for (std::size_t i = j; i < n; ++i) dot += v[i - j] * b[i];
    const double f = 2.0 * dot / vv;
    for (std::size_t i = j; i < n; ++i) b[i] -= f * v[i - j];
  }
  // back-substitute R beta = Q^T b
  std::vector<double> beta(k);
  for (std::size_t j = k; j-- > 0;) {
    double r = b[j];
    for (std::size_t c = j + 1; c < k; ++c) r -= a[c * n + j] * beta[c];
    beta[j] = r / a[j * n + j];
  }
  return beta;
}

Estimate lsm_price_from_normals(const SpotOption& o, int steps, int degree,
                                std::span<const double> z_fit, std::span<const double> z_price) {
  check(o, steps, degree);
  const int sign = sign_of(o.kind);
  if (o.expiry == 0.0) return Estimate{payoff(sign, o.spot, o.strike), 0.0};
  const auto n_steps = static_cast<std::size_t>(steps);
  if (z_fit.size() % n_steps != 0 || z_price.size() % n_steps != 0 ||
      z_price.size() < 2 * n_steps) {
    throw InvalidParameterError("normals must be n_paths x steps with n_paths >= 2");
  }
  const double disc = std::exp(-o.rate * o.expiry / steps);
  const std::size_t cols = n_steps + 1;

  // 1. Fit the exercise rule backwards on the first set
  std::vector<std::optional<std::vector<double>>> rule(n_steps);
  if (o.american) {
    const auto s = paths(o, steps, z_fit);
    const std::size_t n = z_fit.size() / n_steps;
    std::vector<double> cash(n);
    for (std::size_t p = 0; p < n; ++p) cash[p] = payoff(sign, s[p * cols + n_steps], o.strike);
    std::vector<double> xs, ys;
    for (std::size_t i = n_steps - 1; i >= 1; --i) {
      xs.clear();
      ys.clear();
      for (std::size_t p = 0; p < n; ++p) {
        cash[p] *= disc;
        const double ex = payoff(sign, s[p * cols + i], o.strike);
        if (ex > 0.0) {
          xs.push_back(s[p * cols + i] / o.strike);
          ys.push_back(cash[p]);
        }
      }
      if (xs.size() > static_cast<std::size_t>(degree) + 1) {
        rule[i] = polyfit(xs, ys, degree);
        for (std::size_t p = 0; p < n; ++p) {
          const double ex = payoff(sign, s[p * cols + i], o.strike);
          if (ex > 0.0 && ex > polyval(*rule[i], s[p * cols + i] / o.strike)) cash[p] = ex;
        }
      }
    }
  }

  // 2. Apply it to the independent second set
  const auto s = paths(o, steps, z_price);
  const std::size_t n = z_price.size() / n_steps;
  std::vector<double> cash(n);
  for (std::size_t p = 0; p < n; ++p) cash[p] = payoff(sign, s[p * cols + n_steps], o.strike);
  for (std::size_t i = n_steps - 1; i >= 1; --i) {
    for (std::size_t p = 0; p < n; ++p) {
      cash[p] *= disc;
      if (!rule[i]) continue;
      const double ex = payoff(sign, s[p * cols + i], o.strike);
      if (ex > 0.0 && ex > polyval(*rule[i], s[p * cols + i] / o.strike)) cash[p] = ex;
    }
  }
  double mean = 0.0;
  for (double& c : cash) mean += (c *= disc);
  mean /= static_cast<double>(n);
  if (o.american) {
    const double now = payoff(sign, o.spot, o.strike);
    if (now > mean) return Estimate{now, 0.0};  // exercising today is allowed too
  }
  double ss = 0.0;
  for (const double c : cash) ss += (c - mean) * (c - mean);
  const auto nd = static_cast<double>(n);
  return Estimate{mean, std::sqrt(ss / (nd - 1.0) / nd)};
}

Estimate lsm_price(const SpotOption& o, const LsmSettings& g) {
  check(o, g.steps, g.degree);
  if (g.n_paths < 100) throw InvalidParameterError("need n_paths >= 100");
  const std::size_t count = g.n_paths * static_cast<std::size_t>(g.steps);
  std::vector<double> z_fit(count), z_price(count);
  Pcg64 fit_rng(g.seed), price_rng(g.seed + 1);
  for (double& v : z_fit) v = fit_rng.normal();
  for (double& v : z_price) v = price_rng.normal();
  return lsm_price_from_normals(o, g.steps, g.degree, z_fit, z_price);
}

}  // namespace qpe
