#include "qpe/grids.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

#include "qpe/errors.hpp"

namespace qpe {
namespace {

double payoff(int sign, double s, double strike) noexcept {
  return std::max(sign * (s - strike), 0.0);
}

void validate(const SpotOption& o) {
  for (const double v : {o.spot, o.strike, o.expiry, o.rate, o.dividend}) {
    if (!std::isfinite(v)) throw InvalidParameterError("option inputs must be finite");
  }
  if (!std::isfinite(o.vol) || o.vol < 0.0) {
    throw InvalidVolatilityError("vol must be finite and >= 0");
  }
  if (o.spot <= 0.0) throw InvalidParameterError("spot must be positive");
  if (o.strike <= 0.0) throw InvalidParameterError("lognormal models need a positive strike");
  if (o.expiry < 0.0) throw InvalidParameterError("expiry must be >= 0 years");
}

// Solves a tridiagonal system in place (Thomas algorithm). sub[0] and sup[n-1] are unused.
// Stable here because the implicit matrices are diagonally dominant.
void solve_tridiagonal(std::vector<double>& sub, std::vector<double>& diag,
                       std::vector<double>& sup, std::vector<double>& rhs) {
  const std::size_t n = diag.size();
  for (std::size_t i = 1; i < n; ++i) {
    const double w = sub[i] / diag[i - 1];
    diag[i] -= w * sup[i - 1];
    rhs[i] -= w * rhs[i - 1];
  }
  rhs[n - 1] /= diag[n - 1];
  for (std::size_t i = n - 1; i-- > 0;) rhs[i] = (rhs[i] - sup[i] * rhs[i + 1]) / diag[i];
}

double cubic_at(const std::vector<double>& x, const std::vector<double>& v, double x0) {
  const auto pos = std::lower_bound(x.begin(), x.end(), x0) - x.begin();
  const auto last = static_cast<std::ptrdiff_t>(x.size()) - 4;
  const auto i = static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(pos - 2, 0, last));
  double total = 0.0;
  for (std::size_t j = 0; j < 4; ++j) {
    double w = 1.0;
    for (std::size_t k = 0; k < 4; ++k) {
      if (k != j) w *= (x0 - x[i + k]) / (x[i + j] - x[i + k]);
    }
    total += w * v[i + j];
  }
  return total;
}

}  // namespace

double binomial_price(const SpotOption& o, int steps) {
  validate(o);
  if (steps < 1) throw InvalidParameterError("a tree needs at least one step");
  const int sign = sign_of(o.kind);
  if (o.expiry == 0.0) return payoff(sign, o.spot, o.strike);
  if (o.vol == 0.0) throw InvalidParameterError("a CRR tree needs volatility > 0");
  const double dt = o.expiry / steps;
  const double u = std::exp(o.vol * std::sqrt(dt));
  const double d = 1.0 / u;
  const double p = (std::exp((o.rate - o.dividend) * dt) - d) / (u - d);
  if (!(p > 0.0 && p < 1.0)) {
    throw InvalidParameterError("risk-neutral probability is outside (0, 1); use more steps");
  }
  const double disc = std::exp(-o.rate * dt);
  const auto n = static_cast<std::size_t>(steps);
  std::vector<double> s(n + 1), v(n + 1);
  for (std::size_t i = 0; i <= n; ++i) {
    s[i] = o.spot * std::pow(u, -steps + 2 * static_cast<int>(i));
    v[i] = payoff(sign, s[i], o.strike);
  }
  for (std::size_t level = n; level > 0; --level) {
    for (std::size_t i = 0; i < level; ++i) {
      s[i] *= u;  // the same nodes one step earlier
      v[i] = disc * (p * v[i + 1] + (1.0 - p) * v[i]);
      if (o.american) v[i] = std::max(v[i], payoff(sign, s[i], o.strike));
    }
  }
  return v[0];
}

double pde_price(const SpotOption& o, const PdeSettings& g) {
  validate(o);
  if (g.space_steps < 4 || g.space_steps % 2 != 0) {
    throw InvalidParameterError("space_steps must be even and >= 4");
  }
  if (g.time_steps < 1 || !(g.width > 0.0) || g.rannacher_steps < 0) {
    throw InvalidParameterError("need time_steps >= 1, width > 0, rannacher_steps >= 0");
  }
  const int sign = sign_of(o.kind);
  if (o.expiry == 0.0) return payoff(sign, o.spot, o.strike);
  if (o.vol == 0.0) throw InvalidParameterError("the PDE grid needs volatility > 0");
  const int half = g.space_steps / 2;
  const double dx = g.width * o.vol * std::sqrt(o.expiry) / half;
  const double nu = o.rate - o.dividend - 0.5 * o.vol * o.vol;
  if (o.vol * o.vol < std::abs(nu) * dx) {
    throw InvalidParameterError(
        "central differences oscillate here (sigma^2 < |r - q - sigma^2/2| dx); use more space "
        "steps or the closed form");
  }
  const double x0 = std::log(o.spot), xk = std::log(o.strike);
  // Same grid as the Python engine: half nodes either side of the spot, widened at the same
  // spacing until the drift-shifted strike sits at least half that width inside each edge.
  const double drift = nu * o.expiry;
  const int margin = (half + 1) / 2;
  int lo = static_cast<int>(std::floor((x0 - xk) / dx)) - half;
  int hi = lo + 2 * half + 1;
  lo = std::min(lo, static_cast<int>(std::floor(-std::max(drift, 0.0) / dx)) - margin);
  hi = std::max(hi, static_cast<int>(std::ceil(std::max(-drift, 0.0) / dx)) + margin);
  const auto m = static_cast<std::size_t>(hi - lo + 1);
  std::vector<double> x(m), s(m), v(m);
  for (std::size_t j = 0; j < m; ++j) {
    x[j] = xk + dx * (lo + static_cast<int>(j));
    s[j] = std::exp(x[j]);
    v[j] = payoff(sign, s[j], o.strike);
  }
  const double dt = o.expiry / g.time_steps;
  if (g.scheme == Scheme::Explicit && o.vol * o.vol * dt / (dx * dx) > 1.0) {
    throw InvalidParameterError("explicit scheme unstable: sigma^2 dt / dx^2 > 1");
  }
  const double a = 0.5 * o.vol * o.vol / (dx * dx) - 0.5 * nu / dx;
  const double c = 0.5 * o.vol * o.vol / (dx * dx) + 0.5 * nu / dx;
  const double b = -(o.vol * o.vol) / (dx * dx) - o.rate;
  const std::size_t inner = m - 2;
  std::vector<double> next(m), sub(inner), diag(inner), sup(inner), rhs(inner);
  for (int n = 1; n <= g.time_steps; ++n) {
    double theta = g.scheme == Scheme::Explicit ? 0.0 : g.scheme == Scheme::Implicit ? 1.0 : 0.5;
    if (g.scheme == Scheme::CrankNicolson && n <= g.rannacher_steps) theta = 1.0;
    const double tau = n * dt;
    // Dirichlet boundaries from the asymptotes
    double low = 0.0, high = 0.0;
    if (o.kind == OptionKind::Put) {
      low = o.american ? o.strike - s[0]
                       : o.strike * std::exp(-o.rate * tau) - s[0] * std::exp(-o.dividend * tau);
      low = std::max(low, 0.0);
    } else {
      high = o.american
                 ? s[m - 1] - o.strike
                 : s[m - 1] * std::exp(-o.dividend * tau) - o.strike * std::exp(-o.rate * tau);
      high = std::max(high, 0.0);
    }
    for (std::size_t j = 0; j < inner; ++j) {
      rhs[j] = v[j + 1] + (1.0 - theta) * dt * (a * v[j] + b * v[j + 1] + c * v[j + 2]);
    }
    next[0] = low;
    next[m - 1] = high;
    if (theta == 0.0) {
      for (std::size_t j = 0; j < inner; ++j) next[j + 1] = rhs[j];
    } else {
      rhs[0] += theta * dt * a * low;
      rhs[inner - 1] += theta * dt * c * high;
      std::fill(sub.begin(), sub.end(), -theta * dt * a);
      std::fill(diag.begin(), diag.end(), 1.0 - theta * dt * b);
      std::fill(sup.begin(), sup.end(), -theta * dt * c);
      solve_tridiagonal(sub, diag, sup, rhs);
      for (std::size_t j = 0; j < inner; ++j) next[j + 1] = rhs[j];
    }
    if (o.american) {
      for (std::size_t j = 0; j < m; ++j) next[j] = std::max(next[j], payoff(sign, s[j], o.strike));
    }
    v.swap(next);
  }
  return cubic_at(x, v, x0);
}

}  // namespace qpe
