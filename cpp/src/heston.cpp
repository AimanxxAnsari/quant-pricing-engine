#include "qpe/heston.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

#include "qpe/errors.hpp"

namespace qpe {

namespace {

using cplx = std::complex<double>;

constexpr double kCumulantStep = 1e-4;
constexpr double kCumulantStep4 = 0.02;
constexpr double kCfTail = 1e-14;
constexpr std::size_t kMinTerms = 256;
constexpr std::size_t kMaxTerms = 65536;

// log(1 + z), accurate for small complex z
cplx clog1p(cplx z) {
  const double x = z.real();
  const double y = z.imag();
  return {0.5 * std::log1p(2 * x + x * x + y * y), std::atan2(y, 1 + x)};
}

double cgf(double s, double expiry, const HestonParams& p) {
  // K(s) = ln E[exp(s z)] = ln phi(-i s)
  return std::log(heston_char_function(cplx(0.0, -s), expiry, p)).real();
}

}  // namespace

void validate(const HestonParams& p) {
  const bool finite = std::isfinite(p.v0) && std::isfinite(p.kappa) && std::isfinite(p.theta) &&
                      std::isfinite(p.xi) && std::isfinite(p.rho);
  if (!finite) throw InvalidParameterError("Heston parameters must be finite");
  if (p.v0 < 0 || p.kappa <= 0 || p.theta < 0 || p.xi <= 0) {
    throw InvalidParameterError("Heston needs v0, theta >= 0 and kappa, xi > 0");
  }
  if (!(p.rho > -1 && p.rho < 1)) throw InvalidParameterError("Heston needs -1 < rho < 1");
}

cplx heston_char_function(cplx u, double expiry, const HestonParams& p) {
  const cplx i(0.0, 1.0);
  const cplx beta = p.kappa - p.rho * p.xi * i * u;
  const cplx q = i * u + u * u;
  const cplx d = std::sqrt(beta * beta + p.xi * p.xi * q);
  // beta - d = -xi^2 q / (beta + d): the 1 / xi^2 factors cancel exactly
  const cplx bd = beta + d;
  const cplx g = -(p.xi * p.xi) * q / (bd * bd);
  const cplx e = std::exp(-d * expiry);
  const cplx dd = -q / bd * (1.0 - e) / (1.0 - g * e);
  const cplx logs = (clog1p(-g * e) - clog1p(-g)) / (p.xi * p.xi);
  const cplx cc = p.kappa * p.theta * (-q / bd * expiry - 2.0 * logs);
  return std::exp(cc + dd * p.v0);
}

Cumulants heston_cumulants(double expiry, const HestonParams& p) {
  const double h = kCumulantStep;
  const double kp = cgf(h, expiry, p);
  const double km = cgf(-h, expiry, p);
  const double h4 = kCumulantStep4;
  const double k_m2 = cgf(-2 * h4, expiry, p);
  const double k_m1 = cgf(-h4, expiry, p);
  const double k_p1 = cgf(h4, expiry, p);
  const double k_p2 = cgf(2 * h4, expiry, p);
  const Cumulants c{(kp - km) / (2 * h), (kp + km) / (h * h),
                    (k_m2 - 4 * k_m1 - 4 * k_p1 + k_p2) / (h4 * h4 * h4 * h4)};
  if (!(std::isfinite(c.c1) && c.c2 > 0 && std::isfinite(c.c4))) {
    throw ConvergenceError("Heston cumulants are not finite");
  }
  return c;
}

double heston_cf_cutoff(double expiry, const HestonParams& p) {
  double u = 10.0 / std::sqrt(heston_cumulants(expiry, p).c2);
  while (std::abs(heston_char_function(cplx(u, 0.0), expiry, p)) > kCfTail) {
    u *= 2;
    if (u > 1e9) throw ConvergenceError("Heston characteristic function does not decay");
  }
  return u;
}

std::vector<double> heston_cos_prices(double forward, double rate, const HestonParams& p,
                                      std::span<const double> strikes, double expiry,
                                      std::span<const bool> is_call, std::size_t n_terms,
                                      double range_l) {
  validate(p);
  if (!(forward > 0) || !std::isfinite(rate) || !(expiry > 0) || !(range_l > 0)) {
    throw InvalidParameterError("COS needs forward > 0, expiry > 0 and a finite rate");
  }
  if (strikes.size() != is_call.size()) {
    throw InvalidParameterError("is_call needs one entry per strike");
  }
  for (const double k : strikes) {
    if (!(k > 0)) throw InvalidParameterError("strikes must be positive");
  }
  const Cumulants c = heston_cumulants(expiry, p);
  const double half = range_l * std::sqrt(c.c2 + std::sqrt(std::abs(c.c4)));
  const double width = 2 * half;
  if (n_terms == 0) {
    const double needed = std::ceil(heston_cf_cutoff(expiry, p) * width / std::numbers::pi);
    if (needed > static_cast<double>(kMaxTerms)) {
      throw ConvergenceError("COS would need more than 65,536 terms");
    }
    n_terms = std::max(kMinTerms, static_cast<std::size_t>(needed));
  }
  // phi(u_k) and the frequencies are the same for every strike: compute them once
  std::vector<double> w(n_terms);
  std::vector<cplx> phi(n_terms);
  for (std::size_t k = 0; k < n_terms; ++k) {
    w[k] = static_cast<double>(k) * std::numbers::pi / width;
    phi[k] = heston_char_function(cplx(w[k], 0.0), expiry, p);
  }
  const double discount = std::exp(-rate * expiry);
  std::vector<double> out(strikes.size());
  for (std::size_t j = 0; j < strikes.size(); ++j) {
    const double x = std::log(forward / strikes[j]);
    const double a = x + c.c1 - half;
    double sum = 0.0;
    for (std::size_t k = 0; k < n_terms; ++k) {
      // put payoff coefficient 2 / (b - a) (psi_k(a, 0) - chi_k(a, 0))
      const double wa = -w[k] * a;
      const double chi = (std::cos(wa) - std::exp(a) + w[k] * std::sin(wa)) / (1 + w[k] * w[k]);
      const double psi = k == 0 ? -a : std::sin(wa) / w[k];
      const double v = 2.0 / width * (psi - chi);
      // Re[phi exp(i w (x - a))]
      const double ang = w[k] * (x - a);
      double term = (phi[k].real() * std::cos(ang) - phi[k].imag() * std::sin(ang)) * v;
      if (k == 0) term *= 0.5;
      sum += term;
    }
    const double put = discount * strikes[j] * sum;
    out[j] = is_call[j] ? put + discount * (forward - strikes[j]) : put;
  }
  return out;
}

}  // namespace qpe
