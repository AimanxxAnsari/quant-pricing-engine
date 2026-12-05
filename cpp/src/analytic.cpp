#include "qpe/analytic.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <string>

#include "qpe/errors.hpp"

namespace qpe {
namespace {

void require_finite(const char* name, double value) {
  if (!std::isfinite(value)) {
    throw InvalidParameterError(std::string(name) + " must be a finite number");
  }
}

void require_positive(const char* name, double value) {
  require_finite(name, value);
  if (value <= 0.0) throw InvalidParameterError(std::string(name) + " must be positive");
}

void require_volatility(const char* name, double value) {
  if (!std::isfinite(value) || value < 0.0) {
    throw InvalidVolatilityError(std::string(name) + " must be finite and >= 0");
  }
}

void require_expiry(double expiry) {
  require_finite("expiry", expiry);
  if (expiry < 0.0) throw InvalidParameterError("expiry must be >= 0 years");
}

void require_greeks_defined(double expiry, double vol) {
  if (expiry <= 0.0 || vol <= 0.0) {
    throw InvalidParameterError("Greeks need expiry > 0 and volatility > 0");
  }
}

}  // namespace

double normal_cdf(double x) noexcept {
  // erfc keeps full relative precision far into the lower tail, unlike 1 + erf
  return 0.5 * std::erfc(-x / std::numbers::sqrt2);
}

double normal_pdf(double x) noexcept {
  return std::exp(-0.5 * x * x) * std::numbers::inv_sqrtpi / std::numbers::sqrt2;
}

double black76_value(int sign, double forward, double strike, double expiry, double vol,
                     double discount) {
  if (strike <= 0.0) throw InvalidParameterError("lognormal models need a positive strike");
  const double std_dev = vol * std::sqrt(expiry);
  if (std_dev == 0.0) return discount * std::max(sign * (forward - strike), 0.0);
  const double d1 = std::log(forward / strike) / std_dev + 0.5 * std_dev;
  const double d2 = d1 - std_dev;
  return discount * sign * (forward * normal_cdf(sign * d1) - strike * normal_cdf(sign * d2));
}

double bachelier_value(int sign, double forward, double strike, double expiry, double normal_vol,
                       double discount) {
  const double std_dev = normal_vol * std::sqrt(expiry);
  if (std_dev == 0.0) return discount * std::max(sign * (forward - strike), 0.0);
  const double d = (forward - strike) / std_dev;
  return discount * (sign * (forward - strike) * normal_cdf(sign * d) + std_dev * normal_pdf(d));
}

double black_scholes_price(OptionKind kind, double spot, double strike, double expiry, double rate,
                           double dividend, double vol) {
  require_positive("spot", spot);
  require_finite("strike", strike);
  require_finite("rate", rate);
  require_finite("dividend", dividend);
  require_volatility("vol", vol);
  require_expiry(expiry);
  const double forward = spot * std::exp((rate - dividend) * expiry);
  return black76_value(sign_of(kind), forward, strike, expiry, vol, std::exp(-rate * expiry));
}

double black76_price(OptionKind kind, double forward, double strike, double expiry, double rate,
                     double vol) {
  require_positive("forward", forward);
  require_finite("strike", strike);
  require_finite("rate", rate);
  require_volatility("vol", vol);
  require_expiry(expiry);
  return black76_value(sign_of(kind), forward, strike, expiry, vol, std::exp(-rate * expiry));
}

double bachelier_price(OptionKind kind, double forward, double strike, double expiry, double rate,
                       double normal_vol) {
  require_finite("forward", forward);
  require_finite("strike", strike);
  require_finite("rate", rate);
  require_volatility("normal_vol", normal_vol);
  require_expiry(expiry);
  return bachelier_value(sign_of(kind), forward, strike, expiry, normal_vol,
                         std::exp(-rate * expiry));
}

std::vector<double> black_scholes_prices(OptionKind kind, double spot,
                                         std::span<const double> strikes, double expiry,
                                         double rate, double dividend, double vol) {
  // Validate once, and compute what does not depend on the strike once: the forward, discount
  // factor and standard deviation. Measured: this took the batch from about 50 to about 29 ns
  // per price (the single-price function repeats all of it on every call).
  black_scholes_price(kind, spot, spot, expiry, rate, dividend, vol);
  for (const double k : strikes) {
    if (!std::isfinite(k) || k <= 0.0) {
      throw InvalidParameterError("lognormal models need positive, finite strikes");
    }
  }
  const int s = sign_of(kind);
  const double forward = spot * std::exp((rate - dividend) * expiry);
  const double discount = std::exp(-rate * expiry);
  const double std_dev = vol * std::sqrt(expiry);
  std::vector<double> out(strikes.size());
  if (std_dev == 0.0) {
    for (std::size_t i = 0; i < strikes.size(); ++i) {
      out[i] = discount * std::max(s * (forward - strikes[i]), 0.0);
    }
    return out;
  }
  const double log_forward = std::log(forward);
  for (std::size_t i = 0; i < strikes.size(); ++i) {
    const double d1 = (log_forward - std::log(strikes[i])) / std_dev + 0.5 * std_dev;
    out[i] =
        discount * s * (forward * normal_cdf(s * d1) - strikes[i] * normal_cdf(s * (d1 - std_dev)));
  }
  return out;
}

Greeks black_scholes_greeks(OptionKind kind, double spot, double strike, double expiry, double rate,
                            double dividend, double vol) {
  const double price = black_scholes_price(kind, spot, strike, expiry, rate, dividend, vol);
  require_greeks_defined(expiry, vol);
  const int s = sign_of(kind);
  const double sq = std::sqrt(expiry);
  const double d1 =
      (std::log(spot / strike) + (rate - dividend + 0.5 * vol * vol) * expiry) / (vol * sq);
  const double d2 = d1 - vol * sq;
  const double dq = std::exp(-dividend * expiry);
  const double dr = std::exp(-rate * expiry);
  return Greeks{
      .price = price,
      .delta = s * dq * normal_cdf(s * d1),
      .gamma = dq * normal_pdf(d1) / (spot * vol * sq),
      .vega = spot * dq * normal_pdf(d1) * sq,
      .theta = -spot * dq * normal_pdf(d1) * vol / (2.0 * sq) -
               s * rate * strike * dr * normal_cdf(s * d2) +
               s * dividend * spot * dq * normal_cdf(s * d1),
      .rho = s * strike * expiry * dr * normal_cdf(s * d2),
  };
}

Greeks black76_greeks(OptionKind kind, double forward, double strike, double expiry, double rate,
                      double vol) {
  const double price = black76_price(kind, forward, strike, expiry, rate, vol);
  require_greeks_defined(expiry, vol);
  const int s = sign_of(kind);
  const double sq = std::sqrt(expiry);
  const double d1 = std::log(forward / strike) / (vol * sq) + 0.5 * vol * sq;
  const double dr = std::exp(-rate * expiry);
  return Greeks{
      .price = price,
      .delta = dr * s * normal_cdf(s * d1),
      .gamma = dr * normal_pdf(d1) / (forward * vol * sq),
      .vega = dr * forward * normal_pdf(d1) * sq,
      .theta = -dr * forward * normal_pdf(d1) * vol / (2.0 * sq) + rate * price,
      .rho = -expiry * price,
  };
}

Greeks bachelier_greeks(OptionKind kind, double forward, double strike, double expiry, double rate,
                        double normal_vol) {
  const double price = bachelier_price(kind, forward, strike, expiry, rate, normal_vol);
  require_greeks_defined(expiry, normal_vol);
  const int s = sign_of(kind);
  const double sq = std::sqrt(expiry);
  const double std_dev = normal_vol * sq;
  const double d = (forward - strike) / std_dev;
  const double dr = std::exp(-rate * expiry);
  return Greeks{
      .price = price,
      .delta = dr * s * normal_cdf(s * d),
      .gamma = dr * normal_pdf(d) / std_dev,
      .vega = dr * sq * normal_pdf(d),
      .theta = -dr * normal_vol * normal_pdf(d) / (2.0 * sq) + rate * price,
      .rho = -expiry * price,
  };
}

}  // namespace qpe
