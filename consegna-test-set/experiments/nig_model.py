"""Bivariate NIG with a common inverse-Gaussian clock, vanilla calibration and exact simulation."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares
from scipy.special import roots_legendre

from models.black76 import black_76, implied_volatility


class NIGFailure(ValueError):
    """A calibration or simulation failure that calls for the GBM fallback."""


@dataclass(frozen=True)
class Settings:
    paths: int = 32768
    seed: int = 42
    vol_bump: float = 0.002
    min_strikes: int = 5
    max_evaluations: int = 100
    max_rmse_spreads: float = 2.0
    integration_tolerance: float = 0.01  # USD per barrel
    delta_se_limit: float = 0.02
    vega_se_limit: float = 2.0  # USD per barrel per unit of volatility

    def __post_init__(self):
        if self.paths < 4 or self.paths % 2 or self.seed < 0:
            raise ValueError('NIG requires an even path count of at least four and a non-negative seed')
        if self.min_strikes < 3 or self.max_evaluations < 1:
            raise ValueError('Invalid NIG calibration configuration')
        if not all(np.isfinite(v) and v > 0 for v in (self.vol_bump, self.max_rmse_spreads,
                self.integration_tolerance, self.delta_se_limit, self.vega_se_limit)):
            raise ValueError('Bump and tolerances must be finite and positive')


def parameters(x):
    """Transform fitted parameters to positive scales and exponential moment margins."""
    sigma, kappa = np.exp(x[:2]), np.exp(x[2])
    theta = -np.expm1(x[3:5]) / (2 * kappa) - sigma**2 / 2
    return sigma, theta, kappa


def cumulant(z, sigma, theta, kappa):
    a = -2 * kappa * theta * z - kappa * sigma**2 * z**2
    # Rationalization avoids cancellation for small kappa.
    return -a / (kappa * (1 + np.sqrt(1 + a)))


@lru_cache(maxsize=4)
def integration_grid(nodes, cutoff):
    u, weights = roots_legendre(nodes)
    return (u + 1) * cutoff / 2, weights * cutoff / 2


def vanilla_prices(future, strike, time, kind, x, leg, *, nodes=192, cutoff=160.):
    """Return undiscounted futures-option values using Lewis Fourier pricing."""
    strike, time = np.asarray(strike, float), np.asarray(time, float)
    if future <= 0 or np.any(strike <= 0) or np.any(time <= 0):
        raise NIGFailure('nonpositive_pricing_inputs')
    sigma, theta, kappa = parameters(x)
    sigma, theta = sigma[leg], theta[leg]
    u, weights = integration_grid(nodes, cutoff)
    z = 1j * (u - .5j)
    exponent = cumulant(z, sigma, theta, kappa) - z * cumulant(1., sigma, theta, kappa)
    integrand = np.exp(np.outer(time, exponent) + 1j * np.outer(np.log(future / strike), u))
    integral = integrand.real @ (weights / (u*u + .25))
    call = future - np.sqrt(future * strike) * integral / np.pi
    result = np.where(np.asarray(kind) == 'Call', call, call - future + strike)
    if not np.isfinite(result).all():
        raise NIGFailure('nonfinite_vanilla_prices')
    return result


def calibration_data(today, contracts, quotes, spot, settings):
    """Build current OTM chains with one expiry and sufficient strikes per future."""
    data = []
    for contract in contracts:
        rows = quotes.loc[(quotes.date == today) & (quotes.actual_underlying_ticker == contract)].copy()
        future = float(spot.settlement.get((today, contract), np.nan))
        if not np.isfinite(future) or future <= 0:
            raise NIGFailure('invalid_future')
        rows = rows.loc[((rows.option_type == 'Call') & (rows.strike >= future))
                        | ((rows.option_type == 'Put') & (rows.strike < future))]
        if rows.strike.nunique() < settings.min_strikes or rows.expiration.nunique() != 1:
            raise NIGFailure('insufficient_current_smile')
        time = (rows.expiration - today).dt.days.to_numpy() / 365
        strike, price = rows.strike.to_numpy(), rows.settlement_price.to_numpy()
        spread = (rows.option_ask - rows.option_bid).to_numpy()
        if (not np.isfinite([time, strike, price, spread]).all() or np.any(time <= 0)
                or np.any(strike <= 0) or np.any(spread <= 0) or np.any(price <= 0)):
            raise NIGFailure('invalid_calibration_quotes')
        kinds = rows.option_type.to_numpy()
        try:
            iv = np.array([implied_volatility(future, k, t, p, kind)
                           for k, t, p, kind in zip(strike, time, price, kinds)])
        except ValueError as exc:
            raise NIGFailure('invalid_market_iv') from exc
        data.append(dict(future=future, strike=strike, time=time, kind=kinds,
                         price=price, spread=spread, iv=iv))
    return data


def calibrate(data, settings, initial=None):
    """Fit five parameters with a common clock using spread-weighted vanilla errors."""
    start = (np.r_[np.log([np.median(d['iv']) for d in data]), np.log(.2), 0., 0.]
             if initial is None else initial)
    lower = np.array([-5., -5., -7., -3., -3.])
    upper = np.array([1., 1., 3., 4., 4.])

    def residual(x):
        return np.concatenate([(vanilla_prices(d['future'], d['strike'], d['time'], d['kind'], x, i)
                                - d['price']) / d['spread'] for i, d in enumerate(data)])

    fit = least_squares(residual, np.clip(start, lower + 1e-6, upper - 1e-6),
                        bounds=(lower, upper), max_nfev=settings.max_evaluations,
                        ftol=1e-7, xtol=1e-7, gtol=1e-7)
    if not fit.success:
        raise NIGFailure('calibration_not_converged')
    rmse = float(np.sqrt(np.mean(fit.fun**2)))
    if rmse > settings.max_rmse_spreads:
        raise NIGFailure('calibration_outside_spreads')
    if np.any(np.minimum(fit.x-lower, upper-fit.x) < 1e-5):
        raise NIGFailure('calibration_on_numerical_boundary')
    if np.linalg.cond(fit.jac) > 1e8:
        raise NIGFailure('unidentified_parameters')
    for i, d in enumerate(data):
        ordinary = vanilla_prices(d['future'], d['strike'], d['time'], d['kind'], fit.x, i)
        refined = vanilla_prices(d['future'], d['strike'], d['time'], d['kind'], fit.x, i,
                                 nodes=384, cutoff=320.)
        if np.max(np.abs(ordinary-refined)) > settings.integration_tolerance:
            raise NIGFailure('fourier_not_converged')
    return fit.x, rmse


def volatility_shift(data, leg, bump):
    shifted = [d.copy() for d in data]
    d = shifted[leg]
    d['price'] = np.array([black_76(d['future'], k, t, iv+bump, kind)
                          for k, t, iv, kind in zip(d['strike'], d['time'], d['iv'], d['kind'])])
    return shifted


def brownian_correlation(x, return_correlation):
    sigma, theta, kappa = parameters(x)
    variance = sigma**2 + kappa * theta**2
    rho = (return_correlation*np.sqrt(variance.prod()) - kappa*theta.prod()) / sigma.prod()
    if not np.isfinite(rho) or abs(rho) > 1:
        raise NIGFailure('incompatible_dependence')
    return float(rho)


def simulate_factors(x, steps, rho, settings):
    """Simulate exact NIG increments with adjacent antithetic pairs and a shared seed."""
    if settings.paths < 4 or settings.paths % 2 or not -1 <= rho <= 1:
        raise ValueError('NIG requires an even path count of at least four and valid correlation')
    steps = np.asarray(steps, float)
    if not np.isfinite(steps).all() or np.any(steps <= 0):
        raise ValueError('Invalid simulation time steps')
    sigma, theta, kappa = parameters(x)
    rng = np.random.default_rng(settings.seed)
    size = (settings.paths // 2, len(steps))
    v, uniform = rng.standard_normal(size)**2, rng.random(size)
    a = kappa*v / (2*steps)
    small = steps / (1 + a + np.sqrt(a*(a+2)))
    clock = np.where(uniform <= steps/(steps+small), small, steps**2/small)
    clock = np.repeat(clock, 2, axis=0)
    normals = rng.standard_normal((*size, 2))
    normals[..., 1] = rho*normals[..., 0] + np.sqrt(1-rho*rho)*normals[..., 1]
    normals = np.stack([normals, -normals], axis=1).reshape(settings.paths, len(steps), 2)
    drift = cumulant(1., sigma, theta, kappa)
    with np.errstate(over='raise', invalid='raise'):
        increments = theta*clock[..., None] + sigma*np.sqrt(clock[..., None])*normals - steps[:, None]*drift
        factors = np.exp(np.cumsum(increments, axis=1))
    if not np.isfinite(factors).all():
        raise NIGFailure('nonfinite_simulation')
    return factors


def mean_and_se(samples):
    pairs = (samples[::2] + samples[1::2]) / 2
    return pairs.mean(axis=0), pairs.std(axis=0, ddof=1) / np.sqrt(len(pairs))
