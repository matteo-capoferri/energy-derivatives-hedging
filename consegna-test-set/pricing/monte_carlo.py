"""Monte Carlo pricing for a Brent collar on the average of the fixing prices."""

import numpy as np
from scipy.optimize import brentq

from models.simulate_paths import prepare_brownians
from pricing.select_vols import select_vols


DEFAULT_PATHS = 10_000
DEFAULT_SEED = 42


def _option_pricer(uses_front, front_market, second_market, scenarios, extrapolation, *, fixed_iv=False):
    """Return a pricer for a single option on the average of the remaining fixings.

    Inputs identify the future used at each fixing, both reference smiles and
    the simulated Brownian paths. The returned function takes an effective
    strike, a put/call flag and two current forwards, then returns the mean
    undiscounted payoff per barrel.
    """
    times, fixing_shocks = scenarios
    ref_front, smile_front = front_market
    ref_second, smile_second = second_market
    iv_reference = np.where(uses_front, ref_front, ref_second).mean() if fixed_iv else None

    def option_value(strike, is_put, front, second):
        forwards = np.where(uses_front, front, second)
        average_forward = forwards.mean()
        if strike <= 0:
            return 0. if is_put else average_forward - strike

        smile_forward = average_forward if iv_reference is None else iv_reference
        front_vol, second_vol = select_vols(strike, ref_front, ref_second, smile_forward,
                                           smile_front, smile_second, extrapolation)
        # Select the volatility of the contract assigned to each fixing.
        volatility = np.where(uses_front, front_vol, second_vol)
        returns = -0.5 * volatility**2 * times + volatility * fixing_shocks
        average = (forwards * np.exp(returns)).mean(axis=1)
        payoff = strike - average if is_put else average - strike
        return np.maximum(payoff, 0.).mean()

    return option_value


def prepare_scenarios(uses_front, time_steps, n_paths, correlation, seed):
    """Sample both futures and return the time grid and shocks used in the average.

    Inputs are the front-contract mask, time increments in years, simulation
    size, futures correlation and random seed. Returns cumulative times and
    a matrix with one row per path and one column per remaining fixing.
    """
    times, front, second = prepare_brownians(time_steps, n_paths, correlation, seed)
    return times, np.where(uses_front, front, second)


def make_collar_pricer_mc(observed, uses_front, front_market, second_market, settings, scenarios):
    """Return a Monte Carlo pricer for the signed collar value per barrel.

    Inputs are observed fixings, the contract mask for the remaining fixings,
    reference forwards and smiles, strikes and discount factor, and prepared
    paths. The returned function takes two current futures prices and reuses
    the same paths when averaging put and call payoffs.
    """
    remaining = len(uses_front)
    n_fixings = len(observed) + remaining
    fixed_sum = np.sum(observed)
    # Fold realized fixings into the strikes for the remaining average.
    put = (n_fixings * settings["Kp"] - fixed_sum) / remaining
    call = (n_fixings * settings["Kc"] - fixed_sum) / remaining
    weight = settings["DF"] * remaining / n_fixings
    option_value = _option_pricer(uses_front, front_market, second_market, scenarios,
                                  settings.get("smile_extrapolation", "flat"),
                                  fixed_iv=settings.get("delta_convention") == "fixed-iv")

    def collar_value(front, second):
        return weight * (option_value(put, True, front, second) - option_value(call, False, front, second))

    return collar_value


def calculate_collar_strike_mc(front, second, smiles, issue, contracts, future, time_steps, call_strike,
                               *, correlation, n_paths, seed, extrapolation="flat"):
    """Return the put strike that makes the simulated collar worth zero at issue.

    Inputs are the initial forwards and smiles, issue date, contract codes,
    future fixing schedule, time increments and fixed call strike. Correlation,
    path count and seed define one set of scenarios held fixed across trials.
    """
    uses_front = future.future_ticker.eq(contracts[0]).to_numpy()
    scenarios = prepare_scenarios(uses_front, time_steps, n_paths, correlation, seed)
    option_value = _option_pricer(uses_front, (front, smiles[contracts[0]][issue]),
                                  (second, smiles[contracts[1]][issue]), scenarios, extrapolation)
    call_price = option_value(call_strike, False, front, second)

    def collar_value(strike):
        return option_value(strike, True, front, second) - call_price

    upper = max(call_strike, front, second)
    for _ in range(16):
        if collar_value(upper) >= 0:
            return brentq(collar_value, 0., upper)
        upper *= 2
    raise ValueError("Could not bracket the Monte Carlo zero-cost strike")
