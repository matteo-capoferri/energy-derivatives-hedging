"""Collar value, delta, vega and equivalent strikes."""

import numpy as np
import pandas as pd

from models.estimate_rho import estimate_rho
from preprocessing.build_calendar import build_calendar
from preprocessing.market_inputs import market_inputs
from preprocessing.read_fixings import read_fixings
from pricing.make_collar_pricer_mm import make_collar_pricer_mm
from pricing.monte_carlo import DEFAULT_PATHS, DEFAULT_SEED, make_collar_pricer_mc, prepare_scenarios


def _valuation(today, arguments, spot, smiles, bump):
    """Prepare one session's market inputs for pricing and finite differences.

    Inputs are the valuation date, pricing settings, settlements, smiles and
    the volatility bump in decimal units. Returns a function that evaluates
    a candidate put strike, the observed fixing prices and the remaining
    fixing schedule, and the two market inputs when fixings remain. The
    function returns value, two deltas and two vegas.
    """
    if not np.isfinite(bump) or bump <= 0:
        raise ValueError("The volatility bump must be positive and finite")
    epsilon = arguments.get("eps", 1e-4)
    if not 0 < epsilon < 1:
        raise ValueError("eps must be between zero and one")

    today = pd.Timestamp(today)
    contracts = arguments["contracts"]
    observed, future, time_steps = build_calendar(today, contracts, arguments.get("schedule"))
    fixings = read_fixings(observed, spot)
    if future.empty:
        if not len(fixings):
            raise ValueError("At least one fixing is required to value the collar")
        average = fixings.sum() / len(fixings)

        def fixed_payoff(put_strike):
            net = max(put_strike - average, 0.) - max(average - arguments["Kc"], 0.)
            return arguments["DF"] * net, 0., 0., 0., 0.

        return fixed_payoff, fixings, future, ()

    uses_front = future["future_ticker"].eq(contracts[0]).to_numpy()
    active = uses_front.any(), (~uses_front).any()
    markets = [market_inputs(today, contract, available, spot, smiles)
               for contract, available in zip(contracts, active)]
    prices = [market[0] for market in markets]
    if "correlation" not in arguments:
        arguments = dict(arguments, correlation=estimate_rho(today, spot, contracts))

    if arguments.get("pricing_method", "mm") == "monte-carlo":
        # Reuse the same draws across legs and bumps so sampling noise does not drive the Greeks.
        scenarios = prepare_scenarios(uses_front, time_steps, arguments.get("mc_paths", DEFAULT_PATHS),
                                       arguments["correlation"], arguments.get("mc_seed", DEFAULT_SEED))

        def make_pricer(option_markets, settings):
            return make_collar_pricer_mc(fixings, uses_front, *option_markets, settings, scenarios)
    else:
        def make_pricer(option_markets, settings):
            return make_collar_pricer_mm(fixings, uses_front, time_steps, *option_markets, settings)

    def value_and_greeks(put_strike):
        settings = dict(arguments, Kp=put_strike)
        price_collar = make_pricer(markets, settings)
        value = price_collar(*prices)
        deltas = [0., 0.]
        vegas = [0., 0.]
        for index, available in enumerate(active):
            if not available:
                continue
            up, down = prices.copy(), prices.copy()
            step = epsilon * prices[index]
            up[index] += step
            down[index] -= step
            deltas[index] = (price_collar(*up) - price_collar(*down)) / (2 * step)

            shifted = markets.copy()
            price, smile = markets[index]
            shifted[index] = (price, {"K": smile["K"], "IV": np.asarray(smile["IV"]) + bump})
            price_shifted = make_pricer(shifted, settings)
            vegas[index] = (price_shifted(*prices) - value) / bump
        return value, *deltas, *vegas

    return value_and_greeks, fixings, future, markets


def price_deltas_vegas(today, arguments, spot, smiles, bump=1e-4):
    """Return value, two central deltas and two vegas per barrel after today's fixing.

    Inputs are the valuation date, pricing settings and market histories.
    Returns (value, front delta, second delta, front vega, second vega).
    Price bumps use the requested delta convention (sticky moneyness by
    default). Vega is measured per unit of decimal volatility.
    """
    evaluate, _, _, _ = _valuation(today, arguments, spot, smiles, bump)
    return evaluate(arguments["Kp"])


def collar_leg_sensitivities(today, arguments, spot, smiles):
    """Decompose the collar into the signed long put and short call.

    Inputs are the valuation date, collar pricing settings, futures settlements
    and smiles. Returns a dictionary by leg with its value, deltas and vegas
    per barrel, equivalent strikes and smile coverage for active futures.
    """
    today = pd.Timestamp(today)
    evaluate, fixings, future, markets = _valuation(today, arguments, spot, smiles, bump=1e-4)
    net = evaluate(arguments["Kp"])
    call = evaluate(0.)  # A zero-strike put isolates the short call.
    legs = {
        "put": dict(value=net[0] - call[0], deltas=np.subtract(net[1:3], call[1:3]),
                    vegas=np.subtract(net[3:], call[3:]), strike=None, strike_may=None),
        "call": dict(value=call[0], deltas=np.array(call[1:3]), vegas=np.array(call[3:]),
                     strike=None, strike_may=None),
    }
    if future.empty:
        return legs

    # Convert the strike on the full average to an effective remaining strike.
    observed_sum = fixings.sum()
    remaining_forward = np.mean([spot.at[(today, ticker), "settlement"]
                                 for ticker in future["future_ticker"]])
    for name, key in (("put", "Kp"), ("call", "Kc")):
        residual_strike = ((len(fixings) + len(future)) * arguments[key] - observed_sum) / len(future)
        if residual_strike > 0:
            for contract, field, (price, smile) in zip(arguments["contracts"], ("strike", "strike_may"), markets):
                if future["future_ticker"].eq(contract).any():
                    legs[name][field] = price * residual_strike / remaining_forward
                    mapped_strike = price * (residual_strike / remaining_forward)
                    nodes = smile["K"]
                    legs[name][field + "_outside_smile"] = mapped_strike < nodes[0] or mapped_strike > nodes[-1]
                    legs[name][field + "_previous_smile"] = smile.get("uses_previous_smile", False)
    return legs
