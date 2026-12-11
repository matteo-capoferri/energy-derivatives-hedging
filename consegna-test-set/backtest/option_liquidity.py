"""Option selection and size limits based on recent eligible quotes."""
import math

import pandas as pd

from config import OPTION_STRIKE_BAND
from models.black76 import black_greeks, implied_volatility
from preprocessing.build_calendar import ice_sessions


QUOTE_LOOKBACK = 20


def quote_availability(quotes, dates):
    """Estimate eligible quote frequency from a trailing window of ICE sessions.

    Inputs are the eligible quote history and replay dates. Returns a table
    indexed by replay date with one column per option ticker and frequencies
    between zero and one. Add one eligible prior observation for smoothing.
    """
    first = min(dates[0], quotes.date.min()) if not quotes.empty else dates[0]
    sessions = ice_sessions(first, dates[-1]).union(dates)
    observed = pd.crosstab(quotes.date, quotes.option_ticker).reindex(sessions, fill_value=0).gt(0)
    # Today's quote can support execution, but its presence is not part of today's trailing history.
    prior = observed.shift(1, fill_value=False).rolling(QUOTE_LOOKBACK, min_periods=1).sum()
    prior_sessions = pd.Series(range(len(sessions)), index=sessions).clip(upper=QUOTE_LOOKBACK)
    return (prior + 1).div(prior_sessions + 1, axis=0).loc[dates]


def rank_liquid_options(candidates, target_strike, availability):
    """Return the highest-ranked candidate, or None if no usable vega is available.

    Inputs are candidate quote rows, their target strikes and a history-based
    availability value per ticker. Rank by strike distance, spread per one
    percentage point of implied-volatility exposure and quote frequency.
    """
    by_strike = abs(candidates.strike / target_strike - 1) / OPTION_STRIKE_BAND
    by_history = 1 - candidates.option_ticker.map(availability)
    scores = {}
    for index, row in candidates.iterrows():
        time = row.time_to_expiry_days / 365
        try:
            iv = implied_volatility(row.underlying_settlement, row.strike, time,
                                    row.settlement_price, row.option_type)
            _, vega = black_greeks(row.underlying_settlement, row.strike, time, iv, row.option_type)
        except ValueError:
            continue
        if math.isfinite(vega) and vega > 0:
            spread = (row.option_ask - row.option_bid) / (0.01 * vega)
            scores[index] = float(by_strike.at[index] + by_history.at[index] + spread)
    if not scores:
        return None
    best = min(scores, key=lambda index: (scores[index], candidates.at[index, "option_ticker"]))
    return candidates.loc[best].copy()


def limit_option_increase(before, target, frequency):
    """Scale newly requested risk by quote frequency while allowing reductions in full."""
    retained = abs(before) if before * target > 0 else 0
    limit = max(retained, math.floor(abs(target) * frequency))
    return int(math.copysign(min(abs(target), limit), target))


def reduction_target(before, target):
    """Clamp a target to the range between the existing position and zero."""
    return min(max(target, min(before, 0)), max(before, 0))
