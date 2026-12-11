import numpy as np
import pandas as pd

from config import TRAIN, TEST


def ice_sessions(start, end):
    """Return ICE Brent trading sessions for the two lab windows.

    Exclude full closures for this product. A missing quote for an individual
    option leaves the session in the calendar. For example, 1 May 2020 was
    a Brent session and both training futures have settlements for that date.
    """
    closures = pd.to_datetime(["2020-04-10", "2020-12-25", "2021-01-01", "2022-04-15"])
    return pd.bdate_range(start, end).difference(closures)


def fixing_schedule(config):
    """Use the first future before its last trading day and the second from that day onward."""
    if config.averaging_month not in (TRAIN.averaging_month, TEST.averaging_month):
        raise ValueError(f"Unverified ICE fixing month: {config.averaging_month}")
    month = pd.Period(config.averaging_month, freq="M")
    dates = ice_sessions(month.start_time, month.end_time)
    if config.front_expiry not in dates or config.front_expiry == dates[0]:
        raise ValueError("Front expiry must be an ICE session with at least one preceding fixing")
    first, second = config.contracts
    return pd.DataFrame({"date": dates, "future_ticker":
                         np.where(dates < config.front_expiry, first, second)})


def build_calendar(valuation_date, contracts, schedule=None):
    """Split the fixing schedule at the valuation date, including today's fixing as observed.

    Inputs are the valuation date, both futures codes and an optional custom
    schedule. Returns observed and remaining fixing rows, followed by the
    time increments in years from valuation to each remaining fixing.
    """
    if schedule is None:
        for config in (TRAIN, TEST):
            if tuple(contracts) == config.contracts:
                schedule = fixing_schedule(config)
                break
        else:
            raise ValueError("Provide the fixing schedule for these contracts")
    observed = schedule.loc[schedule.date <= valuation_date]
    future = schedule.loc[schedule.date > valuation_date]
    dates = pd.DatetimeIndex(future.date).insert(0, valuation_date)
    return observed, future, (dates[1:] - dates[:-1]).days.to_numpy() / 365
