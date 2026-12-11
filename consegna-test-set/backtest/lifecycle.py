"""ICE Brent option delivery and futures-style cash flows."""
from dataclasses import dataclass
import re

import numpy as np
import pandas as pd

from preprocessing.build_calendar import ice_sessions


class UnsupportedSettlement(ValueError):
    """The available market data do not support a clearing cash flow."""


def unique(values, name, *, required=False):
    values = np.asarray(pd.Series(values, dtype=float).dropna().unique())
    if len(values) > 1 or (len(values) and not np.isfinite(values[0])):
        raise UnsupportedSettlement(f"Ambiguous {name}")
    if not len(values) and required:
        raise UnsupportedSettlement(f"Missing {name}")
    return float(values[0]) if len(values) else np.nan


def future_market(day, ticker, spot, rows):
    """Return (settlement, bid, ask) for the requested future and date.

    Inputs are the date, future ticker, futures settlement table and raw
    option quote rows. When the future is absent from the settlement table,
    use the underlying prices from matching option quotes on the same date.
    """
    if (day, ticker) in spot.index:
        row = spot.loc[(day, ticker)]
        if np.isfinite(row.settlement):
            return tuple(float(row.get(key, np.nan)) for key in ("settlement", "bid", "ask"))
    rows = rows.loc[rows.date.eq(day) & rows.actual_underlying_ticker.eq(ticker)]
    settlement = unique(rows.get("underlying_settlement", []), f"{ticker} settlement on {day}",
                        required=True)
    quotes = []
    for key in ("bid", "ask"):
        try:
            quotes.append(unique(rows.get("underlying_" + key, []), f"{ticker} {key} on {day}"))
        except UnsupportedSettlement:
            quotes.append(np.nan)
    return settlement, *quotes


@dataclass(frozen=True)
class Delivery:
    ticker: str
    date: pd.Timestamp
    action: str
    final_option: float
    future_basis: float
    futures: int
    published_option: float


def option_delivery(option, quantity, spot, expiry_rows):
    """Calculate an option's expiry mark and any resulting futures delivery.

    Inputs are the expired option metadata, signed lot position, futures
    settlements and raw expiry-day quotes. Returns a Delivery record with
    the final option value, settlement basis, signed delivered lots and
    clearing action. Check the published option mark when it is available.
    """
    date, ticker = option.expiration, option.actual_underlying_ticker
    settlement, _, _ = future_market(date, ticker, spot, expiry_rows)
    if not np.isfinite(option.strike) or option.strike <= 0:
        raise UnsupportedSettlement(f"Invalid strike for {option.option_ticker}")
    published = unique(expiry_rows.loc[expiry_rows.option_ticker.eq(option.option_ticker),
                                       "settlement_price"], f"{option.option_ticker} final option price")
    sign = {"Call": 1, "Put": -1}[option.option_type]
    intrinsic = round(sign * (settlement - option.strike), 8)
    exercised = intrinsic >= .01
    payoff = intrinsic if exercised else 0.
    # Worthless instruments can be displayed at the minimum quote tick.
    valid = abs(published - payoff) < 1e-8 or (not exercised and abs(published - .01) < 1e-8)
    if np.isfinite(published) and not valid:
        raise UnsupportedSettlement(f"{option.option_ticker} on {date}: published price "
                                    f"{published:g} conflicts with ICE exercise value {payoff:g}")
    action = ("exercise" if quantity > 0 else "assignment") if exercised else "lapse"
    return Delivery(ticker, date, action, payoff, settlement,
                    quantity * sign if exercised else 0, published)


def contract_last_trade_dates(marking_quotes, config):
    """Map Bloomberg CO tickers in the raw quotes and configuration to ICE last trading dates."""
    month_codes = "FGHJKMNQUVXZ"
    tickers = set(marking_quotes.actual_underlying_ticker.dropna()) | set(config.contracts)
    result = {}
    for ticker in sorted(tickers):
        match = re.fullmatch(r"CO([FGHJKMNQUVXZ])(\d{2})", ticker)
        if match is None:
            continue
        month = pd.Period(year=2000 + int(match[2]), month=month_codes.index(match[1]) + 1, freq="M") - 2
        sessions = ice_sessions(month.start_time, month.end_time)
        expiry = sessions[-1]
        if month.month == 12:
            expiry = sessions[-2]
        result[ticker] = expiry
    if result.get(config.contracts[0], config.front_expiry) != config.front_expiry:
        raise ValueError(f"{config.contracts[0]}: front expiry conflicts with ICE calendar")
    result[config.contracts[0]] = config.front_expiry
    return result


def cash_index_table(path):
    """Validate the optional cash settlement CSV and return its rows keyed by ticker."""
    if path is None:
        return {}
    data = pd.read_csv(path, parse_dates=["last_trade_date", "publication_date"])
    if (data.empty or data.ticker.duplicated().any() or data.isna().any().any()
            or not np.isfinite(data.cash_index).all()
            or not (data.publication_date > data.last_trade_date).all()):
        raise ValueError("Invalid official futures cash settlement table")
    return {row.ticker: row for row in data.itertuples(index=False)}
