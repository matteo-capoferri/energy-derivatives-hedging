"""Market snapshots, hedge selection and accounting checks for the replay."""

import numpy as np

from config import OPTION_MIN_DAYS, OPTION_STRIKE_BAND
from models.black76 import black_greeks, implied_volatility
from models.estimate_rho import estimate_rho
from preprocessing.sofr import discount_factor


def prepare_day(today, pricing_arguments, spot, quotes, sofr, payment_date):
    """Prepare the collar inputs and funding for one session.

    Inputs are the session date, existing pricing settings, futures and
    option quote histories, and optional SOFR rates and payment date.
    Returns today's quotes, a copy of the settings with updated correlation
    and discount factor, and the cash growth factor since the prior session.
    """
    today_quotes = quotes.loc[quotes.date.eq(today)]
    rho = estimate_rho(today, spot, pricing_arguments["contracts"])
    today_args = dict(pricing_arguments, correlation=rho)
    today_args.setdefault("DF", 1.0)
    cash_growth = 1.0
    if sofr is not None:
        rate = sofr.at[today, "known_rate"]
        today_args["DF"] = discount_factor(today, payment_date, rate)
        cash_growth = sofr.at[today, "cash_growth"]

    return today_quotes, today_args, cash_growth


def nearest_option(candidates, target_strike):
    ranked = candidates.assign(distance=abs(candidates.strike - target_strike),
                               spread=candidates.option_ask - candidates.option_bid)
    return ranked.sort_values(["distance", "spread", "option_ticker"]).iloc[0].copy()


def select_option(today, contract, quotes, previous=None, excluded=(), *,
                  option_type, target_moneyness=1.0, rank_candidates=nearest_option):
    """Retain an eligible hedge or search the target future and its correlated proxies.

    Inputs specify the date, eligible quote history, option type, target
    moneyness, prior selection and excluded underlyings. An optional ranking
    function orders today's candidates. Returns a selected quote row or None
    if neither the target future nor a positively correlated proxy qualifies.
    """
    daily = quotes.loc[quotes.date.eq(today)
                       & quotes.option_type.eq(option_type)
                       & ~quotes.actual_underlying_ticker.isin(excluded)]
    lower, upper = 1 - OPTION_STRIKE_BAND, 1 + OPTION_STRIKE_BAND
    if (previous is not None and previous.option_type == option_type
            and previous.actual_underlying_ticker not in excluded
            and (previous.expiration - today).days >= OPTION_MIN_DAYS):
        peers = daily.loc[daily.actual_underlying_ticker.eq(previous.actual_underlying_ticker)
                          & daily.expiration.eq(previous.expiration)]
        if peers.empty or lower <= previous.strike / (peers.underlying_settlement.iloc[0] * target_moneyness) <= upper:
            current = daily.loc[daily.option_ticker.eq(previous.option_ticker)]
            # Keep the original date so the engine still requires a current quote to trade.
            return (previous if current.empty else current.iloc[0]).copy()

    target_strikes = daily.underlying_settlement * target_moneyness
    eligible = daily.loc[(daily.expiration - today).dt.days.ge(OPTION_MIN_DAYS)
                         & (daily.strike / target_strikes).between(lower, upper)]

    def pick(underlying):
        candidates = eligible.loc[eligible.actual_underlying_ticker.eq(underlying)]
        if candidates.empty:
            return None
        return rank_candidates(candidates, candidates.underlying_settlement * target_moneyness)

    selected = pick(contract)
    if selected is not None or eligible.empty:
        return selected

    # Rank proxies using only futures returns available by the valuation date.
    history = quotes.loc[quotes.date.le(today), ["date", "actual_underlying_ticker", "underlying_settlement"]]
    prices = history.drop_duplicates().pivot(
        index="date", columns="actual_underlying_ticker", values="underlying_settlement"
    ).sort_index()
    if contract not in prices:
        return None
    correlations = np.log(prices).diff().tail(60).corr(min_periods=20)[contract].drop(contract)
    for underlying in correlations[correlations.gt(0)].sort_values(ascending=False).index:
        selected = pick(underlying)
        if selected is not None:
            return selected
    return None


def evaluate_option(today, option, spot, quotes):
    """Return Black-76 delta and vega per barrel for the supplied option mark.

    Inputs are the valuation date, option metadata, futures settlements and
    quote history. Use the mark's implied volatility when available, or infer
    it from the option settlement before evaluating the Greeks.
    """
    # Model marks carry their IV explicitly: avoid inverting a tiny rounded price.
    option_iv = option.get("mark_iv")
    if option_iv is None:
        option_iv = implied_volatility(
            option["underlying_settlement"], option["strike"],
            option["time_to_expiry_days"] / 365,
            option["settlement_price"], option["option_type"],
        )
    option_underlying = option["actual_underlying_ticker"]
    # Same Greeks in both cases; only the source of the futures price differs.
    # Use spot when available, otherwise the latest underlying price in quotes.
    if (today, option_underlying) in spot.index:
        latest_future_price = spot.at[(today, option_underlying), "settlement"]
    else:
        history = quotes.loc[(quotes["actual_underlying_ticker"] == option_underlying)
                             & (quotes["date"] <= today)].sort_values("date")
        latest_future_price = history["underlying_settlement"].iloc[-1]
    return black_greeks(
        latest_future_price, option["strike"],
        (option["expiration"] - today).days / 365,
        option_iv, option["option_type"],
    )


def check_accounting(result):
    """Reconcile daily P&L with the change in portfolio value, starting from zero."""
    pnl_from_values = result.portfolio_value - result.portfolio_value.shift(fill_value=0.)
    error = result.hedged_pnl - pnl_from_values
    if not np.isfinite(error).all() or not np.allclose(error, 0.0, rtol=0.0, atol=1e-6):
        raise ValueError("Il P&L per componenti non riconcilia con il valore del portafoglio.")
    return error
