def filter_option_quotes(quotes):
    """Keep live option quotes with a valid bid/ask and acceptable mid and spread."""
    days = quotes["time_to_expiry_days"]
    bid = quotes["option_bid"]
    ask = quotes["option_ask"]
    valid = (days > 0) & (days < float("inf"))
    valid &= (bid >= 0) & (ask >= bid) & (ask < float("inf"))
    quotes = quotes.loc[valid]

    bid = quotes["option_bid"]
    ask = quotes["option_ask"]
    mid = (bid + ask) / 2
    spread = ask - bid
    return quotes.loc[mid.ge(.05) & spread.le(.50 * mid)].copy()


def filter_smile_quotes(quotes):
    """Return quotes whose futures, strikes and settlements support IV inversion.

    Settlement prices must lie above intrinsic value and below the Black-76
    upper bound for the option type.
    """
    strike = quotes["strike"]
    future = quotes["underlying_settlement"]
    price = quotes["settlement_price"]

    valid_inputs = (strike > 0) & (strike < float("inf"))
    valid_inputs &= (future > 0) & (future < float("inf"))

    calls = quotes.option_type.eq("Call")
    puts = quotes.option_type.eq("Put")
    intrinsic = (future - strike).where(calls, strike - future).clip(lower=0.)
    upper = future.where(calls, strike)

    quotes = quotes.loc[
        valid_inputs
        & (calls | puts)
        & (price > intrinsic + 1e-10)
        & (price < upper)
    ]
    return quotes
