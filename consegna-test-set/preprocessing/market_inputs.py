import logging


def market_inputs(today, contract, active, spot, smiles):
    """Return a contract's futures price and volatility smile for a valuation date.

    Inputs indicate whether the contract has remaining fixings and supply the
    futures settlement and smile histories. Returns a (price, smile) tuple.
    A missing current smile falls back to the latest earlier smile at the
    same strike-to-forward ratios.
    """
    if not active:
        # A future with no remaining fixings contributes nothing to the valuation.
        return 1.0, {"K": [1.0], "IV": [0.0]}

    price = spot.at[(today, contract), "settlement"]
    history = smiles.get(contract, {})
    if today in history:
        return price, history[today]

    previous_dates = [day for day in history if day < today]
    if not previous_dates:
        raise ValueError(f"Nessuno smile disponibile per {contract} al {today:%Y-%m-%d}")
    previous_day = max(previous_dates)
    previous_smile = history[previous_day]
    previous_price = spot.at[(previous_day, contract), "settlement"]

    # Rescale strikes to preserve implied volatility at the same moneyness K/F.
    scale = price / previous_price
    strikes = [strike * scale for strike in previous_smile["K"]]
    logging.getLogger(__name__).debug(
        "%s il %s: uso lo smile del %s", contract, today.date(), previous_day.date()
    )
    return price, {"K": strikes, "IV": previous_smile["IV"], "uses_previous_smile": True}
