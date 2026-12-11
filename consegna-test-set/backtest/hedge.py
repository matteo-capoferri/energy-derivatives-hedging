from math import isfinite


def rebalance_future(position, target, bid, ask, settlement, lot_size=1_000):
    """Trade toward the target at the observed bid or ask.

    Inputs are current and target positions in lots, the bid, ask and mark
    per barrel, and barrels per lot. Returns (filled position, execution P&L
    in USD). Keep the original position when the required quote is invalid.
    """
    trade = target - position
    if trade == 0:
        return position, 0.0

    execution_price = ask if trade > 0 else bid
    if not isfinite(execution_price) or execution_price < 0 or not isfinite(settlement):
        return position, 0.0
    if isfinite(bid) and isfinite(ask) and ask < bid:
        return position, 0.0

    execution_pnl = trade * lot_size * (settlement - execution_price)
    return target, execution_pnl


def target_futures(delta_per_barrel, barrels=1_000_000, lot_size=1_000):
    """Return the signed number of futures lots that offset the collar delta."""
    exposure = barrels * delta_per_barrel
    return round(-exposure / lot_size)


