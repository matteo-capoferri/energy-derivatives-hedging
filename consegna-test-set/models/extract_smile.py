import numpy as np
import pandas as pd
from models.black76 import implied_volatility


def smile_nodes(quotes, *, time=None, skip_invalid=False):
    """Invert option quotes and return mean implied volatility by sorted strike.

    Inputs are the selected quotes and, optionally, a common remaining time
    in years. Set skip_invalid to discard prices that cannot be inverted and
    nonpositive volatility estimates when constructing a fallback smile.
    """
    nodes = []
    for row in quotes.itertuples(index=False):
        try:
            iv = implied_volatility(
                row.underlying_settlement, row.strike,
                row.time_to_expiry_days / 365 if time is None else time,
                row.settlement_price, row.option_type,
            )
        except ValueError:
            if not skip_invalid:
                raise
            continue
        if not skip_invalid or (np.isfinite(iv) and iv > 0):
            nodes.append((row.strike, iv))
    return pd.DataFrame(nodes, columns=['K', 'IV']).groupby('K').IV.mean().sort_index()


def extract_smile(quotes):
    """
    INPUT:
        quotes = filtered option quotes for all contracts and market dates.

    OUTPUT:
        smiles = dictionary organized as smiles[contract][day].
            K = unique strikes in increasing order.
            IV = mean implied volatilities at those strikes, as decimals.

    Calculate one smile per contract and day.
    Average call and put IV values when they share the same strike.
    Input prices must exceed intrinsic value, as enforced by preprocessing.
    """
    smiles = {}

    for contract in quotes["actual_underlying_ticker"].unique():
        contract_quotes = quotes.loc[quotes["actual_underlying_ticker"] == contract]
        smiles[contract] = {}

        for day in sorted(contract_quotes["date"].unique()):
            daily_quotes = contract_quotes.loc[contract_quotes["date"] == day]
            daily_smile = smile_nodes(daily_quotes)

            smiles[contract][day] = {
                "K": daily_smile.index.tolist(),
                "IV": daily_smile.tolist(),
            }

    return smiles
