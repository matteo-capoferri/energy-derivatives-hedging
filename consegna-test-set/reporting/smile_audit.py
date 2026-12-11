"""Validate collar smile tails against withheld observed volatility nodes."""

import numpy as np

from pricing.select_vols import smile_vol


def audit_smiles(smiles, sessions):
    """Return matched out-of-grid IV errors for flat and PCHIP tails.

    Inputs are the smiles by contract and date, and the backtest sessions.
    Remove one outer strike at a time from smiles with at least three nodes.
    Refit on the surviving nodes and compare with the omitted IV on the
    same date. Return error statistics in volatility percentage points.
    """
    errors = {"flat": [], "pchip": []}
    for history in smiles.values():
        for date, smile in history.items():
            if date not in sessions or len(smile["K"]) < 3:
                continue
            for edge, remaining in ((0, slice(1, None)), (-1, slice(None, -1))):
                strike, observed = smile["K"][edge], smile["IV"][edge]
                training = {key: smile[key][remaining] for key in ("K", "IV")}
                for method, sample in errors.items():
                    sample.append(100 * (smile_vol(strike, training, method) - observed))

    result = {"observations": len(errors["flat"])}
    for method, sample in errors.items():
        if sample:
            result[method] = {"mae_iv_points": float(np.mean(np.abs(sample))),
                              "rmse_iv_points": float(np.sqrt(np.mean(np.square(sample))))}
    return result
