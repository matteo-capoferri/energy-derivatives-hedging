"""Measure sensitivity to missing settlements with trade decisions held fixed."""
import numpy as np
import pandas as pd

from backtest.option_marks import model_option_quote
from backtest.operational import OPTION_LEGS
from .score import scores


def settlement_errors(result, spot, marking_quotes, calibration_quotes, contracts):
    """Measure same-day model errors against observed option settlements.

    Inputs are a replay ledger, futures settlements, raw and calibration
    quotes, and the contracts under study. Sample low, at-the-money and high
    strikes for each chain. Return observed-minus-modeled errors grouped by
    whether the implied volatility was extrapolated.
    """
    quotes = marking_quotes.loc[
        marking_quotes.date.isin(result.index)
        & marking_quotes.actual_underlying_ticker.isin(contracts)
        & marking_quotes.expiration.gt(marking_quotes.date)
        & marking_quotes.option_type.isin(("Put", "Call"))
        & marking_quotes.settlement_price.between(0, np.inf, inclusive="left")
        & marking_quotes.strike.between(0, np.inf, inclusive="neither")
        & marking_quotes.underlying_settlement.between(0, np.inf, inclusive="neither")
    ].copy()
    quotes["atm_distance"] = abs(quotes.strike - quotes.underlying_settlement)
    errors = {False: [], True: []}
    for day, calibration in calibration_quotes.groupby("date", sort=False):
        daily = quotes.loc[quotes.date.eq(day)]
        for _, chain in daily.groupby(["actual_underlying_ticker", "expiration", "option_type"], sort=False):
            sample = {chain.strike.idxmin(), chain.strike.idxmax(), chain.atm_distance.idxmin()}
            for index in sorted(sample):
                option = chain.loc[index]
                try:
                    modeled = model_option_quote(day, option, calibration, spot)
                except ValueError:
                    continue
                errors[bool(modeled.iv_extrapolated)].append(option.settlement_price - modeled.settlement_price)
    return errors


def fixed_book_pnl(result, errors, lot_size, cash_growth, event_cash_index):
    """Revalue the option book at stressed marks with the original fills fixed.

    Inputs are the daily ledger, a sequence of mark shifts keyed by
    extrapolation status, barrels per lot and the cash accrual series.
    Returns daily hedge P&L with revised marks and funding cash flows.
    """
    previous_prices, previous_value, cash_shift = {}, 0., 0.
    pnl = []
    for session, (day, row) in enumerate(result.iterrows()):
        shifts = errors[session % len(errors)]
        prices, value_shift, event_shift = {}, 0., 0.
        for leg in OPTION_LEGS:
            expiry = row.get(f"{leg}_expiry_date", pd.NaT)
            expired_ticker = row.get(f"{leg}_expiry_ticker")
            if pd.notna(expiry) and expiry < day and expired_ticker in previous_prices:
                previous_day = result.index[session - 1]
                old_lots = result.at[previous_day, f"held_{leg}_quantity"]
                event_growth = event_cash_index.at[day] / event_cash_index.at[expiry] - 1.
                event_shift -= old_lots * lot_size * previous_prices[expired_ticker] * event_growth
            if row[f"held_{leg}_mark_source"] != "model":
                continue
            ticker = row[f"held_{leg}_ticker"]
            base = row[f"{leg}_model_price"]
            price = np.clip(base + shifts[bool(row[f"{leg}_model_extrapolated"])],
                            row[f"{leg}_model_intrinsic"], row[f"{leg}_model_upper"])
            prices[ticker] = price - base
            value_shift += row[f"held_{leg}_quantity"] * lot_size * prices[ticker]
        # Variation margin and slippage telescope to closing inventory times the mark change.
        change = value_shift - previous_value + cash_shift * (cash_growth.at[day] - 1.) + event_shift
        pnl.append(row.hedged_pnl + change)
        cash_shift += change
        previous_prices, previous_value = prices, value_shift
    return pd.Series(pnl, index=result.index)


def audit_option_marks(result, spot, marking_quotes, calibration_quotes, contracts, lot_size,
                       cash_growth, event_cash_index):
    """Estimate mark error bounds and apply stress scenarios to the daily ledger.

    Inputs are the replay ledger, market data and cash accrual parameters.
    Appends scenario P&L columns to the ledger when there are enough validation
    observations. Returns the error statistics, scenario scores and number of
    sessions with modeled option inventory before or after trading.
    """
    errors = settlement_errors(result, spot, marking_quotes, calibration_quotes, contracts)
    validation = {}
    for extrapolated, sample in errors.items():
        label = "extrapolated" if extrapolated else "inside_strike_range"
        validation[label] = {"n": len(sample)}
        if sample:
            p10, median, p90 = np.quantile(sample, [.10, .50, .90])
            validation[label].update(p10=float(p10), median=float(median), p90=float(p90),
                                     rmse=float(np.sqrt(np.mean(np.square(sample)))))

    scenarios = {}
    in_use = {bool(value) for leg in OPTION_LEGS
              for value in result.get(f"{leg}_model_extrapolated", pd.Series(dtype=bool)).dropna()}
    if all(len(errors[group]) >= 10 for group in in_use):
        low, high = [{group: float(np.quantile(errors[group], quantile)) for group in in_use}
                     for quantile in (.10, .90)]
        # Alternating shifts stress daily changes in model error, even with unchanged holdings.
        for label, shifts in (("p10", (low,)), ("p90", (high,)),
                              ("alternating_low_first", (low, high)), ("alternating_high_first", (high, low))):
            stressed = fixed_book_pnl(result, shifts, lot_size, cash_growth, event_cash_index)
            result[f"hedged_pnl_mark_{label}"] = stressed
            scenarios[label] = scores(stressed)

    end_modeled = result[[f"held_{leg}_mark_source" for leg in OPTION_LEGS]].eq("model").any(axis=1)
    before_or_after = end_modeled | end_modeled.shift(fill_value=False)
    return {"observed_minus_model_usd_per_barrel": validation, "fixed_book_scenarios": scenarios,
            "sessions_with_modeled_option_inventory_before_or_after": int(before_or_after.sum())}
