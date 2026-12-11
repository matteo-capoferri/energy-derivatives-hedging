"""Reproduce the report's fixed-input pricing and common-mark comparisons."""

from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from backtest.backtesting import prepare_day
from sensitivities.collar_leg_sensitivities import collar_leg_sensitivities, price_deltas_vegas


def common_flat_pnl(daily, settings, market, smiles, sofr, notional):
    """Keep the original fills and replace only the OTC P&L with flat-tail marks."""
    flat = dict(settings, smile_extrapolation="flat")
    values = []
    for day in daily.index:
        _, arguments, _ = prepare_day(day, flat, market.spot, market.trading_quotes, sofr, daily.index[-1])
        values.append(notional * price_deltas_vegas(day, arguments, market.spot, smiles)[0])
    value = pd.Series(values, index=daily.index)
    return daily.hedged_pnl - daily.collar_pnl + value.sub(value.shift(fill_value=0.))


def pricing_audit(dates, settings, market, smiles, sofr):
    """Compare MM prices and Greeks against eight independent antithetic MC batches.

    Both pricers share the same contract, market inputs and delta convention.
    The returned estimates use USD per barrel, with vegas per unit of IV.
    """
    columns = ["put_value", "put_front_delta", "put_second_delta", "put_front_vega", "put_second_vega",
               "call_value", "call_front_delta", "call_second_delta", "call_front_vega", "call_second_vega"]
    batches, paths = 8, 32768
    stress_date = pd.Timestamp("2020-04-21")
    middle = stress_date if stress_date in dates and dates[0].year == 2020 else dates[len(dates) // 4]
    samples = []

    def values(day, arguments):
        legs = collar_leg_sensitivities(day, arguments, market.spot, smiles)
        return np.array([item for leg in ("put", "call")
                         for item in (abs(legs[leg]["value"]), *legs[leg]["deltas"], *legs[leg]["vegas"])])

    for day in dict.fromkeys((dates[0], middle, dates[-2])):
        _, arguments, _ = prepare_day(day, settings, market.spot, market.trading_quotes, sofr, dates[-1])
        mm = values(day, arguments)
        mm_times, mc_times, simulation = [], [], []
        mc_settings = dict(arguments, pricing_method="monte-carlo", mc_paths=paths)
        values(day, dict(mc_settings, mc_seed=9026))
        for seed in range(9027, 9027 + batches):
            start = perf_counter()
            values(day, arguments)
            mm_times.append(perf_counter() - start)
            start = perf_counter()
            simulation.append(values(day, dict(mc_settings, mc_seed=seed)))
            mc_times.append(perf_counter() - start)
        estimates = np.asarray(simulation)
        mean = estimates.mean(axis=0)
        interval = student_t.ppf(.975, batches - 1) * estimates.std(axis=0, ddof=1) / np.sqrt(batches)
        samples.append(dict(date=day.strftime("%Y-%m-%d"), mm=mm.tolist(), mc=mean.tolist(),
                            difference=(mm - mean).tolist(), halfwidth_95=interval.tolist(),
                            mm_ms=float(1000 * np.median(mm_times)), mc_ms=float(1000 * np.median(mc_times))))
    return dict(columns=columns, batches=batches, paths_per_batch=paths, samples=samples)
