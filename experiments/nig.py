"""Use calibrated NIG Greeks with the shared GBM marks and replay."""

import numpy as np

from preprocessing.build_calendar import build_calendar
from preprocessing.read_fixings import read_fixings
from sensitivities.collar_leg_sensitivities import collar_leg_sensitivities
from .nig_model import (NIGFailure, Settings, brownian_correlation, calibrate,
                        calibration_data, mean_and_se, parameters, simulate_factors,
                        volatility_shift)


def collar_samples(today, arguments, spot, x, settings):
    """Return signed per-path leg payoffs and price derivatives for the remaining fixings."""
    observed, future, steps = build_calendar(today, arguments['contracts'], arguments.get('schedule'))
    sigma, theta, kappa = parameters(x)
    # Sampling errors require a finite second moment.
    if np.any(1 - 4*kappa*theta - 4*kappa*sigma**2 <= 0):
        raise NIGFailure('infinite_second_moment')
    rho = brownian_correlation(x, arguments['correlation'])
    factors = simulate_factors(x, steps, rho, settings)
    means, errors = mean_and_se(factors)
    if np.any(abs(means-1) > 6*errors + .002):
        raise NIGFailure('martingale_check_failed')
    contracts = arguments['contracts']
    forwards = np.array([spot.at[(today, c), 'settlement'] for c in contracts])
    if not np.isfinite(forwards).all() or np.any(forwards <= 0):
        raise NIGFailure('invalid_future')
    count = len(observed) + len(future)
    # Differentiate the fixing average holding the calibrated parameters fixed.
    weights = np.column_stack([factors[:, future.future_ticker.eq(c), i].sum(axis=1)/count
                               for i, c in enumerate(contracts)])
    average = read_fixings(observed, spot).sum()/count + weights @ forwards
    discount = arguments.get('DF', 1.)
    payoffs = discount*np.column_stack([np.maximum(arguments['Kp']-average, 0),
                                       -np.maximum(average-arguments['Kc'], 0)])
    active = np.column_stack([average < arguments['Kp'], average > arguments['Kc']])
    deltas = -discount*active[:, :, None]*weights[:, None, :]
    return payoffs, deltas


class NIGHedge:
    """Calibrate NIG daily and fall back to the GBM Greeks if any estimate fails."""
    def __init__(self, quotes, settings=Settings()):
        self.quotes, self.settings = quotes, settings
        self.previous = None
        self.records = []

    def __call__(self, today, arguments, spot, smiles):
        # All hedge variants use the same GBM marks.
        legs = collar_leg_sensitivities(today, arguments, spot, smiles)
        record = dict(date=today, model='GBM', reason='settled')
        if build_calendar(today, arguments['contracts'], arguments.get('schedule'))[1].empty:
            self.records.append(record)
            return legs
        try:
            data = calibration_data(today, arguments['contracts'], self.quotes, spot, self.settings)
            x, rmse = calibrate(data, self.settings, self.previous)
            payoffs, delta_samples = collar_samples(today, arguments, spot, x, self.settings)
            deltas, delta_se = mean_and_se(delta_samples)
            vegas, vega_errors = [], []
            for i in range(2):
                shifted = volatility_shift(data, i, self.settings.vol_bump)
                bumped, _ = calibrate(shifted, self.settings, x)
                bumped_payoffs, _ = collar_samples(today, arguments, spot, bumped, self.settings)
                vega, error = mean_and_se((bumped_payoffs-payoffs)/self.settings.vol_bump)
                vegas.append(vega)
                vega_errors.append(error)
            vegas = np.array(vegas).T
            if not np.isfinite(deltas).all() or not np.isfinite(vegas).all():
                raise NIGFailure('nonfinite_greeks')
            if delta_se.max() > self.settings.delta_se_limit or np.max(vega_errors) > self.settings.vega_se_limit:
                raise NIGFailure('noisy_greeks')
            # Use NIG Greeks only after both volatility bumps pass validation.
            for i, name in enumerate(('put', 'call')):
                legs[name]['deltas'], legs[name]['vegas'] = deltas[i], vegas[i]
            self.previous = x
            values, _ = mean_and_se(payoffs)
            record.update(model='NIG', reason='accepted', rmse_spreads=rmse,
                          delta_se=float(delta_se.max()), vega_se=float(np.max(vega_errors)),
                          nig_value=float(values.sum()), **{f'x{i}': float(v) for i, v in enumerate(x)})
        except (NIGFailure, FloatingPointError, OverflowError) as exc:
            record['reason'] = str(exc)
        self.records.append(record)
        if len(self.records) % 25 == 0:
            print(f'{today.date()}: {len(self.records)} sessions, '
                  f'{sum(r["model"] == "NIG" for r in self.records)} using NIG', flush=True)
        return legs
