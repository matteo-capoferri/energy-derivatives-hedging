"""Size listed options against joint futures and implied-volatility scenarios."""
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from backtest.hedge import rebalance_future
from backtest.lifecycle import UnsupportedSettlement
from models.black76 import black_76
from models.extract_smile import smile_nodes
from preprocessing.build_calendar import build_calendar
from preprocessing.read_fixings import read_fixings
from pricing.make_collar_pricer_mm import make_collar_pricer_mm


class ScenarioFailure(ValueError):
    pass


@dataclass(frozen=True)
class Settings:
    window: int = 60
    min_observations: int = 20
    correlation_shrinkage: float = .1
    max_deviation: float = .25
    penalty: float = 1.

    def __post_init__(self):
        if not 2 <= self.min_observations <= self.window:
            raise ValueError('Invalid history window')
        if not 0 < self.correlation_shrinkage <= 1 or not 0 < self.max_deviation < 1:
            raise ValueError('Invalid shrinkage or quantity bound')
        if not np.isfinite(self.penalty) or self.penalty <= 0:
            raise ValueError('Penalty must be positive and finite')


def gaussian_grid(covariance):
    """Return 81 weighted Gauss-Hermite nodes for the four risk factors."""
    grid = np.array(list(product(range(3), repeat=4)))
    nodes = np.array([-np.sqrt(3.), 0., np.sqrt(3.)])
    weights = np.prod(np.array([1/6, 2/3, 1/6])[grid], axis=1)
    return nodes[grid] @ np.linalg.cholesky(covariance).T, weights


def market_scenarios(day, settings):
    """Estimate factor dependence through today and return shocks for the next ICE session."""
    today, contracts, spot, smiles = day['today'], day['contracts'], day['spot'], day['smiles']
    prices = spot['settlement'].unstack().reindex(columns=list(contracts)).loc[:today].tail(settings.window+1)
    atm = pd.DataFrame(index=prices.index, columns=contracts, dtype=float)
    for date in prices.index:
        for contract in contracts:
            smile = smiles.get(contract, {}).get(date)
            f = prices.at[date, contract]
            if smile is not None and smile['K'][0] <= f <= smile['K'][-1]:
                atm.at[date, contract] = np.interp(f, smile['K'], smile['IV'])
    if today not in atm.index or not np.isfinite(atm.loc[today]).all():
        raise ScenarioFailure('missing_current_atm')
    if np.any(prices.dropna().to_numpy() <= 0) or np.any(atm.dropna().to_numpy() <= 0):
        raise ScenarioFailure('nonpositive_market_inputs')
    changes = pd.concat([np.log(prices).diff(), np.log(atm).diff()], axis=1).dropna()
    if len(changes) < settings.min_observations:
        raise ScenarioFailure('insufficient_history')
    correlation, deviations = changes.corr().to_numpy(), changes.std().to_numpy()
    if not np.isfinite(correlation).all() or np.any(deviations <= 0):
        raise ScenarioFailure('unstable_covariance')
    correlation = (1-settings.correlation_shrinkage)*correlation + settings.correlation_shrinkage*np.eye(4)
    horizon = day['horizon']
    dt = (horizon-today).days/365
    # Current ATM IV scales the futures shocks. Historical IV changes scale the smile shocks.
    scale = np.r_[atm.loc[today].to_numpy()*np.sqrt(dt), deviations[2:]]
    covariance = correlation*np.outer(scale, scale)
    shocks, probabilities = gaussian_grid(covariance)
    multipliers = np.exp(shocks-np.diag(covariance)/2)
    forwards = prices.loc[today].to_numpy()
    return horizon, forwards, forwards*multipliers[:, :2], multipliers[:, 2:], probabilities


def collar_changes(day, horizon, forwards, scenario_forwards, vol_multipliers):
    """Revalue the collar under each scenario, including any fixing on the horizon."""
    today, contracts = day['today'], day['contracts']
    observed, remaining, _ = build_calendar(today, contracts, day['settings'].get('schedule'))
    known = read_fixings(observed, day['spot'])
    realized = remaining.loc[remaining.date <= horizon]
    future = remaining.loc[remaining.date > horizon]
    dates = pd.DatetimeIndex(future.date).insert(0, horizon)
    steps = (dates[1:]-dates[:-1]).days.to_numpy()/365
    args = dict(day['settings'], delta_convention="sticky-moneyness")
    # Keep today's known rate for discounting at the scenario horizon.
    payment = day['payment_date']
    if payment is not None and payment > today:
        args['DF'] = args.get('DF', 1.)**(max((payment-horizon).days, 0)/(payment-today).days)
    values = []
    for fs, vols in zip(scenario_forwards, vol_multipliers):
        observed_prices = np.r_[known, [fs[contracts.index(c)] for c in realized.future_ticker]]
        if future.empty:
            average = observed_prices.mean()
            value = args.get('DF', 1.)*(max(args['Kp']-average, 0)-max(average-args['Kc'], 0))
        else:
            markets = [(forwards[i], {'K': day['smiles'][c][today]['K'],
                       'IV': np.asarray(day['smiles'][c][today]['IV'])*vols[i]})
                       for i, c in enumerate(contracts)]
            price = make_collar_pricer_mm(observed_prices, future.future_ticker.eq(contracts[0]).to_numpy(),
                                          steps, *markets, args)
            value = price(*fs)
        values.append(value)
    return day['barrels']*(np.array(values)-day['value'])


def option_changes(option, day, horizon, forwards, scenario_forwards, vol_multipliers):
    contract, today = option.actual_underlying_ticker, day['today']
    if contract not in day['contracts']:
        raise ScenarioFailure('proxy_not_supported')
    i = day['contracts'].index(contract)
    rows = day['daily'].loc[(day['daily'].actual_underlying_ticker == contract)
                            & (day['daily'].expiration == option.expiration)]
    smile = smile_nodes(rows, time=(option.expiration-today).days/365, skip_invalid=True)
    if len(smile) < 2 or option.expiration <= horizon:
        raise ScenarioFailure('insufficient_option_smile_or_expiry')
    f, strike, kind = forwards[i], option.strike, option.option_type
    iv = np.interp(strike, smile.index, smile.values)
    base = black_76(f, strike, (option.expiration-today).days/365, iv, kind)
    shifted_iv = np.interp(strike*f/scenario_forwards[:, i], smile.index, smile.values)*vol_multipliers[:, i]
    values = np.array([black_76(fs[i], strike, (option.expiration-horizon).days/365, v, kind)
                       for fs, v in zip(scenario_forwards, shifted_iv)])
    # Use changes from the same model so a different starting mark adds no P&L.
    return day['lot_size']*(values-base)


def choose_quantities(base, lower, upper, pnl, costs, probabilities, marginal_risk, penalty):
    """Return integer lots minimizing scenario risk, execution cost and deviation from the Greek targets."""
    if not np.isfinite(pnl(base)).all() or not np.isfinite(costs(base)) or not np.isfinite(marginal_risk).all():
        raise ScenarioFailure('nonfinite_scenario_risk')
    scale = max(float(np.sqrt(probabilities @ pnl(base)**2)), float(costs(base)), 1.)

    def objective(q):
        risk = probabilities @ pnl(q)**2 + costs(q)**2
        anchor = penalty*np.sum(((q-base)*marginal_risk)**2)
        return (risk+anchor)/scale**2

    movable = upper > lower
    if not movable.any():
        return base.copy()

    def expand(z):
        q = base.copy()
        q[movable] = z
        return q

    fit = minimize(lambda z: objective(expand(z)), base[movable], method='SLSQP',
                   bounds=list(zip(lower[movable], upper[movable])),
                   options={'maxiter': 100, 'ftol': 1e-9})
    if not fit.success or not np.isfinite(fit.x).all():
        raise ScenarioFailure('optimizer_failed')
    continuous = expand(fit.x)
    candidates = [base]
    for candidate in product(*[sorted({np.floor(q), np.ceil(q)}) for q in continuous]):
        q = np.array(candidate)
        if np.all(q >= lower) and np.all(q <= upper):
            candidates.append(q)
    # Preserve the Greek-based target as a candidate after rounding to whole lots.
    return min(candidates, key=objective).copy()


class ScenarioHedge:
    def __init__(self, dates, settings=Settings()):
        self.settings, self.records = settings, []
        self.next_session = dict(zip(dates, dates[1:]))

    def __call__(self, **day):
        """Return executable target overrides by hedge leg, or an empty mapping on fallback."""
        record = dict(date=day['today'], reason='settled')
        targets = {}
        if build_calendar(day['today'], day['contracts'], day['settings'].get('schedule'))[1].empty:
            self.records.append(record)
            return targets
        try:
            day['horizon'] = self.next_session[day['today']]
            targets, details = self.size(day)
            record.update(reason='scenarios', **details)
        except (ScenarioFailure, UnsupportedSettlement, FloatingPointError, np.linalg.LinAlgError) as exc:
            record['reason'] = str(exc)
        self.records.append(record)
        if len(self.records) % 50 == 0:
            print(f'{day["today"].date()}: {len(self.records)} sessions, '
                  f'{sum(r["reason"] == "scenarios" for r in self.records)} using scenarios', flush=True)
        return targets

    def size(self, day):
        horizon, forwards, scenarios, vol_shifts, probabilities = market_scenarios(day, self.settings)
        collar = collar_changes(day, horizon, forwards, scenarios, vol_shifts)
        names, base, previous, lower, upper, spreads, moves, deltas = [], [], [], [], [], [], [], []
        closing_cost = 0.
        mutable = []
        for name, option in day['chosen'].items():
            old, position = day['held'][name], day['quantity'][name]
            ticker = None if option is None else option.option_ticker
            blocked = False
            if old is not None and old != ticker:
                mark = day['marks'][old]
                closed, _ = rebalance_future(position, 0, mark.option_bid, mark.option_ask,
                                              mark.settlement_price, day['lot_size'])
                blocked = mark.quote_date != day['today'] or closed != 0
                if not blocked:
                    if not np.isfinite([mark.option_bid, mark.option_ask]).all():
                        raise ScenarioFailure('missing_closing_spread')
                    closing_cost += abs(position)*day['lot_size']*(mark.option_ask-mark.option_bid)/2
                    position = 0
            active = not blocked and option is not None and option.date == day['today']
            if not active:
                if not position:
                    continue
                option = day['marks'][old]
            expected_contract = day['contracts'][int(name.startswith('may_'))]
            if option.actual_underlying_ticker != expected_contract:
                raise ScenarioFailure('proxy_not_supported')
            _, greek = day['live_mark'](option)
            if active and (not np.isfinite([option.option_bid, option.option_ask, greek[1]]).all()
                           or option.option_bid < 0 or option.option_ask < option.option_bid or greek[1] <= 0):
                raise ScenarioFailure('non_executable_candidate')
            exposure = day['barrels'] * day['target_vegas'][name] * day['option_betas'][name]
            q = round(-exposure / (day['lot_size'] * greek[1])) if active else position
            band = self.settings.max_deviation*abs(q) if active else 0.
            names.append(name)
            base.append(q)
            previous.append(position)
            lower.append(np.ceil(q-band))
            upper.append(np.floor(q+band))
            mutable.append(active)
            spreads.append(day['lot_size']*(option.option_ask-option.option_bid)/2 if active else 0.)
            moves.append(option_changes(option, day, horizon, forwards, scenarios, vol_shifts))
            delta = np.zeros(2)
            delta[day['contracts'].index(option.actual_underlying_ticker)] = greek[0]
            deltas.append(delta)
        if not names:
            raise ScenarioFailure('no_options')
        base, previous, lower, upper = map(lambda x: np.array(x, float), (base, previous, lower, upper))
        moves, deltas = np.column_stack(moves), np.array(deltas)
        future_moves = (scenarios-forwards)*day['lot_size']
        future_quotes = day['spot'].loc[[(day['today'], c) for c in day['contracts']]]
        if not np.isfinite(future_quotes[['bid', 'ask']]).all().all() or (future_quotes.ask < future_quotes.bid).any():
            raise ScenarioFailure('missing_future_spread')
        future_spreads = (future_quotes.ask-future_quotes.bid).to_numpy()*day['lot_size']/2
        old_futures = np.array([day['futures'][c] for c in day['contracts']])

        # The Normal reference resets only the second future.
        hedged_deltas = deltas.copy()
        hedged_deltas[:, 0] = 0

        def futures(q):
            return np.array([0., -day['barrels'] * day['deltas'][1] / day['lot_size']]) - q @ hedged_deltas

        def pnl(q):
            return collar + moves @ q + future_moves @ futures(q)

        def costs(q):
            return closing_cost + np.abs(q-previous) @ spreads + np.abs(futures(q)-old_futures) @ future_spreads

        risk_columns = moves - future_moves @ hedged_deltas.T
        marginal_risk = np.sqrt(probabilities @ risk_columns**2)
        selected = choose_quantities(base, lower, upper, pnl, costs, probabilities, marginal_risk, self.settings.penalty)
        targets = {name: int(q) for name, q, active in zip(names, selected, mutable) if active}
        return targets, dict(changed=int(np.count_nonzero(selected != base)),
                             **{f'{name}_quantity': int(q) for name, q in zip(names, selected)})
