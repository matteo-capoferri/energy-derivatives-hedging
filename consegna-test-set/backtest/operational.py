"""Daily PCHIP hedge replay with market execution and explicit clearing."""
from functools import partial

import numpy as np
import pandas as pd
from config import OPTION_MIN_DAYS, OPTION_STRIKE_BAND

from .backtesting import prepare_day, select_option, nearest_option, evaluate_option, check_accounting
from .option_marks import mark_option, mark_diagnostics
from .hedge import rebalance_future, target_futures
from models.estimate_iv_beta import estimate_iv_beta
from models.estimate_delta_beta import estimate_delta_beta
from sensitivities.collar_leg_sensitivities import collar_leg_sensitivities

from .lifecycle import UnsupportedSettlement, future_market, option_delivery
from .option_liquidity import limit_option_increase, quote_availability, rank_liquid_options, reduction_target


OPTION_LEGS = ("put", "call", "may_put", "may_call")


def run_pchip(dates, arguments, spot, smiles, quotes, *, sofr=None, payment_date=None,
              barrels=1_000_000, lot_size=1_000, marking_quotes=None,
              calibration_quotes=None, final_futures=None,
              event_cash_index=None, last_trade_dates=None,
              liquidate=True, liquidity_aware=False, audit_marks=False, weekly_front_hedge=False,
              weekly_futures_hedge=False, weekly_delta_multiple=None, exit_exception=True,
              collar_risk=None, option_sizer=None, entry_sessions=1, extra_rebalance_sessions=None):
    """Replay the collar hedge one ICE session at a time.

    Inputs: ordered session dates; collar settings (strikes, contracts and
    fixing schedule); futures settlements, smiles and eligible option quotes.
    The raw quote and calibration tables can be supplied separately. Optional
    SOFR and clearing inputs determine cash accrual and futures settlement.
    Positions are sized in lots. The liquidity and audit flags enable the
    corresponding order rules and mark diagnostics. The optional weekly
    front hedge rebalances on the first replay session of each week. The
    weekly futures hedge covers both contracts on that schedule and can
    also rebalance at a multiple of the past mean pre-trade delta norm.
    The exit exception permits reductions on observed quotes outside the
    entry filters. The optional research callbacks supply alternative collar
    Greeks or adjust the option targets before orders are submitted.
    An entry schedule defers the first option orders and leaves subsequent
    target changes in force. Extra futures dates can be taken from a reference replay.

    Returns a DataFrame indexed by session with targets, executed holdings,
    clearing events, cash flows, daily hedge P&L and reconciliation errors.
    Each session marks inherited positions before executing new orders.
    """
    final_futures = final_futures or {}
    last_trade_dates = dict(last_trade_dates or {})
    for ticker, row in final_futures.items():
        if ticker in last_trade_dates and last_trade_dates[ticker] != row.last_trade_date:
            raise ValueError(f"{ticker}: supplied last trade date conflicts with ICE calendar")
        last_trade_dates[ticker] = row.last_trade_date
    dates = pd.DatetimeIndex(dates)
    if dates.empty or dates.hasnans or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("Dates must be valid, unique and chronological")
    if not isinstance(entry_sessions, int) or entry_sessions < 1:
        raise ValueError("The option entry schedule requires a positive integer number of sessions")
    if sofr is not None and (not sofr.index.equals(dates) or payment_date is None or payment_date < dates[-1]):
        raise ValueError("Funding dates and payment date must cover the backtest")
    contracts = arguments["contracts"]
    front, second = contracts
    front_expiry = last_trade_dates.get(front)
    if weekly_front_hedge and weekly_futures_hedge:
        raise ValueError("Choose one weekly futures policy")
    if weekly_delta_multiple is not None and (
            not weekly_futures_hedge or not np.isfinite(weekly_delta_multiple) or weekly_delta_multiple <= 0):
        raise ValueError("A positive delta multiple requires the weekly futures hedge")
    if extra_rebalance_sessions is not None and not weekly_futures_hedge:
        raise ValueError("Reference extra dates require the weekly futures hedge")
    collar_risk = collar_leg_sensitivities if collar_risk is None else collar_risk
    weekly_sessions = (set(dates[~dates.to_period("W-SUN").duplicated()])
                       if weekly_front_hedge or weekly_futures_hedge else set())
    prior_delta_sum, prior_delta_count = 0., 0
    names = OPTION_LEGS
    chosen = dict.fromkeys(names)
    held = dict.fromkeys(names)
    quantity = dict.fromkeys(names, 0)
    futures = dict.fromkeys(contracts, 0)
    last_prices, last_weights = {}, {}
    calibration_quotes = quotes if calibration_quotes is None else calibration_quotes
    marking_quotes = quotes if marking_quotes is None else marking_quotes
    availability = quote_availability(quotes, dates) if liquidity_aware else None
    histories = {ticker: rows.sort_values("date")
                 for ticker, rows in marking_quotes.groupby("option_ticker")}
    raw_by_day = {d: g for d, g in marking_quotes.groupby('date', sort=False)}
    empty = marking_quotes.iloc[:0]
    cash, previous_value = 0., 0.
    prior_wanted = dict.fromkeys(names)
    opening_targets = {}
    records = []

    for session, today in enumerate(dates, 1):
        # 1. Today's market and yesterday's positions.
        daily, settings, growth = prepare_day(today, arguments, spot, quotes, sofr, payment_date)
        daily_calibration = calibration_quotes.loc[calibration_quotes.date == today]
        daily_market = raw_by_day.get(today, empty)
        old_held, old_qty, old_futures = held.copy(), quantity.copy(), futures.copy()
        old_cash = cash
        report = {}
        terminal = liquidate and today == dates[-1]
        staging = entry_sessions > 1 and session <= entry_sessions and not terminal
        if entry_sessions > 1:
            report["entry_step"] = session if staging else 0
        liquidity = availability.loc[today] if liquidity_aware else None
        rank_candidates = (partial(rank_liquid_options, availability=liquidity)
                           if liquidity_aware else nearest_option)
        today_events = []
        future_vm = 0.
        option_vm = 0.
        event_interest = 0.
        closing_futures = {}

        # 2. Signed put/call Greeks; their sum is the original collar.
        legs = collar_risk(today, settings, spot, smiles)
        report["collar_smile_lookups"] = sum(
            leg.get(field) is not None for leg in legs.values() for field in ("strike", "strike_may"))
        report["collar_smile_outside_range"] = sum(
            leg.get(field + "_outside_smile", False) for leg in legs.values() for field in ("strike", "strike_may"))
        report["collar_smile_prior_date"] = sum(
            leg.get(field + "_previous_smile", False) for leg in legs.values() for field in ("strike", "strike_may"))
        report["collar_put_per_barrel"] = legs["put"]["value"]
        report["collar_short_call_per_barrel"] = legs["call"]["value"]
        value = legs["put"]["value"] + legs["call"]["value"]
        deltas = legs["put"]["deltas"] + legs["call"]["deltas"]
        vegas = legs["put"]["vegas"] + legs["call"]["vegas"]
        target_vegas = {"put": legs["put"]["vegas"][0], "call": legs["call"]["vegas"][0],
                        "may_put": legs["put"]["vegas"][1], "may_call": legs["call"]["vegas"][1]}
        option_betas = dict.fromkeys(names, 1.)

        # 3. The front future uses options on the same underlying.
        for name, kind in (("put", "Put"), ("call", "Call")):
            target = legs[name]["strike"]
            report[f"target_{name}_strike"] = target
            previous = chosen[name]
            chosen[name] = None
            if target is None:
                continue
            if (previous is not None and (previous.expiration-today).days >= OPTION_MIN_DAYS
                    and 1 - OPTION_STRIKE_BAND <= previous.strike/target <= 1 + OPTION_STRIKE_BAND):
                current = daily.loc[daily.option_ticker == previous.option_ticker]
                chosen[name] = previous if current.empty else current.iloc[0]
                continue
            candidates = daily.loc[(daily.actual_underlying_ticker == front)
                & (daily.option_type == kind) & ((daily.expiration-today).dt.days >= OPTION_MIN_DAYS)
                & (daily.strike/target).between(1 - OPTION_STRIKE_BAND, 1 + OPTION_STRIKE_BAND)].copy()
            if not candidates.empty:
                chosen[name] = rank_candidates(candidates, target)

        # The second future can use options on another underlying with supported betas.
        for leg, kind in (("put", "Put"), ("call", "Call")):
            name = "may_" + leg
            target = legs[leg].get("strike_may")
            report[f"target_{name}_strike"] = target
            if target is None:
                chosen[name] = None
                continue
            excluded = []
            while True:
                option = select_option(today, second, quotes, chosen[name], excluded,
                                       option_type=kind,
                                       target_moneyness=target / spot.at[(today, second), "settlement"],
                                       rank_candidates=rank_candidates)
                if option is None:
                    break
                underlying = option.actual_underlying_ticker
                beta, _ = estimate_iv_beta(today, second, underlying, calibration_quotes)
                weights = estimate_delta_beta(today, underlying, contracts, spot, marking_quotes)
                if beta is not None and weights is not None:
                    option_betas[name] = beta
                    last_weights[underlying] = weights
                    break
                excluded.append(underlying)
            chosen[name] = option

        marks, greek_quotes, greeks = {}, {}, {}

        def live_mark(metadata):
            ticker = metadata.option_ticker
            if ticker in marks:
                return marks[ticker], greeks.get(ticker, (np.nan, np.nan))
            try:
                mark, greek = mark_option(today, metadata, daily_calibration, daily_market, spot)
                marks[ticker] = mark
                greek_quotes[ticker] = greek
                greeks[ticker] = evaluate_option(today, greek, spot, marking_quotes)
            except (ValueError, KeyError, ArithmeticError):
                # An observed settlement can still support marking when Greeks are unavailable.
                row = daily_market.loc[daily_market.option_ticker.eq(ticker)].drop_duplicates()
                if ticker not in marks:
                    if len(row) != 1 or not 0 <= row.iloc[0].settlement_price < np.inf:
                        raise UnsupportedSettlement(f"{ticker} on {today}: missing supported option mark")
                    row = row.iloc[0]
                    marks[ticker] = metadata.copy()
                    marks[ticker][["date", "quote_date", "settlement_price", "option_bid", "option_ask",
                                   "mark_source", "iv_date", "iv_extrapolated"]] = [
                        today, today, row.settlement_price, row.option_bid, row.option_ask,
                        "settlement", pd.NaT, False]
            return marks[ticker], greeks.get(ticker, (np.nan, np.nan))

        # 4. Settle inherited positions before trading, using the cash index only when published.
        future_markets = {}

        def market(ticker):
            if ticker not in future_markets:
                future_markets[ticker] = future_market(today, ticker, spot, daily_market)
            return future_markets[ticker]

        for ticker, qty in old_futures.items():
            if not qty:
                continue
            final = final_futures.get(ticker)
            if final is not None and today >= final.publication_date:
                future_vm += qty * lot_size * (final.cash_index - last_prices[ticker])
                futures[ticker] = 0
                today_events.append((ticker, "final_cash_index", qty))
            elif ticker not in last_trade_dates or today <= last_trade_dates[ticker]:
                future_vm += qty * lot_size * (market(ticker)[0] - last_prices[ticker])
            elif final is None:
                raise UnsupportedSettlement(f"{ticker}: open after last trade; supply the ICE cash index")

        delivery_positions = {}
        for name, ticker in old_held.items():
            if ticker is None:
                continue
            history = histories[ticker]
            metadata = history.loc[history.date.le(today)].iloc[-1]
            if metadata.expiration > today:
                mark, _ = live_mark(metadata)
                option_vm += old_qty[name] * lot_size * (mark.settlement_price - last_prices[ticker])
                continue
            event = option_delivery(metadata, old_qty[name], spot, raw_by_day.get(metadata.expiration, empty))
            final_vm = old_qty[name] * lot_size * (event.final_option - last_prices[ticker])
            option_vm += final_vm
            if event.date < today and sofr is not None and final_vm:
                if event_cash_index is None or event.date not in event_cash_index.index:
                    raise UnsupportedSettlement(f"Missing SOFR cash index on {event.date} for skipped expiry")
                event_interest += final_vm * (event_cash_index.at[today] / event_cash_index.at[event.date] - 1.)
            report[f"{name}_expiry"] = event.action
            report[f"{name}_expiry_ticker"] = ticker
            report[f"{name}_expiry_date"] = event.date
            report[f"{name}_expiry_lots"] = event.futures
            report[f"{name}_expiry_future"] = event.ticker
            report[f"{name}_expiry_mark"] = event.final_option
            report[f"{name}_expiry_published"] = event.published_option
            held[name], quantity[name] = None, 0
            if event.futures:
                today_events.append((event.ticker, event.action, event.futures))
                if event.date == today:
                    # Historical EOD quotes precede the expiry exercise deadline.
                    delivery_positions[event.ticker] = delivery_positions.get(event.ticker, 0) + event.futures
                    closing_futures[event.ticker] = event.future_basis
                else:
                    final = final_futures.get(event.ticker)
                    if final is not None and today >= final.publication_date:
                        future_vm += event.futures * lot_size * (final.cash_index - event.future_basis)
                        today_events.append((event.ticker, "final_cash_index", event.futures))
                    else:
                        basis = market(event.ticker)[0] if final is None or today <= final.last_trade_date else (
                            future_market(final.last_trade_date, event.ticker, spot,
                                          raw_by_day.get(final.last_trade_date, empty))[0])
                        future_vm += event.futures * lot_size * (basis - event.future_basis)
                        futures[event.ticker] = futures.get(event.ticker, 0) + event.futures
                        closing_futures[event.ticker] = basis

        # 5. Trade options at the observed bid/ask and retain any unfilled inventory.
        desired, rejected = {}, {}
        option_cost, option_turnover = 0., 0

        def trade_option(ticker, before, target):
            """Return the filled lot position and record its cost and turnover."""
            nonlocal option_cost, option_turnover
            mark = marks[ticker]
            out, cost = rebalance_future(before, target, mark.option_bid, mark.option_ask,
                                          mark.settlement_price, lot_size)
            option_cost += cost
            option_turnover += abs(out - before)
            return out

        sized_targets = {}
        if option_sizer is not None and not terminal:
            sized_targets = option_sizer(
                today=today, contracts=contracts, spot=spot, smiles=smiles, settings=settings,
                payment_date=payment_date, barrels=barrels, lot_size=lot_size,
                value=value, deltas=deltas, target_vegas=target_vegas, option_betas=option_betas,
                daily=daily_calibration, chosen=chosen, held=held, quantity=quantity,
                marks=marks, live_mark=live_mark, futures=futures,
            )

        for name in names:
            if liquidity_aware:
                report[f"{name}_raw_reduction_lots"] = 0
                report[f"{name}_liquidity_limited_lots"] = 0
            option = chosen[name]
            ticker = None if option is None else option.option_ticker
            if option is not None and option.expiration <= today:
                ticker, option = None, None
            report[f"selected_{name}_ticker"] = ticker
            wanted = 0 if ticker is None else None
            status = "no_candidate" if option is None else "rebalanced"
            if option is not None:
                try:
                    _, (_, vega) = live_mark(option)
                    exposure = barrels * target_vegas[name] * option_betas[name]
                    if exposure == 0:
                        wanted = 0
                    elif 0 < vega < np.inf:
                        wanted = round(-exposure / (lot_size * vega))
                    if name in sized_targets:
                        wanted = sized_targets[name]
                except UnsupportedSettlement:
                    pass
            if staging:
                if session == 1 and ticker is not None and wanted:
                    opening_targets[name] = (ticker, wanted)
                if name in opening_targets:
                    opening_ticker, opening_lots = opening_targets[name]
                    if ticker != opening_ticker or (wanted is not None and wanted * opening_lots <= 0):
                        del opening_targets[name]
                    elif wanted is not None:
                        # Defer the opening order while keeping the current target's direction and limit.
                        deferred = opening_lots - int(opening_lots * session / entry_sessions)
                        report[f"{name}_entry_full_lots"] = opening_lots
                        report[f"{name}_entry_live_target_lots"] = wanted
                        wanted = int(np.clip(wanted - deferred, min(0, wanted), max(0, wanted)))
            desired[name] = (ticker, wanted)
            if held[name] is not None and held[name] != ticker:
                closing = marks[held[name]]
                if closing.quote_date == today:
                    quantity[name] = trade_option(held[name], quantity[name], 0)
                if quantity[name]:
                    rejected[name] = "missing_closing_quote"
                    continue
                held[name] = None
            if ticker is None:
                if not terminal and prior_wanted[name] is not None and target_vegas[name] != 0:
                    rejected[name] = "no_roll_candidate"
                continue
            if wanted is None:
                rejected[name] = "unavailable_target_risk"
                continue
            before = quantity[name]
            if option.date < today:
                if liquidity_aware and exit_exception and held[name] == ticker and marks[ticker].quote_date == today:
                    # The stale selection may identify the holding. Only today's raw side can trade it.
                    reduce_to = reduction_target(before, wanted)
                    price = marks[ticker].option_bid if before > 0 else marks[ticker].option_ask
                    if reduce_to != before and np.isfinite(price) and price > 0:
                        quantity[name] = trade_option(ticker, before, reduce_to)
                        report[f"{name}_raw_reduction_lots"] = abs(before - quantity[name])
                        if not quantity[name]:
                            held[name] = None
                if quantity[name] == wanted and quantity[name] != before:
                    report[f"{name}_status"] = "reduced_on_raw_quote"
                else:
                    rejected[name] = "stale_quote"
                continue
            trade_target = wanted
            if liquidity_aware:
                trade_target = limit_option_increase(before, wanted, liquidity.at[ticker])
                report[f"{name}_liquidity_limited_lots"] = abs(wanted - trade_target)
            quantity[name] = trade_option(ticker, before, trade_target)
            held[name] = ticker if quantity[name] else None
            if quantity[name] != trade_target:
                rejected[name] = "missing_execution_side"
            elif trade_target != wanted:
                status = "liquidity_limited"
            if wanted:
                prior_wanted[name] = ticker
            report[f"{name}_status"] = status

        # Record missing rolls and a supported theoretical target for the ledger.
        for name in names:
            if f"{name}_expiry" in report and held[name] is None and not terminal and target_vegas[name] != 0:
                rejected.setdefault(name, "expired_without_replacement")
            # A missing row is not a new order. Rebuild a theoretical target
            # only if the formerly selected instrument still has supported IV.
            if name in rejected and desired[name][0] is None and prior_wanted[name] in histories:
                old_ticker = prior_wanted[name]
                hist = histories[old_ticker]
                reference = hist.loc[hist.date.le(today)].iloc[-1]
                if reference.expiration > today:
                    try:
                        _, (_, vega) = live_mark(reference)
                        beta, _ = estimate_iv_beta(today, contracts[name.startswith("may_")],
                                                  reference.actual_underlying_ticker, calibration_quotes)
                        if 0 < vega < np.inf and beta is not None:
                            desired[name] = (old_ticker, round(-barrels * target_vegas[name]
                                                              * beta / (lot_size * vega)))
                    except UnsupportedSettlement:
                        pass
        # 6. Measure residual deltas from the options actually held after fills.
        option_delta = np.zeros(2)
        delta_supported = True
        for name, ticker in held.items():
            if ticker is None:
                continue
            underlying = marks[ticker].actual_underlying_ticker
            weights = estimate_delta_beta(today, underlying, contracts, spot, marking_quotes)
            if weights is None:
                weights = last_weights.get(underlying)
            else:
                last_weights[underlying] = weights
            if weights is None or ticker not in greeks or not np.isfinite(greeks[ticker][0]):
                delta_supported = False
                continue
            option_delta += quantity[name] * lot_size * greeks[ticker][0] * np.asarray(weights)
        delta_before_futures = barrels * deltas + option_delta
        net_delta_before_trade = delta_before_futures + lot_size * np.array([futures[front], futures[second]])
        delta_norm = float(np.hypot(*net_delta_before_trade)) if delta_supported else np.nan
        delta_threshold = np.nan
        rebalance_reason = "none"
        if weekly_futures_hedge:
            if extra_rebalance_sessions is None and weekly_delta_multiple is not None and prior_delta_count:
                delta_threshold = weekly_delta_multiple * prior_delta_sum / prior_delta_count
            extra_session = (delta_norm > delta_threshold if extra_rebalance_sessions is None
                             else today in extra_rebalance_sessions)
            if terminal:
                rebalance_reason = "liquidation"
            elif delta_supported:
                if today in weekly_sessions:
                    rebalance_reason = "weekly"
                elif extra_session:
                    rebalance_reason = "extra"
            # Use past sessions only when deciding whether today's residual is unusual.
            if delta_supported:
                prior_delta_sum += delta_norm
                prior_delta_count += 1
            future_targets = {}
            for ticker, delta in zip(contracts, delta_before_futures):
                expiry = last_trade_dates.get(ticker)
                target = futures[ticker]
                if terminal or (expiry is not None and today >= expiry):
                    target = 0
                elif rebalance_reason in ("weekly", "extra"):
                    target = target_futures(delta, 1, lot_size)
                future_targets[ticker] = target
        else:
            target_front = 0
            if weekly_front_hedge and not terminal and (front_expiry is None or today < front_expiry):
                target_front = futures[front]
                if today in weekly_sessions and delta_supported:
                    target_front = target_futures(delta_before_futures[0], 1, lot_size)
            target_second = 0
            if not terminal:
                target_second = (target_futures(delta_before_futures[1], 1, lot_size)
                                 if delta_supported else old_futures[second])
            future_targets = {front: target_front, second: target_second}

        future_cost, future_turnover = 0., 0
        front_cost, front_turnover, second_turnover = 0., 0, 0
        # Other futures can only enter inventory through option exercise and only trade to zero.
        for ticker in sorted(futures.keys() | future_targets.keys()):
            prior = futures.get(ticker, 0)
            target = future_targets.get(ticker, 0)
            if (ticker in last_trade_dates and today > last_trade_dates[ticker]) or prior == target:
                continue
            price, bid, ask = market(ticker)
            futures[ticker], cost = rebalance_future(prior, target, bid, ask, price, lot_size)
            future_cost += cost
            turnover = abs(futures[ticker] - prior)
            future_turnover += turnover
            if ticker == front:
                front_cost, front_turnover = cost, turnover
            elif ticker == second:
                second_turnover = turnover
        for ticker, q in delivery_positions.items():
            futures[ticker] = futures.get(ticker, 0) + q

        # 7. Book the day's cash flows, marks and order outcomes.
        interest = old_cash*(growth-1) + event_interest
        collar_pnl = barrels*(value-previous_value)
        cash += future_vm+option_vm+option_cost+future_cost+interest
        for name in names:
            ticker = held[name]
            report[f"held_{name}_ticker"] = ticker
            report[f"held_{name}_quantity"] = quantity[name]
            report[f"held_{name}_mark_source"] = marks[ticker].mark_source if ticker is not None else None
            if audit_marks and ticker is not None and marks[ticker].mark_source == "model":
                mark = marks[ticker]
                future = greek_quotes[ticker].underlying_settlement
                is_call = mark.option_type == "Call"
                report[f"{name}_model_price"] = mark.settlement_price
                report[f"{name}_model_intrinsic"] = max(0., future - mark.strike if is_call else mark.strike - future)
                report[f"{name}_model_upper"] = future if is_call else mark.strike
                report[f"{name}_model_extrapolated"] = bool(mark.iv_extrapolated)
            report[f"target_{name}_ticker"], report[f"target_{name}_quantity"] = desired[name]
            report[f"{name}_status"] = rejected.get(name, report.get(f"{name}_status", "no_candidate"))
            report[f"{name}_unfilled_lots"] = (None if desired[name][1] is None else
                 desired[name][1] - (quantity[name] if ticker == desired[name][0] else 0))
            report[f"{name}_target_vega"] = target_vegas[name]
        report.update(mark_diagnostics(marks, {n: t for n, t in old_held.items() if t in marks}, held))
        if not np.isfinite([value, cash, collar_pnl, future_vm, option_vm, future_cost,
                            option_cost, interest, *deltas, *vegas]).all():
            raise ValueError(f"{today.date()}: non-finite value, greeks or cash flow")
        carrying = {ticker: qty for ticker, qty in sorted(futures.items()) if qty}
        records.append(dict(date=today, **report, collar_value_per_barrel=value,
            collar_value_usd=barrels*value, front=futures[front],
            second=futures[second], collar_pnl=collar_pnl,
            futures_pnl=future_vm, options_pnl=option_vm, execution_pnl=future_cost,
            option_execution_pnl=option_cost, interest_pnl=interest, cash=cash,
            hedged_pnl=collar_pnl+cash-old_cash, portfolio_value=barrels*value+cash,
            option_turnover=option_turnover, futures_turnover=future_turnover,
            futures_positions=str(carrying), open_options=sum(t is not None for t in held.values()),
            clearing_events=str(today_events), future_orders_blocked=sum(
                futures.get(c, 0)-delivery_positions.get(c, 0) != future_targets[c] for c in contracts),
            target_front=future_targets[front], target_second=future_targets[second],
            delta_front=float(deltas[0]), delta_second=float(deltas[1]),
            delta_front_before_futures_bbl=float(delta_before_futures[0]) if delta_supported else np.nan,
            delta_front_after_futures_bbl=(float(delta_before_futures[0] + futures[front] * lot_size)
                                          if delta_supported else np.nan),
            delta_second_before_futures_bbl=float(delta_before_futures[1]) if delta_supported else np.nan,
            delta_second_after_futures_bbl=(float(delta_before_futures[1] + futures[second] * lot_size)
                                           if delta_supported else np.nan),
            futures_rebalance_reason=rebalance_reason, delta_norm_before_trade_bbl=delta_norm,
            extra_hedge_threshold_bbl=delta_threshold, second_futures_turnover=second_turnover,
            front_futures_turnover=front_turnover, front_futures_execution_pnl=front_cost,
            vega_front=float(vegas[0]), vega_second=float(vegas[1]), rho=settings["correlation"],
            discount_factor=settings.get("DF", 1.0)))
        for ticker in carrying:
            final = final_futures.get(ticker)
            pending = final is not None and today > final.last_trade_date
            if ticker not in closing_futures:
                closing_futures[ticker] = last_prices[ticker] if pending else market(ticker)[0]
        last_prices = closing_futures
        last_prices.update({ticker: marks[ticker].settlement_price for ticker in held.values() if ticker is not None})
        previous_value = value

    result = pd.DataFrame(records).set_index("date")
    result["accounting_error"] = check_accounting(result)
    return result
