"""Summarize a replay and run the requested report comparisons."""

from dataclasses import asdict

import numpy as np
import pandas as pd

from backtest.option_liquidity import QUOTE_LOOKBACK
from reporting.mark_audit import audit_option_marks
from reporting.pricing_comparisons import common_flat_pnl, pricing_audit
from reporting.score import scores
from reporting.smile_audit import audit_smiles


SOURCE_COMMIT = "c23884c502d7ee558b8b136a13aad366b7d1ec15"


def summarize(configuration, config, settings, daily, liquidity_aware, *, mark_audit=None, smile_audit=None):
    """Return scores, inventory, mark coverage and optional audits from the daily ledger."""
    first, last = daily.iloc[0], daily.iloc[-1]
    schedule = settings["schedule"]
    roll_date = schedule.loc[schedule.future_ticker.eq(config.contracts[1]), "date"].iloc[0]
    report = dict(
        configuration=configuration, mode="normal", commit=SOURCE_COMMIT,
        Kp=settings["Kp"], Kc=settings["Kc"], roll=schedule.future_ticker.value_counts().to_dict(),
        roll_date=str(roll_date.date()),
        first=str(daily.index[0].date()), last=str(daily.index[-1].date()),
        notional=config.notional, lot=config.lot_size,
        costs=float(-daily.execution_pnl.sum() - daily.option_execution_pnl.sum()),
        expiry_sessions=int(daily.clearing_events.ne("[]").sum()),
        terminal_positions=last.futures_positions, model_marks=int(daily.model_option_marks.sum()),
        modeled_sessions=int(daily.model_option_marks.gt(0).sum()),
        overlapping_strikes=bool(settings["Kp"] > settings["Kc"]),
        terminal_open_options=int(last.open_options),
        fully_closed=bool(last.futures_positions == "{}" and not last.open_options),
        max_accounting_error=float(daily.accounting_error.abs().max()), **scores(daily.hedged_pnl),
    )
    report["inception_prices_per_barrel"] = dict(long_put=float(first.collar_put_per_barrel),
                                                 short_call=float(first.collar_short_call_per_barrel),
                                                 net=float(first.collar_value_per_barrel))
    report["collar_smile"] = dict(
        tail_rule=settings["smile_extrapolation"], lookups=int(daily.collar_smile_lookups.sum()),
        outside_range=int(daily.collar_smile_outside_range.sum()),
        previous_smile=int(daily.collar_smile_prior_date.sum()), edge_validation=smile_audit,
    )
    report["option_mark_coverage"] = dict(observed=int(daily.market_option_marks.sum()),
                                         model_outside_peer_range=int(daily.model_option_marks_outside_range.sum()))
    if mark_audit is not None:
        report["mark_audit"] = mark_audit
    if settings.get("pricing_method") == "monte-carlo":
        report["pricing"] = dict(method="monte-carlo", paths=settings["mc_paths"], seed=settings["mc_seed"])
    if liquidity_aware:
        trades = daily.filter(regex="_raw_reduction_lots$")
        lots = trades.sum(axis=1)
        limits = daily.filter(regex="_liquidity_limited_lots$").sum(axis=1)
        report["liquidity_aware"] = dict(lookback_sessions=QUOTE_LOOKBACK,
                                         raw_reduction_trades=int(trades.gt(0).to_numpy().sum()),
                                         raw_reduction_sessions=int(lots.gt(0).sum()),
                                         raw_reduction_lots=int(lots.sum()),
                                         size_limited_sessions=int(limits.gt(0).sum()))
    return report


def futures_summary(daily, policy, threshold_multiple):
    """Return post-trade delta and filled futures orders by rebalance type."""
    residual = np.hypot(daily.delta_front_after_futures_bbl, daily.delta_second_after_futures_bbl)
    report = dict(policy=policy, threshold_multiple=threshold_multiple,
                  residual_delta_rms_bbl=float(np.sqrt(residual.pow(2).mean())) if residual.notna().any() else None)
    for reason in ("weekly", "extra", "liquidation"):
        sessions = daily.loc[daily.futures_rebalance_reason.eq(reason)]
        fills = sessions.front_futures_turnover.add(sessions.second_futures_turnover).gt(0)
        report[reason] = dict(signals=int(len(sessions)), sessions_traded=int(fills.sum()),
                              front_lots=int(sessions.front_futures_turnover.sum()),
                              second_lots=int(sessions.second_futures_turnover.sum()),
                              dates=sessions.index[fills].strftime("%Y-%m-%d").tolist())
    return report


def summarize_run(args, config, settings, daily, market, smiles, sofr, cash_index, research):
    """Build the JSON summary and append selected audit and research data to the ledger."""
    dates = daily.index
    smile_check = audit_smiles(smiles, dates)
    mark_check = None
    if args.mark_audit:
        mark_check = audit_option_marks(daily, market.spot, market.marking_quotes, market.calibration_quotes,
                                        config.contracts, config.lot_size, sofr.cash_growth, cash_index)
    report = summarize(args.config, config, settings, daily, args.liquidity_aware,
                       mark_audit=mark_check, smile_audit=smile_check)
    report.update(strategy=args.strategy, delta_convention=args.delta_convention,
                  put_strike_tail_rule="flat" if args.flat_strike else args.smile_extrapolation,
                  exit_exception=args.exit_exception and args.liquidity_aware,
                  mse_after_open=float(daily.hedged_pnl.iloc[1:].pow(2).mean()),
                  futures_hedge=futures_summary(daily, args.futures_policy, args.extra_delta_multiple))
    if args.reference_extra_schedule:
        report["futures_hedge"]["extra_schedule_source"] = "immediate-entry"
    if args.entry_sessions > 1:
        entry = daily.loc[daily.entry_step.gt(0)]
        squared = entry.hedged_pnl.pow(2).sum()
        total_squared = daily.hedged_pnl.pow(2).sum()
        report["entry_schedule"] = dict(
            sessions=args.entry_sessions, active_sessions=len(entry),
            first_pnl=float(daily.hedged_pnl.iloc[0]), cumulative_pnl=float(entry.hedged_pnl.sum()),
            execution_cost=float(-entry.execution_pnl.sum() - entry.option_execution_pnl.sum()),
            squared_pnl=float(squared), squared_pnl_share=float(squared / total_squared) if total_squared else 0.,
        )
    if args.futures_policy == "weekly-april":
        report["front_hedge"] = dict(schedule="weekly", trading_sessions=int(daily.front_futures_turnover.gt(0).sum()),
                                    turnover_lots=int(daily.front_futures_turnover.sum()),
                                    execution_cost_usd=float(-daily.front_futures_execution_pnl.sum()))
    if args.common_flat_marks:
        pnl = common_flat_pnl(daily, settings, market, smiles, sofr, config.notional)
        daily["hedged_pnl_common_flat_marks"] = pnl
        report["common_flat_marks"] = scores(pnl)
    if args.pricing_audit:
        report["pricing_audit"] = pricing_audit(dates, settings, market, smiles, sofr)
    if research is not None:
        diagnostics = pd.DataFrame(research.records).set_index("date").add_prefix("research_")
        daily = daily.join(diagnostics)
        report["research"] = dict(settings=asdict(research.settings),
                                  reasons=diagnostics.research_reason.value_counts().to_dict())
    return report, daily
