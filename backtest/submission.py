"""Inputs, score verification and exports for the Brent collar backtest."""

from argparse import ArgumentParser
import json
from math import isclose
from pathlib import Path

import numpy as np
import pandas as pd

from config import ROOT, TRAIN, TRAIN_QUOTES, add_data_args, selected_config
from models.estimate_rho import estimate_rho
from models.extract_smile import extract_smile
from preprocessing.build_calendar import build_calendar, fixing_schedule, ice_sessions
from preprocessing.market_data import load_market_data
from pricing.calculate_collar_strike_mm import calculate_collar_strike_mm
from pricing.monte_carlo import DEFAULT_PATHS, DEFAULT_SEED, calculate_collar_strike_mc
from reporting.score import scores

from .option_liquidity import QUOTE_LOOKBACK


SOURCE_COMMIT = "c23884c502d7ee558b8b136a13aad366b7d1ec15"
# Training reference for 19 COJ21 fixings and the final COK21 fixing.
BENCHMARK_MSE = 424123887.0354527


def load_market(config, *, pricing="mm", mc_paths=DEFAULT_PATHS, mc_seed=DEFAULT_SEED,
                smile_extrapolation="flat"):
    """Load a configured replay window and solve for the initial put strike.

    Inputs: a configuration with dates, contracts and file paths, a pricing
    method, and the Monte Carlo path count and seed when that method is used.
    Returns (sessions, collar settings, market data, smiles). Settings include
    the fixing schedule and the zero-cost put strike used by the replay.
    """
    inputs = {"--parquet": config.parquet, "--excel": config.excel, "--sofr": config.sofr}
    missing = [name for name, path in inputs.items() if path is None or not path.is_file()]
    if missing:
        raise ValueError(f"Provide an existing file for {', '.join(missing)}")

    issue, contracts = config.emission_date, config.contracts
    schedule = fixing_schedule(config)
    dates = ice_sessions(issue, schedule.date.iloc[-1])
    if dates.empty or dates[0] != issue:
        raise ValueError(f"The issue date must be an ICE session: {issue}")
    market = load_market_data(config, through=dates[-1])
    # Require the front settlement only through its last trading date.
    required = pd.MultiIndex.from_product([dates, contracts])
    settlements = market.spot.settlement.reindex(required)
    needs_settlement = ((required.get_level_values(0) <= config.front_expiry)
                        | (required.get_level_values(1) != contracts[0]))
    invalid = settlements.index[needs_settlement & (~np.isfinite(settlements) | (settlements <= 0))]
    if len(invalid):
        raise ValueError(f"Missing or invalid futures settlement: {invalid[0]}")

    smiles = extract_smile(market.calibration_quotes.loc[
        market.calibration_quotes.actual_underlying_ticker.isin(contracts)])
    for ticker in contracts:
        if issue not in smiles.get(ticker, {}):
            raise ValueError(f"Missing initial smile for {ticker} on {issue.date()}")

    _, future, steps = build_calendar(issue, contracts, schedule)
    forwards = [market.spot.at[(issue, ticker), "settlement"] for ticker in contracts]
    rho = estimate_rho(issue, market.spot, contracts)
    strike_args = (*forwards, smiles, issue, contracts, future, steps, config.call_strike)
    if pricing == "monte-carlo":
        strike = calculate_collar_strike_mc(*strike_args, correlation=rho, n_paths=mc_paths, seed=mc_seed,
                                           extrapolation=smile_extrapolation)
    elif pricing == "mm":
        strike = calculate_collar_strike_mm(*strike_args, correlation=rho, extrapolation=smile_extrapolation)
    else:
        raise ValueError(f"Unknown pricing method: {pricing}")
    settings = dict(Kp=strike, Kc=config.call_strike, contracts=contracts, schedule=schedule,
                    smile_extrapolation=smile_extrapolation)
    if pricing == "monte-carlo":
        settings.update(pricing_method=pricing, mc_paths=mc_paths, mc_seed=mc_seed)
    return dates, settings, market, smiles


def summarize(configuration, config, settings, daily, liquidity_aware, *, mark_audit=None, smile_audit=None):
    """Summarize the daily ledger as a JSON-ready score and diagnostics record.

    Inputs are the run configuration, collar settings, ledger and optional
    mark audit results. Returns a dictionary of P&L metrics, costs, terminal
    inventory and any enabled liquidity or pricing diagnostics.
    """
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
        reductions = daily.filter(regex="_raw_reduction_lots$").sum(axis=1)
        limits = daily.filter(regex="_liquidity_limited_lots$").sum(axis=1)
        report["liquidity_aware"] = dict(lookback_sessions=QUOTE_LOOKBACK,
                                         raw_reduction_sessions=int(reductions.gt(0).sum()),
                                         raw_reduction_lots=int(reductions.sum()),
                                         size_limited_sessions=int(limits.gt(0).sum()))
    return report


def output_directory(configuration, liquidity_aware, mark_audit, pricing="mm", smile_extrapolation="flat",
                     *, weekly_front_hedge=False):
    if liquidity_aware:
        name = "liquidity_aware"
    elif mark_audit:
        name = "benchmark_mark_audit"
    else:
        name = "benchmark_robustness"
    if pricing == "monte-carlo":
        name = {"benchmark_robustness": "monte_carlo", "benchmark_mark_audit": "monte_carlo_mark_audit",
                "liquidity_aware": "monte_carlo_liquidity_aware"}[name]
    if smile_extrapolation == "pchip":
        name += "_pchip_tails"
    if weekly_front_hedge:
        name += "_weekly_front_hedge"
    return ROOT / "output" / (name if configuration == "train" else f"test_{name}")


def parse_arguments(argv=None):
    """Validate CLI arguments and resolve the training or reserved test inputs.

    Accepts an explicit argument list or reads the command line when omitted.
    Returns the parser, parsed options and resolved backtest configuration.
    """
    parser = ArgumentParser(description="Run the Brent collar backtest and export the daily ledger.")
    add_data_args(parser)
    parser.add_argument("--pricing", choices=("mm", "monte-carlo"), default="mm",
                        help="Collar pricing and sensitivities (default: mm)")
    parser.add_argument("--smile-extrapolation", choices=("flat", "pchip"), default="flat",
                        help="Collar smile tail rule: flat or bounded PCHIP (default: flat)")
    parser.add_argument("--mc-paths", type=int, default=DEFAULT_PATHS, help="Monte Carlo simulations per valuation")
    parser.add_argument("--mc-seed", type=int, default=DEFAULT_SEED, help="Monte Carlo random seed")
    parser.add_argument("--liquidity-aware", action="store_true", help="Use liquidity-aware option orders")
    parser.add_argument("--weekly-front-hedge", action="store_true",
                        help="Hedge residual front-future delta on the first session of each week")
    parser.add_argument("--mark-audit", action="store_true",
                        help="Stress theoretical marks at fixed fills (included with --liquidity-aware)")
    parser.add_argument("--verify-benchmark", action="store_true", help="Check the audited training score")
    parser.add_argument("--final-future-settlements", type=Path, help="Official ICE cash-index CSV")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    config = selected_config(args)
    if args.config == "test":
        if args.parquet is None or args.sofr is None or (args.excel is None and args.data_dir is None):
            parser.error("Provide the reserved Parquet, Excel and SOFR files explicitly for test")
        train_parquets = {(directory / TRAIN_QUOTES).resolve() for directory in (ROOT, ROOT.parent)}
        if config.parquet.resolve() in train_parquets:
            parser.error("Test requires a separate Parquet file")
    if args.verify_benchmark and (args.config != "train" or args.liquidity_aware or args.weekly_front_hedge
                                  or args.pricing != "mm"
                                  or args.smile_extrapolation != "flat"):
        parser.error("--verify-benchmark requires the unmodified PCHIP Normal training strategy")
    if args.pricing == "monte-carlo" and (args.mc_paths < 1 or args.mc_seed < 0):
        parser.error("Monte Carlo requires a positive path count and a non-negative seed")
    return parser, args, config


def verify_training_score(args, config, mse):
    standard_training = (config == TRAIN and args.pricing == "mm" and not args.liquidity_aware
                         and args.smile_extrapolation == "flat"
                         and not args.weekly_front_hedge
                         and not args.final_future_settlements)
    if (args.verify_benchmark or standard_training) and not isclose(mse, BENCHMARK_MSE, abs_tol=.01, rel_tol=0.):
        raise ValueError(f"Benchmark MSE differs: expected {BENCHMARK_MSE:.3f}, got {mse:.3f}")


def export_results(output, daily, report):
    output.mkdir(exist_ok=True, parents=True)
    daily.to_csv(output / "submission_daily.csv")
    (output / "submission.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
