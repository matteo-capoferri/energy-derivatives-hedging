"""Inputs, score verification and exports for the Brent collar backtest."""

from argparse import ArgumentParser, BooleanOptionalAction
import json
from math import isclose, isfinite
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
from reporting.replay import summarize as summarize

from .lifecycle import cash_index_table, contract_last_trade_dates
from .operational import run_pchip


# Training reference for 19 COJ21 fixings and the final COK21 fixing.
BENCHMARK_MSE = 424123887.0354527
DEFAULT_STRATEGY = "staged-entry"
REPORT_STRATEGY = (True, "fixed-iv", "weekly-threshold")
STAGED_ENTRY_SESSIONS = {"staged-entry": 5, "staged-entry-10": 10}
STRATEGIES = {
    "report": REPORT_STRATEGY,
    **dict.fromkeys(STAGED_ENTRY_SESSIONS, REPORT_STRATEGY),
    "benchmark": (False, "sticky-moneyness", "daily-may"),
    "weekly": (True, "fixed-iv", "weekly"),
    "matched-normal": (False, "fixed-iv", "weekly-threshold"),
    "legacy-liquidity": (True, "sticky-moneyness", "daily-may"),
    "nig": (False, "sticky-moneyness", "daily-may"),
    "scenario": (False, "sticky-moneyness", "daily-may"),
}


def load_market(config, *, pricing="mm", mc_paths=DEFAULT_PATHS, mc_seed=DEFAULT_SEED,
                smile_extrapolation="flat", flat_strike=False):
    """Load a configured replay window and solve for the initial put strike.

    Inputs: a configuration with dates, contracts and file paths, a pricing
    method, and the Monte Carlo path count and seed when that method is used.
    Returns (sessions, collar settings, market data, smiles). With flat_strike,
    calibrate the put under flat tails and use the selected tails thereafter.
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
    strike_tails = "flat" if flat_strike else smile_extrapolation
    if pricing == "monte-carlo":
        strike = calculate_collar_strike_mc(*strike_args, correlation=rho, n_paths=mc_paths, seed=mc_seed,
                                           extrapolation=strike_tails)
    elif pricing == "mm":
        strike = calculate_collar_strike_mm(*strike_args, correlation=rho, extrapolation=strike_tails)
    else:
        raise ValueError(f"Unknown pricing method: {pricing}")
    settings = dict(Kp=strike, Kc=config.call_strike, contracts=contracts, schedule=schedule,
                    smile_extrapolation=smile_extrapolation)
    if pricing == "monte-carlo":
        settings.update(pricing_method=pricing, mc_paths=mc_paths, mc_seed=mc_seed)
    return dates, settings, market, smiles


def research_hedges(args, market, dates):
    """Return the optional collar-risk and option-sizing callbacks."""
    if args.strategy == "nig":
        from experiments.nig import NIGHedge, Settings

        model = Settings(paths=args.nig_paths, seed=args.nig_seed)
        return NIGHedge(market.calibration_quotes, model), None
    if args.strategy == "scenario":
        from experiments.scenario import ScenarioHedge, Settings

        return None, ScenarioHedge(dates, Settings(penalty=args.scenario_penalty))
    return None, None


def replay_orders(args, config, dates, settings, market, smiles, sofr, cash_index):
    """Replay the selected orders, using the immediate-entry extra dates when staged."""
    collar_risk, option_sizer = research_hedges(args, market, dates)
    inputs = (dates, settings, market.spot, smiles, market.trading_quotes)
    rules = dict(
        sofr=sofr, payment_date=dates[-1], barrels=config.notional, lot_size=config.lot_size,
        marking_quotes=market.marking_quotes, calibration_quotes=market.calibration_quotes,
        final_futures=cash_index_table(args.final_future_settlements), event_cash_index=cash_index,
        last_trade_dates=contract_last_trade_dates(market.marking_quotes, config),
        liquidity_aware=args.liquidity_aware, audit_marks=args.mark_audit,
        exit_exception=args.exit_exception, collar_risk=collar_risk, option_sizer=option_sizer,
        weekly_front_hedge=args.futures_policy == "weekly-april",
        weekly_futures_hedge=args.futures_policy in ("weekly", "weekly-threshold"),
        weekly_delta_multiple=args.extra_delta_multiple,
    )
    extra_dates = None
    if args.reference_extra_schedule:
        reference = run_pchip(*inputs, **rules)
        extra_dates = set(reference.index[reference.futures_rebalance_reason.eq("extra")])
    daily = run_pchip(*inputs, **rules, entry_sessions=args.entry_sessions, extra_rebalance_sessions=extra_dates)
    return daily, collar_risk or option_sizer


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


def run_output_directory(args):
    """Preserve historical output paths and give each report variant its own directory."""
    defaults = STRATEGIES[args.strategy]
    legacy = (args.strategy in ("benchmark", "legacy-liquidity") and
              args.liquidity_aware == defaults[0] and args.delta_convention == defaults[1] and
              args.futures_policy in ("daily-may", "weekly-april") and
              args.exit_exception and not args.flat_strike and not args.pricing_audit)
    if legacy:
        return output_directory(args.config, args.liquidity_aware, args.mark_audit,
                                args.pricing, args.smile_extrapolation,
                                weekly_front_hedge=args.futures_policy == "weekly-april")

    suffixes = (
        ("liquidity_aware" if args.liquidity_aware else "normal", args.liquidity_aware != defaults[0]),
        (args.delta_convention, args.delta_convention != defaults[1]),
        (args.futures_policy, args.futures_policy != defaults[2]),
        (f"threshold_{args.extra_delta_multiple}", args.extra_delta_multiple not in (None, 3.)),
        (f"mc_{args.mc_paths}_{args.mc_seed}", args.pricing == "monte-carlo"),
        ("cubic", args.smile_extrapolation == "pchip"),
        ("flat_strike", args.flat_strike),
        ("common_marks", args.common_flat_marks),
        ("no_exit_exception", not args.exit_exception),
        (f"{args.nig_paths}_{args.nig_seed}", args.strategy == "nig"),
        (f"penalty_{args.scenario_penalty}", args.strategy == "scenario"),
        ("mark_audit", args.mark_audit),
        ("pricing_audit", args.pricing_audit),
    )
    tags = [f"test_{args.strategy}" if args.config == "test" else args.strategy]
    tags.extend(name for name, enabled in suffixes if enabled)
    return ROOT / "output" / "_".join(tags)


def parse_arguments(argv=None):
    """Validate CLI arguments and resolve the training or reserved test inputs.

    Accepts an explicit argument list or reads the command line when omitted.
    Returns the parser, parsed options and resolved backtest configuration.
    """
    parser = ArgumentParser(
        description="Run the Brent collar backtest. Default: the liquidity-aware hedge with five-session entry.",
        epilog=("Strategies: report (immediate entry), staged-entry and staged-entry-10 (option entry over 5 or 10 sessions), "
                "benchmark (historical Normal), "
                "weekly (report hedge without the threshold), matched-normal (Normal options with "
                "the report futures schedule), legacy-liquidity, nig and scenario (research variants)."),
    )
    add_data_args(parser)
    parser.add_argument("--strategy", choices=STRATEGIES, help=f"Hedge preset (default: {DEFAULT_STRATEGY})")
    parser.add_argument("--pricing", choices=("mm", "monte-carlo"), default="mm",
                        help="Collar pricing and sensitivities (default: mm)")
    parser.add_argument("--smile-extrapolation", choices=("flat", "pchip"), default="flat",
                        help="Collar smile tail rule: flat or bounded PCHIP (default: flat)")
    parser.add_argument("--mc-paths", type=int, default=DEFAULT_PATHS, help="Monte Carlo simulations per valuation")
    parser.add_argument("--mc-seed", type=int, default=DEFAULT_SEED, help="Monte Carlo random seed")
    parser.add_argument("--delta-convention", choices=("fixed-iv", "sticky-moneyness"),
                        help="Override the collar delta convention of the preset")
    futures = parser.add_mutually_exclusive_group()
    futures.add_argument("--futures-policy", choices=("daily-may", "weekly-april", "weekly", "weekly-threshold"),
                         help="Override the preset's futures rebalance policy")
    futures.add_argument("--weekly-front-hedge", action="store_const", const="weekly-april", dest="futures_policy",
                         help="Legacy shortcut: weekly front futures and daily second futures")
    parser.add_argument("--extra-delta-multiple", type=float, help="Threshold multiple (default: 3)")
    parser.add_argument("--liquidity-aware", action=BooleanOptionalAction,
                        help="Override option selection; by itself selects the legacy liquidity-aware replay")
    parser.add_argument("--exit-exception", action=BooleanOptionalAction, default=True,
                        help="Allow reductions on current quotes that fail entry filters (default: enabled)")
    parser.add_argument("--flat-strike", action="store_true",
                        help="Keep the put strike calibrated with flat tails when using cubic tails")
    parser.add_argument("--common-flat-marks", action="store_true",
                        help="Also score the cubic hedge at flat-tail OTC marks (requires --flat-strike)")
    parser.add_argument("--mark-audit", action=BooleanOptionalAction,
                        help="Stress theoretical option marks at fixed fills, as in section 7")
    parser.add_argument("--pricing-audit", action="store_true",
                        help="Validate moment matching at common strikes against high-precision Monte Carlo")
    parser.add_argument("--nig-paths", type=int, default=32768, help="Simulation paths for NIG")
    parser.add_argument("--nig-seed", type=int, default=42, help="Random seed for NIG")
    parser.add_argument("--scenario-penalty", type=float, default=1.,
                        help="Penalty on deviations from the Greek targets in the scenario experiment")
    parser.add_argument("--verify-benchmark", action="store_true", help="Check the audited training score")
    parser.add_argument("--final-future-settlements", type=Path, help="Official ICE cash-index CSV")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if args.strategy is None:
        if args.liquidity_aware:
            args.strategy = "legacy-liquidity"
        elif args.verify_benchmark or args.liquidity_aware is False or args.futures_policy == "weekly-april":
            args.strategy = "benchmark"
        else:
            args.strategy = DEFAULT_STRATEGY
    liquidity, delta, futures = STRATEGIES[args.strategy]
    args.entry_sessions = STAGED_ENTRY_SESSIONS.get(args.strategy, 1)
    args.liquidity_aware = liquidity if args.liquidity_aware is None else args.liquidity_aware
    args.delta_convention = args.delta_convention or delta
    args.futures_policy = args.futures_policy or futures
    args.reference_extra_schedule = args.entry_sessions > 1 and args.futures_policy == "weekly-threshold"
    if args.mark_audit is None:
        args.mark_audit = args.strategy == "legacy-liquidity" and args.liquidity_aware
    if args.futures_policy == "weekly-threshold":
        multiple = 3. if args.extra_delta_multiple is None else args.extra_delta_multiple
        if not isfinite(multiple) or multiple <= 0:
            parser.error("--extra-delta-multiple must be positive and finite")
        args.extra_delta_multiple = multiple
    elif args.extra_delta_multiple is not None:
        parser.error("--extra-delta-multiple requires the weekly-threshold futures policy")
    if not args.exit_exception and not args.liquidity_aware:
        parser.error("--no-exit-exception requires liquidity-aware option selection")
    if args.flat_strike and args.smile_extrapolation != "pchip":
        parser.error("--flat-strike requires --smile-extrapolation pchip")
    if args.common_flat_marks and not args.flat_strike:
        parser.error("--common-flat-marks requires --flat-strike")
    if args.pricing_audit and args.pricing != "mm":
        parser.error("--pricing-audit uses the moment-matching contract as its reference")
    if args.strategy in ("nig", "scenario") and args.pricing != "mm":
        parser.error("The research hedge variants use moment-matching collar marks")
    if args.strategy == "scenario" and (args.futures_policy != "daily-may" or args.liquidity_aware):
        parser.error("Scenario sizing uses Normal option execution and the daily second-future policy")
    if args.strategy == "scenario" and (not isfinite(args.scenario_penalty) or args.scenario_penalty <= 0):
        parser.error("--scenario-penalty must be positive and finite")
    if args.strategy == "nig" and (args.nig_paths < 4 or args.nig_paths % 2 or args.nig_seed < 0):
        parser.error("NIG requires an even path count of at least four and a non-negative seed")
    config = selected_config(args)
    if args.config == "test":
        if args.parquet is None or args.sofr is None or (args.excel is None and args.data_dir is None):
            parser.error("Provide the reserved Parquet, Excel and SOFR files explicitly for test")
        train_parquets = {(directory / TRAIN_QUOTES).resolve() for directory in (ROOT, ROOT.parent)}
        if config.parquet.resolve() in train_parquets:
            parser.error("Test requires a separate Parquet file")
    if args.verify_benchmark and (args.config != "train" or not is_benchmark(args)):
        parser.error("--verify-benchmark requires the unmodified PCHIP Normal training strategy")
    if args.pricing == "monte-carlo" and (args.mc_paths < 1 or args.mc_seed < 0):
        parser.error("Monte Carlo requires a positive path count and a non-negative seed")
    return parser, args, config


def is_benchmark(args):
    return (args.strategy == "benchmark" and not args.liquidity_aware and
            args.pricing == "mm" and args.smile_extrapolation == "flat" and
            args.delta_convention == "sticky-moneyness" and args.futures_policy == "daily-may" and
            not args.final_future_settlements)


def verify_training_score(args, config, mse):
    standard_training = config == TRAIN and is_benchmark(args)
    if (args.verify_benchmark or standard_training) and not isclose(mse, BENCHMARK_MSE, abs_tol=.01, rel_tol=0.):
        raise ValueError(f"Benchmark MSE differs: expected {BENCHMARK_MSE:.3f}, got {mse:.3f}")


def export_results(output, daily, report):
    output.mkdir(exist_ok=True, parents=True)
    daily.to_csv(output / "submission_daily.csv")
    (output / "submission.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
