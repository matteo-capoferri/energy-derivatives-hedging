"""Price, hedge and export the selected Brent collar replay."""

import sys

import pandas as pd

from backtest.lifecycle import cash_index_table, contract_last_trade_dates
from backtest.operational import run_pchip
from backtest.submission import (export_results, load_market, parse_arguments, research_hedges,
                                 run_output_directory, verify_training_score)
from preprocessing.sofr import prepare_sofr
from reporting.console import print_inception, print_results
from reporting.replay import summarize_run


# Edit these five settings and run this file.
RUN_SETTINGS = {
    # "report" uses the final hedge. "benchmark" runs historical Normal.
    # "weekly" drops the threshold. "matched-normal" changes only option selection.
    # "legacy-liquidity" uses the old schedule. "nig" and "scenario" are research runs.
    "strategy": "report",
    "pricing": "mm",                # "mm" for moment matching, "monte-carlo" for simulation.
    "smile_extrapolation": "flat",  # "flat" for flat tails, "pchip" for cubic tails.
    "nig_paths": 32768,             # Even path count for the "nig" strategy.
    "nig_seed": 42,                # Random seed for the "nig" strategy.
}


def main(argv=None):
    """Run the replay with CLI arguments or the settings above."""
    if argv is None:
        argv = sys.argv[1:] or [f"--{name.replace('_', '-')}={value}"
                              for name, value in RUN_SETTINGS.items() if value is not None]
    parser, args, config = parse_arguments(argv)

    try:
        # Price the contract and prepare the funding curves.
        dates, settings, market, smiles = load_market(
            config, pricing=args.pricing, mc_paths=args.mc_paths, mc_seed=args.mc_seed,
            smile_extrapolation=args.smile_extrapolation, flat_strike=args.flat_strike,
        )
        settings["delta_convention"] = args.delta_convention
        print_inception(config, settings, dates, args)
        sofr = prepare_sofr(config.sofr, dates)
        cash_index = prepare_sofr(config.sofr, pd.date_range(dates[0], dates[-1])).cash_growth.cumprod()

        # Replay the option and futures orders.
        collar_risk, option_sizer = research_hedges(args, market, dates)
        daily = run_pchip(
            dates, settings, market.spot, smiles, market.trading_quotes,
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

        # Score the replay and run the selected checks.
        report, daily = summarize_run(args, config, settings, daily, market, smiles, sofr, cash_index,
                                      collar_risk or option_sizer)
        verify_training_score(args, config, report["mse"])
    except ValueError as exc:
        parser.error(str(exc))

    output = args.output_dir or run_output_directory(args)
    export_results(output, daily, report)
    print_results(report, output)


if __name__ == "__main__":
    main()
