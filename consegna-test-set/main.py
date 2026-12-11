"""Price, hedge and export the selected Brent collar replay."""

import sys

import pandas as pd

from backtest.submission import (export_results, load_market, parse_arguments, replay_orders,
                                 run_output_directory, verify_training_score)
from config import ROOT
from preprocessing.sofr import prepare_sofr
from reporting.console import print_inception, print_results
from reporting.replay import summarize_run


# Run this file to replay the reserved test set with the submitted strategy.
RUN_SETTINGS = {
    "config": "test",
    "excel": ROOT / "COJ21_COZ22_historical_series.xlsx",
    "parquet": ROOT / "unpivoted_bid_offer_test_clean.parquet",
    "sofr": ROOT / "data" / "SOFR_test.csv",
    # "staged-entry" is the selected five-session hedge. "report" uses immediate entry.
    # "staged-entry-10" uses ten sessions. "benchmark" runs historical Normal.
    # "weekly" drops the threshold. "matched-normal" changes only option selection.
    # "legacy-liquidity" uses the old schedule. "nig" and "scenario" are research runs.
    "strategy": "staged-entry",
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
        daily, research = replay_orders(args, config, dates, settings, market, smiles, sofr, cash_index)

        # Score the replay and run the selected checks.
        report, daily = summarize_run(args, config, settings, daily, market, smiles, sofr, cash_index, research)
        verify_training_score(args, config, report["mse"])
    except ValueError as exc:
        parser.error(str(exc))

    output = args.output_dir or run_output_directory(args)
    export_results(output, daily, report)
    print_results(report, output)


if __name__ == "__main__":
    main()
