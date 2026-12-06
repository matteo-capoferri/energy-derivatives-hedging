"""Run the Brent collar backtest from market data to results."""

import pandas as pd

from backtest.lifecycle import cash_index_table, contract_last_trade_dates
from backtest.operational import run_pchip
from backtest.submission import (export_results, load_market, output_directory, parse_arguments,
                                 summarize, verify_training_score)
from preprocessing.sofr import prepare_sofr
from reporting.console import print_inception, print_results
from reporting.mark_audit import audit_option_marks
from reporting.smile_audit import audit_smiles


def main(argv=None):
    """Run the requested hedge replay and write its daily ledger and score.

    Input: a list of CLI arguments, or None to read the command line.
    Output: no return value. The CSV ledger and JSON summary are written to
    the selected output directory.
    """
    # 1. Choose the dataset, pricing method and hedge rules.
    parser, args, config = parse_arguments(argv)
    audit_requested = args.mark_audit or args.liquidity_aware

    try:
        # 2. Load futures and options, build the fixing calendar and find the zero-cost strike.
        dates, settings, market, smiles = load_market(config, pricing=args.pricing,
                                                      mc_paths=args.mc_paths, mc_seed=args.mc_seed,
                                                      smile_extrapolation=args.smile_extrapolation)
        print_inception(config, settings, dates, args.liquidity_aware)

        # 3. Prepare the cash accrual factors and contract settlement data.
        sofr = prepare_sofr(config.sofr, dates)
        cash_days = pd.date_range(dates[0], dates[-1])
        cash_index = prepare_sofr(config.sofr, cash_days).cash_growth.cumprod()
        final_futures = cash_index_table(args.final_future_settlements)
        last_trade_dates = contract_last_trade_dates(market.marking_quotes, config)

        # 4. Replay each session and record positions, fills and P&L.
        daily = run_pchip(
            dates, settings, market.spot, smiles, market.trading_quotes,
            sofr=sofr, payment_date=dates[-1], barrels=config.notional, lot_size=config.lot_size,
            marking_quotes=market.marking_quotes, calibration_quotes=market.calibration_quotes,
            final_futures=final_futures, last_trade_dates=last_trade_dates, event_cash_index=cash_index,
            liquidity_aware=args.liquidity_aware, audit_marks=audit_requested,
            weekly_front_hedge=args.weekly_front_hedge,
        )

        # 5. Check withheld smile edges and, if requested, stress theoretical marks at fixed fills.
        smile_audit = audit_smiles(smiles, dates)
        mark_audit = None
        if audit_requested:
            mark_audit = audit_option_marks(daily, market.spot, market.marking_quotes, market.calibration_quotes,
                                            config.contracts, config.lot_size, sofr.cash_growth, cash_index)

        # 6. Compute the score and verify the benchmark before exporting the results.
        report = summarize(args.config, config, settings, daily, args.liquidity_aware,
                           mark_audit=mark_audit, smile_audit=smile_audit)
        if args.weekly_front_hedge:
            report["front_hedge"] = {
                "schedule": "weekly", "trading_sessions": int(daily.front_futures_turnover.gt(0).sum()),
                "turnover_lots": int(daily.front_futures_turnover.sum()),
                "execution_cost_usd": float(-daily.front_futures_execution_pnl.sum()),
            }
        verify_training_score(args, config, report["mse"])
    except ValueError as exc:
        parser.error(str(exc))

    output = args.output_dir or output_directory(args.config, args.liquidity_aware, audit_requested,
                                                  args.pricing, args.smile_extrapolation,
                                                  weekly_front_hedge=args.weekly_front_hedge)
    export_results(output, daily, report)
    print_results(report, output)


if __name__ == "__main__":
    main()
