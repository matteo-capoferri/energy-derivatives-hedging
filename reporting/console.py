"""Print the selected strategy and the main results."""


def print_inception(config, settings, dates, args):
    method = "Monte Carlo" if args.pricing == "monte-carlo" else "Moment matching"
    selection = "liquidity-aware" if args.liquidity_aware else "Normal"
    tails = "bounded cubic" if args.smile_extrapolation == "pchip" else "flat"
    print(f"\n{args.strategy} | {method} | {selection} options | {tails} smile tails")
    print(f"Collar delta: {args.delta_convention} | Futures: {args.futures_policy}")
    if args.entry_sessions > 1:
        print(f"Opening option targets staged over {args.entry_sessions} sessions")
    if args.reference_extra_schedule:
        print("Extra futures rebalances follow the immediate-entry dates")
    elif args.extra_delta_multiple is not None:
        print(f"Threshold: {args.extra_delta_multiple:g} x mean past residual delta")
    print(f"Put strike {settings['Kp']:,.4f} | Call strike {settings['Kc']:,.4f} USD/bbl")
    print(f"{' / '.join(config.contracts)} | {dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}"
          f" | {len(dates):,} sessions", flush=True)


def print_results(report, output):
    smile = report["collar_smile"]
    audit = smile["edge_validation"]
    observed = report["option_mark_coverage"]["observed"]
    modeled = report["model_marks"]
    fixings = " | ".join(f"{ticker}: {count}" for ticker, count in report["roll"].items())

    print(f"\nMarket checks | Fixings: {fixings}")
    print(f"  Collar IV outside the smile: {smile['outside_range']:,}/{smile['lookups']:,} lookups"
          f" | Previous smile: {smile['previous_smile']:,}")
    if audit["observations"]:
        print(f"  Held-out smile RMSE ({audit['observations']:,} nodes, IV points): "
              f"flat {audit['flat']['rmse_iv_points']:.3f} | cubic {audit['pchip']['rmse_iv_points']:.3f}")
    print(f"  Theoretical option marks: {modeled:,}/{observed + modeled:,}"
          f" across {report['modeled_sessions']:,} sessions")

    print("\nHedge and P&L")
    liquidity = report.get("liquidity_aware")
    if liquidity:
        print(f"  Exit exception: {liquidity['raw_reduction_trades']} reductions,"
              f" {liquidity['raw_reduction_lots']:,} lots across {liquidity['raw_reduction_sessions']} sessions")
    futures = report["futures_hedge"]
    if futures["policy"] in ("weekly", "weekly-threshold"):
        weekly, extra = futures["weekly"], futures["extra"]
        print(f"  Futures fills: {weekly['sessions_traded']}/{weekly['signals']} weekly sessions"
              f" | {extra['sessions_traded']} extra ({extra['front_lots']} front / {extra['second_lots']} second lots)")
    if futures["residual_delta_rms_bbl"] is not None:
        print(f"  RMS residual delta: {futures['residual_delta_rms_bbl']:,.1f} bbl")
    if "research" in report:
        reasons = report["research"]["reasons"]
        accepted = reasons.get("accepted", reasons.get("scenarios", 0))
        print(f"  Research hedge used: {accepted}/{sum(reasons.values())} evaluated sessions")
    print(f"  Daily P&L MSE: {report['mse']:,.2f} USD^2 | After opening: {report['mse_after_open']:,.2f} USD^2")
    print(f"  RMSE: {report['rmse']:,.2f} USD | Cumulative P&L: {report['cumulative']:,.2f} USD"
          f" | Execution costs: {report['costs']:,.2f} USD")
    inventory = "closed" if report["fully_closed"] else "open"
    print(f"  Terminal inventory: {inventory} | Max accounting residual: {report['max_accounting_error']:.3g} USD")

    if "common_flat_marks" in report:
        print(f"  MSE at common flat-tail OTC marks: {report['common_flat_marks']['mse']:,.2f} USD^2")
    if "mark_audit" in report:
        scenarios = report["mark_audit"]["fixed_book_scenarios"]
        for label in ("p10", "p90"):
            if label in scenarios:
                print(f"  Theoretical mark stress {label.upper()}: {scenarios[label]['mse']:,.2f} USD^2")
    if "pricing_audit" in report:
        print("\nFixed-strike pricing check (USD/bbl)")
        for row in report["pricing_audit"]["samples"]:
            diff, half = row["difference"], row["halfwidth_95"]
            print(f"  {row['date']} | Put {diff[0]:+.4f} +/- {half[0]:.4f}"
                  f" | Call {diff[5]:+.4f} +/- {half[5]:.4f}")
    print(f"\nResults: {output} (submission.json and submission_daily.csv)", flush=True)
