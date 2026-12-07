from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from backtest.submission import is_benchmark, load_market, parse_arguments
from config import TRAIN, TEST, add_data_args, selected_config
from preprocessing.build_calendar import build_calendar, fixing_schedule, ice_sessions
from preprocessing.sofr import prepare_sofr
from sensitivities.collar_leg_sensitivities import price_deltas_vegas


class LabConfigTests(unittest.TestCase):
    def test_report_and_legacy_strategies_resolve_to_distinct_cli_policies(self):
        _, report, _ = parse_arguments([])
        self.assertEqual((report.strategy, report.delta_convention, report.futures_policy),
                         ("staged-entry", "fixed-iv", "weekly-threshold"))
        self.assertEqual(report.entry_sessions, 5)
        self.assertTrue(report.reference_extra_schedule)
        _, immediate, _ = parse_arguments(["--strategy", "report"])
        self.assertEqual(immediate.entry_sessions, 1)
        self.assertFalse(immediate.reference_extra_schedule)
        self.assertTrue(report.liquidity_aware)
        self.assertEqual(report.extra_delta_multiple, 3.)
        _, weekly, _ = parse_arguments(["--strategy", "weekly"])
        self.assertEqual(weekly.futures_policy, "weekly")
        self.assertIsNone(weekly.extra_delta_multiple)
        _, benchmark, _ = parse_arguments(["--verify-benchmark"])
        self.assertTrue(is_benchmark(benchmark))
        _, legacy, _ = parse_arguments(["--liquidity-aware"])
        self.assertEqual((legacy.strategy, legacy.delta_convention, legacy.futures_policy),
                         ("legacy-liquidity", "sticky-moneyness", "daily-may"))

    def test_only_final_fixing_uses_second_future_for_both_lab_contracts(self):
        for config, first, roll, last, count in [
            (TRAIN, "2021-02-01", "2021-02-26", "2021-02-26", 20),
            (TEST, "2022-10-03", "2022-10-31", "2022-10-31", 21),
        ]:
            schedule = fixing_schedule(config)
            expected = pd.bdate_range(first, last)
            self.assertEqual(len(expected), count)
            self.assertEqual(schedule.date.tolist(), list(expected))
            self.assertEqual(schedule.future_ticker.tolist(), [
                config.contracts[int(day >= pd.Timestamp(roll))] for day in expected])
            self.assertEqual(schedule.future_ticker.eq(config.contracts[1]).sum(), 1)
            observed, future, _ = build_calendar(expected[-2], config.contracts)
            self.assertEqual(observed.iloc[-1].future_ticker, config.contracts[0])
            self.assertEqual(future.future_ticker.tolist(), [config.contracts[1]])
            observed, future, steps = build_calendar(pd.Timestamp(last), config.contracts, schedule)
            self.assertEqual(len(observed), count)
            self.assertTrue(future.empty)
            self.assertEqual(len(steps), 0)

    def test_future_prices_cannot_change_today(self):
        schedule = fixing_schedule(TEST)
        day = pd.Timestamp("2022-10-25")
        index = pd.MultiIndex.from_product([schedule.date, TEST.contracts])
        spot = pd.DataFrame({"settlement": 72.}, index=index)
        smile = {"K": [55., 85.], "IV": [.35, .29]}
        smiles = {c: {d: smile.copy() for d in schedule.date} for c in TEST.contracts}
        args = dict(Kp=65., Kc=78., contracts=TEST.contracts, schedule=schedule, DF=.997)
        initial = price_deltas_vegas(day, args, spot, smiles)
        spot.loc[index.get_level_values(0) > day] = 900.
        for history in smiles.values():
            for d in schedule.date[schedule.date > day]:
                history[d]["IV"] = [2., 3.]
        np.testing.assert_equal(initial, price_deltas_vegas(day, args, spot, smiles))

    def test_test_paths_and_last_fixing(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            parser = ArgumentParser()
            add_data_args(parser)
            config = selected_config(parser.parse_args([
                "--config", "test", "--parquet", str(root / "q.parquet"),
                "--excel", str(root / "f.xlsx"), "--sofr", str(root / "r.csv")]))
            days = ice_sessions(TEST.emission_date, pd.Timestamp("2022-10-31"))
            future_day = pd.Timestamp("2022-12-22")
            market_days = days.union([future_day])
            first, second = TEST.contracts
            front = pd.DataFrame(dict(date=market_days, settlement=70., bid=69.9, ask=70.1))
            front.to_excel(config.excel, sheet_name=first, index=False)
            # Issue-day smiles, subsequent settlements and an extra December market row.
            frames = []
            for ticker, dates in [(first, days[:1]), (second, market_days)]:
                frames.append(pd.DataFrame(dict(date=dates, option_ticker=ticker + "-call",
                    actual_underlying_ticker=ticker, expiration=future_day, strike=75.,
                    option_type="Call", settlement_price=4., underlying_settlement=70.,
                    time_to_expiry_days=(future_day - dates).days, option_bid=3.9,
                    option_ask=4.1, underlying_bid=69.9, underlying_ask=70.1)))
            pd.concat(frames).to_parquet(config.parquet, index=False)
            rates = pd.DataFrame(dict(observation_date=pd.bdate_range("2021-04-01", days[-1]), SOFR=1.))
            rates.to_csv(config.sofr, index=False)
            dates, settings, market, _ = load_market(config)
            self.assertEqual(dates[0], TEST.emission_date)
            self.assertEqual(dates[-1], pd.Timestamp("2022-10-31"))
            self.assertLessEqual(market.marking_quotes.date.max(), dates[-1])
            self.assertGreater(settings["Kp"], 0.)
            front.loc[front.date != days[-1]].to_excel(config.excel, sheet_name=first, index=False)
            with self.assertRaisesRegex(ValueError, "2022-10-31"):
                load_market(config)
            rates.loc[rates.observation_date != "2022-10-24"].to_csv(config.sofr, index=False)
            with self.assertRaisesRegex(ValueError, "2022-10-24"):
                prepare_sofr(config.sofr, days)
            with self.assertRaisesRegex(ValueError, "--parquet"):
                load_market(replace(config, parquet=None))
