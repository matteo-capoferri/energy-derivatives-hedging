import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from backtest.backtesting import check_accounting
from backtest.operational import run_pchip


class BacktestAccountingTests(unittest.TestCase):
    def run_scenario(self, valuations, prices, *, bids=None, asks=None, growth=None):
        dates = pd.date_range("2021-02-24", periods=len(prices))
        contracts = ("COJ21", "COK21")
        spot = pd.DataFrame({
            "settlement": np.repeat(prices, 2),
            "bid": np.repeat(prices if bids is None else bids, 2),
            "ask": np.repeat(prices if asks is None else asks, 2),
        }, index=pd.MultiIndex.from_product([dates, contracts]))
        sofr = None if growth is None else pd.DataFrame(
            {"known_rate": 0.0, "cash_growth": growth}, index=dates
        )
        legs = [dict(put=dict(value=v, deltas=np.array([0., delta]), vegas=np.zeros(2), strike=None),
                     call=dict(value=0., deltas=np.zeros(2), vegas=np.zeros(2), strike=None))
                for v, delta in valuations]
        quotes = pd.DataFrame(columns=['date', 'option_ticker'])
        with patch("backtest.operational.collar_leg_sensitivities", side_effect=legs):
            result = run_pchip(
                dates, dict(Kp=50, Kc=78, DF=1.0, contracts=contracts),
                spot, {}, quotes, barrels=1000, lot_size=1000,
                sofr=sofr, payment_date=dates[-1], liquidate=False,
            )
        # Each scenario checks both daily and cumulative reconciliation.
        np.testing.assert_allclose(result["accounting_error"], 0, atol=1e-8)
        self.assertAlmostEqual(result["hedged_pnl"].sum(),
                               result["portfolio_value"].iloc[-1])
        return result

    def test_constant_market_has_zero_pnl(self):
        result = self.run_scenario([(0, -1)] * 2, [60, 60])
        np.testing.assert_allclose(result["hedged_pnl"], 0)
        np.testing.assert_array_equal(result.futures_turnover, [1, 0])

    def test_nonzero_initial_mark_is_included(self):
        result = self.run_scenario([(2, 0)], [60])
        self.assertEqual(result["collar_pnl"].iloc[0], 2000)
        self.assertEqual(result["hedged_pnl"].iloc[0], 2000)

    def test_previous_position_earns_move_before_closing(self):
        result = self.run_scenario([(0, -1), (0, 0)], [60, 61])
        self.assertEqual(result["futures_pnl"].iloc[1], 1000)
        self.assertEqual(result.second.iloc[1], 0)

    def test_opening_and_closing_spreads(self):
        result = self.run_scenario(
            [(0, -1), (0, 0)], [60, 60], bids=[59.9, 59.9], asks=[60.1, 60.1]
        )
        np.testing.assert_allclose(result["execution_pnl"], [-100, -100])
        self.assertAlmostEqual(result["portfolio_value"].iloc[-1], -200)

    def test_negative_cash_pays_interest(self):
        result = self.run_scenario(
            [(0, -1)] * 2, [60, 60], asks=[60.1, 60.1], growth=[1, 1.01]
        )
        self.assertAlmostEqual(result["interest_pnl"].iloc[1], -1)
        self.assertAlmostEqual(result["cash"].iloc[-1], -101)

    def test_missing_bid_preserves_position_and_marks_daily_move(self):
        result = self.run_scenario(
            [(0, -1), (0, 0), (0, 0)],
            [60, 61, 62], bids=[60, np.nan, 62],
        )
        np.testing.assert_array_equal(result.second, [1, 1, 0])
        np.testing.assert_array_equal(result.futures_turnover, [1, 0, 1])
        np.testing.assert_allclose(result["futures_pnl"], [0, 1000, 1000])
        self.assertEqual(result.future_orders_blocked.iloc[1], 1)
        self.assertEqual(result.target_second.iloc[1], 0)

    def test_weekly_front_hedge_holds_between_sessions_and_liquidates(self):
        # The second week's first available session is Tuesday.
        dates = pd.to_datetime(["2021-01-04", "2021-01-05", "2021-01-12", "2021-01-13", "2021-01-14"])
        contracts = ("COJ21", "COK21")
        spot = pd.DataFrame(dict(settlement=60., bid=59.9, ask=60.1),
                            index=pd.MultiIndex.from_product([dates, contracts]))
        quotes = pd.DataFrame(columns=["date", "option_ticker"])
        front_deltas = [-.002, -.006, .004, .003, 0.]
        legs = [dict(put=dict(value=0., deltas=np.array([delta, -.001]), vegas=np.zeros(2), strike=None),
                     call=dict(value=0., deltas=np.zeros(2), vegas=np.zeros(2), strike=None))
                for delta in front_deltas]
        with patch("backtest.operational.collar_leg_sensitivities", side_effect=legs):
            result = run_pchip(dates, dict(contracts=contracts, correlation=.8), spot, {}, quotes,
                               weekly_front_hedge=True)
        np.testing.assert_array_equal(result.front, [2, 2, -4, -4, 0])
        np.testing.assert_array_equal(result.second, [1, 1, 1, 1, 0])
        np.testing.assert_array_equal(result.front_futures_turnover, [2, 0, 6, 0, 4])
        np.testing.assert_allclose(result.delta_front_after_futures_bbl, [0., -4000., 0., -1000., 0.])
        self.assertAlmostEqual(result.front_futures_execution_pnl.sum(), -1200.)
        self.assertLess(result.accounting_error.abs().max(), 1e-6)

    def test_weekly_two_future_trigger_uses_only_previous_residuals(self):
        dates = pd.to_datetime(["2021-01-04", "2021-01-05", "2021-01-06", "2021-01-07",
                                "2021-01-11", "2021-01-12"])
        contracts = ("COJ21", "COK21")
        spot = pd.DataFrame(dict(settlement=60., bid=59.9, ask=60.1),
                            index=pd.MultiIndex.from_product([dates, contracts]))
        quotes = pd.DataFrame(columns=["date", "option_ticker"])
        deltas = [(-.002, -.003), (-.003, -.003), (-.016, -.005), (-.016, -.006), (-.006, -.007), (0., 0.)]
        legs = [dict(put=dict(value=0., deltas=np.array(pair), vegas=np.zeros(2), strike=None),
                     call=dict(value=0., deltas=np.zeros(2), vegas=np.zeros(2), strike=None))
                for pair in deltas]
        with patch("backtest.operational.collar_leg_sensitivities", side_effect=legs):
            result = run_pchip(dates, dict(contracts=contracts, correlation=.8), spot, {}, quotes,
                               weekly_futures_hedge=True, weekly_delta_multiple=3.)
        self.assertEqual(result.futures_rebalance_reason.tolist(),
                         ["weekly", "none", "extra", "none", "weekly", "liquidation"])
        np.testing.assert_array_equal(result.front, [2, 2, 16, 16, 6, 0])
        np.testing.assert_array_equal(result.second, [3, 3, 5, 5, 7, 0])
        self.assertAlmostEqual(result.extra_hedge_threshold_bbl.iloc[2], 3. * (np.hypot(2000., 3000.) + 1000.) / 2.)
        self.assertGreater(result.delta_norm_before_trade_bbl.iloc[2], result.extra_hedge_threshold_bbl.iloc[2])
        self.assertLess(result.accounting_error.abs().max(), 1e-6)

        with patch("backtest.operational.collar_leg_sensitivities", side_effect=legs):
            reference = run_pchip(dates, dict(contracts=contracts, correlation=.8), spot, {}, quotes,
                                  weekly_futures_hedge=True, weekly_delta_multiple=3.,
                                  extra_rebalance_sessions={dates[1]})
        self.assertEqual(reference.futures_rebalance_reason.tolist(),
                         ["weekly", "extra", "none", "none", "weekly", "liquidation"])
        np.testing.assert_array_equal(reference.front, [2, 3, 3, 3, 6, 0])
        np.testing.assert_array_equal(reference.second, [3, 3, 3, 3, 7, 0])

    def test_terminal_payoff_is_counted_once_as_derivative_value(self):
        result = self.run_scenario([(0, 0), (3, 0)], [60, 60])
        self.assertEqual(result["cash"].iloc[-1], 0)
        self.assertEqual(result["portfolio_value"].iloc[-1], 3000)
        self.assertEqual(result["hedged_pnl"].sum(), 3000)

    def test_nonfinite_valuation_fails_reconciliation(self):
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.run_scenario([(np.nan, 0)], [60])

    def test_accounting_monitor_rejects_inconsistent_pnl(self):
        # Check that the production reconciliation detects an actual mismatch.
        result = pd.DataFrame({"portfolio_value": [0.0, 1000.0],
                               "hedged_pnl": [0.0, 900.0]})
        with self.assertRaisesRegex(ValueError, "riconcilia"):
            check_accounting(result)
