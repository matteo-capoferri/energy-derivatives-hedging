import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from reporting.mark_audit import fixed_book_pnl
from backtest.operational import OPTION_LEGS, run_pchip
from backtest.option_liquidity import quote_availability


class LiquidityAwareTests(unittest.TestCase):
    def test_staged_entry_defers_only_opening_lots_and_preserves_quote_limits(self):
        dates = pd.bdate_range("2020-01-06", periods=6)
        spot = pd.DataFrame({"settlement": 60., "bid": 59.9, "ask": 60.1},
                            index=pd.MultiIndex.from_product([dates, ["F1", "F2"]]))
        raw = pd.DataFrame(dict(date=dates, option_ticker="H", option_type="Put", strike=60.,
                                expiration=pd.Timestamp("2020-03-20"), time_to_expiry_days=74,
                                actual_underlying_ticker="F1", underlying_settlement=60.,
                                settlement_price=4., option_bid=3.9, option_ask=4.1))
        raw.loc[2, "option_bid"] = np.nan
        live_targets = dict(zip(dates, [11., 12., 13., 14., 15., 20.]))

        def greeks(today, *_):
            put = dict(value=0., deltas=np.zeros(2), vegas=np.array([live_targets[today], 0.]),
                       strike=60., strike_may=None)
            call = dict(value=0., deltas=np.zeros(2), vegas=np.zeros(2), strike=None, strike_may=None)
            return dict(put=put, call=call)

        def mark(today, option, _, market, __):
            return pd.Series(dict(market.iloc[0], quote_date=today, mark_source="settlement",
                                  iv_extrapolated=False)), option

        module = "backtest.operational"
        with (patch(f"{module}.collar_leg_sensitivities", side_effect=greeks),
              patch(f"{module}.mark_option", side_effect=mark),
              patch(f"{module}.evaluate_option", return_value=(0., 1.))):
            result = run_pchip(dates, dict(contracts=("F1", "F2")), spot, {}, raw.drop(index=2),
                               marking_quotes=raw, liquidity_aware=True, liquidate=False,
                               barrels=1000, entry_sessions=5)

        self.assertEqual(result.entry_step.tolist(), [1, 2, 3, 4, 5, 0])
        self.assertEqual(result.target_put_quantity.tolist(), [-2, -5, -8, -11, -15, -20])
        self.assertEqual(result.held_put_quantity.tolist(), [-2, -5, -5, -8, -12, -16])
        np.testing.assert_allclose(result.accounting_error, 0.)

    def test_quote_history_excludes_today(self):
        dates = pd.bdate_range("2020-01-06", periods=4)
        quotes = pd.DataFrame({"date": dates[[0, 3]], "option_ticker": "call"})
        np.testing.assert_allclose(quote_availability(quotes, dates)["call"], [1., 1., 2 / 3, .5])

    def test_stale_selection_can_only_reduce_using_current_side(self):
        dates = pd.bdate_range("2020-01-06", periods=5)
        spot = pd.DataFrame({"settlement": 60., "bid": 59.9, "ask": 60.1},
                            index=pd.MultiIndex.from_product([dates, ["F1", "F2"]]))
        raw = pd.DataFrame(dict(date=dates, option_ticker="H", option_type="Call", strike=60.,
                                expiration=pd.Timestamp("2020-03-20"), time_to_expiry_days=74,
                                actual_underlying_ticker="F1", underlying_settlement=60.,
                                settlement_price=4., option_bid=[3.9, 3.9, 3.9, np.nan, 3.9], option_ask=4.1))
        quotes = raw.iloc[:1]
        targets = dict(zip(dates, [5, 3, 4, 0, -2]))

        def greeks(today, *_):
            return {kind: dict(value=0., deltas=np.zeros(2),
                               vegas=np.array([-targets[today], 0.] if kind == "call" else [0., 0.]),
                               strike=60. if kind == "call" else None, strike_may=None)
                    for kind in ("call", "put")}

        def mark(today, option, _, market, __):
            row = pd.Series(dict(market.iloc[0], quote_date=today,
                                 mark_source="settlement", iv_extrapolated=False))
            return row, option

        module = "backtest.operational"
        with (patch(f"{module}.collar_leg_sensitivities", side_effect=greeks),
              patch(f"{module}.mark_option", side_effect=mark),
              patch(f"{module}.evaluate_option", return_value=(0., 1.))):
            result = run_pchip(dates, dict(contracts=("F1", "F2")), spot, {}, quotes,
                               marking_quotes=raw, liquidity_aware=True, liquidate=False, barrels=1000)
        self.assertEqual(result.held_call_quantity.tolist(), [5, 3, 3, 3, 0])
        self.assertEqual(result.call_raw_reduction_lots.tolist(), [0, 2, 0, 0, 3])
        self.assertAlmostEqual(result.at[dates[1], "option_execution_pnl"], -200.)
        np.testing.assert_allclose(result.accounting_error, 0.)

    def test_fixed_fills_revalue_open_marks_and_carry_interest(self):
        index = pd.bdate_range("2020-01-06", periods=3)
        tape = pd.DataFrame({f"held_{leg}_mark_source": None for leg in OPTION_LEGS}, index=index)
        tape = tape.assign(hedged_pnl=0., held_call_mark_source=["model", "model", None],
                           held_call_ticker=["H", "H", None], held_call_quantity=[2, 1, 0],
                           call_model_price=[4., 4., np.nan], call_model_extrapolated=False,
                           call_model_intrinsic=0., call_model_upper=60.)
        growth = pd.Series([1., 1.01, 1.01], index=index)
        stressed = fixed_book_pnl(tape, ({False: .10},), 1000, growth, event_cash_index=None)
        np.testing.assert_allclose(stressed, [200., -98., -98.98])
