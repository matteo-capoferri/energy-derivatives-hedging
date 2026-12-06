import unittest

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from backtest.option_marks import mark_option, model_option_quote, mark_diagnostics
from models.black76 import black_76
from reporting.mark_audit import settlement_errors


class OptionMarkTests(unittest.TestCase):
    def setUp(self):
        self.today = pd.Timestamp('2021-01-04')
        self.expiry = self.today + pd.Timedelta(days=90)
        self.spot = pd.DataFrame({'settlement': [60.]},
            index=pd.MultiIndex.from_tuples([(self.today, 'A')]))
        self.quotes = pd.DataFrame([
            dict(date=self.today, option_ticker=f'C{k}', actual_underlying_ticker='A',
                 expiration=self.expiry, option_type='Call', strike=k,
                 underlying_settlement=60., time_to_expiry_days=90,
                 settlement_price=black_76(60., k, 90/365, .3, 'Call'),
                 option_bid=1., option_ask=2.) for k in (50., 60., 70.)
        ])
        self.option = self.quotes.iloc[1].copy()
        self.peers = self.quotes.drop(index=1)

    def test_hidden_settlement_recovered_without_own_observation(self):
        mark, greek = mark_option(self.today, self.option, self.peers, self.peers, self.spot)
        self.assertAlmostEqual(mark.settlement_price, self.option.settlement_price, places=9)
        self.assertEqual(mark.mark_source, 'model')
        self.assertEqual(mark.iv_date, self.today)
        self.assertFalse(mark.iv_extrapolated)
        self.assertTrue(pd.isna(mark.option_bid) and pd.isna(mark.option_ask))
        self.assertTrue(pd.isna(mark.quote_date))
        self.assertAlmostEqual(greek.mark_iv, .3)

    def test_raw_settlement_wins_even_when_not_in_iv_sample(self):
        raw = self.quotes.copy()
        raw.loc[1, 'settlement_price'] = 0.
        raw.loc[1, 'option_ask'] = np.nan
        mark, _ = mark_option(self.today, self.option, self.peers, raw, self.spot)
        self.assertEqual(mark.settlement_price, 0.)
        self.assertEqual(mark.mark_source, 'settlement')
        self.assertTrue(pd.isna(mark.option_ask))

    def test_future_rows_cannot_change_model_mark(self):
        expected = model_option_quote(self.today, self.option, self.peers, self.spot)
        future = self.quotes.assign(date=self.today + pd.Timedelta(days=1), settlement_price=30.)
        actual = model_option_quote(self.today, self.option,
                                    pd.concat([self.peers, future]), self.spot)
        self.assertEqual(actual.settlement_price, expected.settlement_price)

    def test_missing_contemporary_or_matching_expiry_smile_fails(self):
        for peers in (self.peers.assign(date=self.today-pd.Timedelta(days=1)),
                      self.peers.assign(expiration=self.expiry+pd.Timedelta(days=30))):
            with self.assertRaisesRegex(ValueError, 'smile corrente insufficiente'):
                model_option_quote(self.today, self.option, peers, self.spot)

    def test_extrapolation_flag_and_current_future_response(self):
        wing = self.option.copy()
        wing['strike'] = 80.
        first = model_option_quote(self.today, wing, self.peers, self.spot)
        moved = self.spot.assign(settlement=65.)
        second = model_option_quote(self.today, wing, self.peers, moved)
        self.assertTrue(first.iv_extrapolated)
        self.assertGreater(second.settlement_price, first.settlement_price)

    def test_curved_peer_smile_uses_pchip_inside_and_flat_tails(self):
        strikes = [50., 60., 70.]
        vols = [.2, .45, .35]
        quotes = self.quotes.assign(settlement_price=[
            black_76(60., strike, 90/365, vol, 'Call') for strike, vol in zip(strikes, vols)
        ])
        option = self.option.copy()
        option['option_ticker'] = 'target'
        spline = PchipInterpolator(strikes, vols)
        for strike, expected, outside in ((55., float(spline(55.)), False),
                                          (45., vols[0], True), (80., vols[-1], True)):
            with self.subTest(strike=strike):
                option['strike'] = strike
                modeled = model_option_quote(self.today, option, quotes, self.spot)
                self.assertAlmostEqual(modeled.mark_iv, expected)
                self.assertEqual(modeled.iv_extrapolated, outside)

    def test_expiry_and_conflicting_current_quotes_fail(self):
        with self.assertRaisesRegex(ValueError, 'scadenza'):
            mark_option(self.expiry, self.option, self.peers, self.peers, self.spot)
        raw = pd.concat([self.quotes, self.quotes.iloc[[1]].assign(option_ask=3.)])
        with self.assertRaisesRegex(ValueError, 'ambigue'):
            mark_option(self.today, self.option, self.quotes, raw, self.spot)

    def test_closed_position_still_in_diagnostics(self):
        mark, _ = mark_option(self.today, self.option, self.peers, self.peers, self.spot)
        result = mark_diagnostics({'C60.0': mark}, {'put': 'C60.0'}, {'put': None})
        self.assertEqual(result['model_option_marks'], 1)

    def test_audit_hides_target_before_measuring_error(self):
        tomorrow = self.today + pd.Timedelta(days=1)
        second = self.quotes.copy()
        second['date'] = tomorrow
        second['time_to_expiry_days'] = 89
        second['settlement_price'] = [black_76(60., k, 89/365, .3, 'Call') for k in second.strike]
        quotes = pd.concat([self.quotes, second], ignore_index=True)
        raw = quotes.copy()
        # Deliberately corrupt the target: the model must still use its neighbours.
        raw.loc[(raw.option_ticker == 'C60.0') & (raw.date == tomorrow), 'settlement_price'] += 1.
        spot = pd.concat([self.spot, pd.DataFrame({'settlement': [60.]},
                         index=pd.MultiIndex.from_tuples([(tomorrow, 'A')]))])
        days = pd.DataFrame(index=[self.today, tomorrow])
        errors = settlement_errors(days, spot, raw, quotes, ('A', 'B'))
        np.testing.assert_allclose(errors[False], [0., 1.], atol=1e-9)
