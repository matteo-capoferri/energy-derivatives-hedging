import unittest

import numpy as np
import pandas as pd

from models.simulate_paths import prepare_brownians
from pricing.make_collar_pricer_mm import make_collar_pricer_mm
from pricing.monte_carlo import calculate_collar_strike_mc, make_collar_pricer_mc, prepare_scenarios
from pricing.select_vols import select_vols
from sensitivities.collar_leg_sensitivities import price_deltas_vegas


class MonteCarloTests(unittest.TestCase):
    def test_fixed_iv_price_bumps_leave_only_forward_risk_in_both_pricers(self):
        dates = pd.to_datetime(["2020-01-06", "2021-02-25", "2021-02-26"])
        day = dates[0]
        contracts = ("A", "B")
        spot = pd.DataFrame({"settlement": [60., 64.]}, index=pd.MultiIndex.from_product([[day], contracts]))
        schedule = pd.DataFrame({"date": dates[1:], "future_ticker": contracts})
        smile = {"K": [45., 80.], "IV": [.45, .2]}
        smiles = {contract: {day: smile} for contract in contracts}
        vols = select_vols(69., 60., 64., 62., smile, smile)
        constant = {contract: {day: {"K": [1.], "IV": [vol]}} for contract, vol in zip(contracts, vols)}
        args = dict(Kp=0., Kc=69., DF=1., contracts=contracts, schedule=schedule, correlation=.8,
                    mc_paths=1000, mc_seed=42)
        for pricing in ("mm", "monte-carlo"):
            with self.subTest(pricing=pricing):
                settings = dict(args, pricing_method=pricing)
                sticky = price_deltas_vegas(day, settings, spot, smiles)
                fixed = price_deltas_vegas(day, dict(settings, delta_convention="fixed-iv"), spot, smiles)
                expected = price_deltas_vegas(day, settings, spot, constant)
                np.testing.assert_allclose(fixed[:3], expected[:3], rtol=0, atol=1e-10)
                np.testing.assert_array_equal([fixed[0], *fixed[3:]], [sticky[0], *sticky[3:]])
                self.assertGreater(abs(fixed[1] - sticky[1]), .01)

    def test_seed_and_antithetic_pairs(self):
        steps = [0.2, 0.1]
        first = prepare_brownians(steps, 5, 0.8, 42)
        repeat = prepare_brownians(steps, 5, 0.8, 42)
        for expected, actual in zip(first, repeat):
            np.testing.assert_array_equal(actual, expected)
        for brownian in first[1:]:
            self.assertEqual(brownian.shape, (5, 2))
            np.testing.assert_array_equal(brownian[3:], -brownian[:2])

    def test_zero_cost_strike_matches_daily_pricer_at_issue(self):
        day = pd.Timestamp("2020-01-06")
        contracts = ("A", "B")
        smile = {"K": [20., 100.], "IV": [.3, .3]}
        smiles = {contract: {day: smile} for contract in contracts}
        future = pd.DataFrame({"future_ticker": contracts})
        steps = [0.3, 0.1]
        strike = calculate_collar_strike_mc(60., 64., smiles, day, contracts, future, steps, 70.,
                                           correlation=.8, n_paths=1000, seed=42)
        uses_front = np.array([True, False])
        scenarios = prepare_scenarios(uses_front, steps, 1000, .8, 42)
        settings = dict(Kp=strike, Kc=70., DF=1.)
        price = make_collar_pricer_mc([], uses_front, (60., smile), (64., smile), settings, scenarios)
        self.assertAlmostEqual(price(60., 64.), 0., places=10)

    def test_single_remaining_fixing_is_close_to_analytic_price(self):
        mask, steps = np.array([False]), [0.25]
        smile = {"K": [20., 100.], "IV": [.3, .3]}
        settings = dict(Kp=55., Kc=69., DF=.98, correlation=.8)
        markets = (60., smile), (64., smile)
        scenarios = prepare_scenarios(mask, steps, 60_000, .8, 42)
        mc = make_collar_pricer_mc([], mask, *markets, settings, scenarios)
        analytic = make_collar_pricer_mm([], mask, steps, *markets, settings)
        self.assertAlmostEqual(mc(60., 64.), analytic(60., 64.), delta=.07)

    def test_daily_monte_carlo_outputs_are_reproducible_and_expiry_is_deterministic(self):
        days = pd.to_datetime(["2021-02-24", "2021-02-25", "2021-02-26"])
        contracts = ("A", "B")
        schedule = pd.DataFrame({"date": days, "future_ticker": ["A", "B", "B"]})
        spots = pd.DataFrame({"settlement": 72.}, index=pd.MultiIndex.from_product([days, contracts]))
        smile = {"K": [55., 85.], "IV": [.35, .29]}
        smiles = {contract: {day: smile for day in days} for contract in contracts}
        args = dict(Kp=65., Kc=70., DF=1., contracts=contracts, schedule=schedule,
                    pricing_method="monte-carlo", mc_paths=2500, mc_seed=23)
        initial = price_deltas_vegas(days[0], args, spots, smiles)
        np.testing.assert_array_equal(initial, price_deltas_vegas(days[0], args, spots, smiles))
        self.assertTrue(np.isfinite(initial).all())
        self.assertNotEqual(initial[2], 0.)
        self.assertNotEqual(initial[4], 0.)
        self.assertEqual(price_deltas_vegas(days[-1], args, spots, smiles), (-2., 0., 0., 0., 0.))
