import unittest
from dataclasses import replace
import numpy as np
import pandas as pd
from economics import Terms, assess, evaluate, policy, portfolio, schedule, scenarios
from drift import mix_shift, rolling
from test_risk_pipeline import sample


class EconomicsTests(unittest.TestCase):
    def test_one_payment(self):
        # 1000 out today, 1010 on success, 500 on loss with 10% probability.
        t = Terms(rate=.12, funding=0, months=1, recovery_month=1, cost=0)
        result = evaluate(1000, .2, t)
        self.assertAlmostEqual(result['npv'], -41)
        self.assertAlmostEqual(result['break_even'], 10/255)

    def test_discounting(self):
        for t in [Terms(), Terms(months=2, recovery_month=8), Terms(rate=0, funding=0)]:
            for case in scenarios(t).values():
                v = evaluate(80000, .24, case)
                flows = schedule(80000, .24, case)
                self.assertAlmostEqual(flows['Discounted cash'].sum(), v['npv'])
                self.assertAlmostEqual(flows.Principal.sum(), 80000)
                self.assertAlmostEqual(flows.Balance.iloc[-1], 0)

    def test_policy(self):
        t = Terms(risk_cap=1.)
        cutoff = evaluate(80000, 0, t)['break_even']
        self.assertEqual(assess(80000, cutoff, Terms())['decision'], 'Decline')
        self.assertEqual(assess(80000, cutoff, t)['decision'], 'Review')
        self.assertEqual(assess(80000, 0, t)['decision'], 'Approve')
        self.assertEqual(assess(80000, .4, t)['decision'], 'Decline')
        self.assertEqual(assess(80000, .1, replace(t, risk_cap=.05))['decision'], 'Decline')
        self.assertIsNone(assess(80000, 0, replace(t, loss_if_event=0))['break_even_event'])

    def test_fixed_pools(self):
        a = np.array([30000, 50000, 80000, 90000])
        p = np.array([0, .1, .2, .9])
        pools = portfolio(a, p, Terms())
        np.testing.assert_allclose(pools.iloc[0], pools.iloc[1:].sum())
        _, cases = policy(a, p, Terms())
        self.assertTrue(np.all(cases['Severe']['npv'] <= cases['Base']['npv']))
        self.assertEqual(cases['Severe']['event'][-1], 1.)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            Terms(lgd=1.3)
        with self.assertRaises(ValueError):
            evaluate(-100, .1, Terms())

    def test_mix(self):
        a = pd.DataFrame(dict(group=['a','a','b'], loan_default=[0,0,1], calibrated_pd=[.2]*3))
        b = a.iloc[[0,2,2]]
        result = mix_shift(a,b,'group')
        self.assertAlmostEqual(result['mix_pp'],100/3)
        self.assertEqual(result['within_pp'],0)

    def test_rolling_no_future_labels(self):
        raw = pd.concat([sample()]*4,ignore_index=True)
        raw['DisbursalDate'] = pd.date_range('2018-07-01',periods=60).repeat(4).strftime('%d-%m-%y')
        original = rolling(raw)
        raw.loc[raw.index[-28:], 'loan_default'] ^= 1
        pd.testing.assert_frame_equal(original.iloc[:-1], rolling(raw).iloc[:-1])
