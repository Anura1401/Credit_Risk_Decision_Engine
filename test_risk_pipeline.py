import unittest

import numpy as np
import pandas as pd

from risk_pipeline import engineer, split_dates, train, policy_grid
from scoring_engine import score_single_applicant


def sample():
    rows = []
    for i in range(60):
        row = dict(disbursed_amount=40000 + i, asset_cost=60000, ltv=78,
                   Aadhar_flag=1, PAN_flag=0, VoterID_flag=0, State_ID=1 + i % 3,
                   DisbursalDate=f'{1+i//4:02}-10-18', loan_default=int(i % 5 == 0))
        row.update({'Employment.Type': 'Salaried', 'Date.of.Birth': '10-01-90',
                    'PERFORM_CNS.SCORE': 736, 'AVERAGE.ACCT.AGE': '1yrs 0mon',
                    'CREDIT.HISTORY.LENGTH': '2yrs 0mon'})
        for prefix in ['PRI', 'SEC']:
            for field in ['CURRENT.BALANCE','SANCTIONED.AMOUNT','DISBURSED.AMOUNT',
                          'ACTIVE.ACCTS','OVERDUE.ACCTS']:
                row[prefix+'.'+field] = 0
        for key in ['PRIMARY.INSTAL.AMT','SEC.INSTAL.AMT','NO.OF_INQUIRIES',
                    'DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS','NEW.ACCTS.IN.LAST.SIX.MONTHS']:
            row[key] = 0
        rows.append(row)
    return pd.DataFrame(rows)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.raw = sample()
        self.model, self.test = train(self.raw)

    def test_dates_and_scaler(self):
        df = engineer(self.raw)
        a,b,c = split_dates(df)
        self.assertLess(df.loc[a].parsed_disbursal.max(), df.loc[b].parsed_disbursal.min())
        self.assertLess(df.loc[b].parsed_disbursal.max(), df.loc[c].parsed_disbursal.min())
        self.assertEqual(self.model.scaler.mean_[0], df.loc[a].disbursed_amount.mean())

    def test_parity(self):
        for idx, pd_batch in self.test.calibrated_pd.items():
            row = self.raw.drop(columns='loan_default').loc[idx].to_dict()
            result = score_single_applicant(row, model=self.model)
            self.assertAlmostEqual(result['credit_risk_assessment']['calibrated_pd'], pd_batch, places=12)

    def test_test_labels(self):
        self.raw.loc[self.test.index, 'loan_default'] ^= 1
        _, other = train(self.raw)
        np.testing.assert_allclose(other.calibrated_pd, self.test.calibrated_pd)

    def test_categories(self):
        self.raw.loc[0:2,'ltv'] = [60, 80, 100]
        df = engineer(self.raw)
        self.assertEqual(df.ltv_band[:3].tolist(), ['60-80%', '80-90%', '90-100%'])
        self.assertEqual(df.bureau_score_band.iloc[0], 'Low Risk (736-900)')
        self.assertNotIn('State_ID', self.model.columns)
        self.assertIn('state_2', self.model.columns)
        self.raw['State_ID'] = 99
        self.assertEqual(self.model.matrix(self.raw).filter(regex='^state_').sum().sum(), 0)

    def test_removed_fields_are_optional(self):
        trimmed = self.raw.drop(columns=[
            'Aadhar_flag', 'PAN_flag', 'VoterID_flag', 'SEC.CURRENT.BALANCE',
            'SEC.INSTAL.AMT', 'NEW.ACCTS.IN.LAST.SIX.MONTHS'
        ])
        other, _ = train(trimmed)
        np.testing.assert_allclose(self.model.predict(self.raw), other.predict(trimmed))
        for removed in ['overdue_to_active_ratio_scaled', 'has_overdue_with_zero_active',
                        'PRI_has_negative_balance', 'SEC_has_negative_balance']:
            self.assertNotIn(removed, other.columns)

    def test_signed_gap_and_raw_exposure(self):
        self.raw.loc[0, 'PRI.DISBURSED.AMOUNT'] = 100
        df = engineer(self.raw)
        self.assertAlmostEqual(df.loc[0, 'log_total_sanc_disb_gap'], -np.log1p(100))
        self.assertEqual(df.loc[1, 'log_total_sanc_disb_gap'], 0)
        self.assertEqual(df.loc[0, 'disbursed_amount'], 40000)

    def test_policy(self):
        grid = policy_grid(self.test)
        self.assertTrue(grid.Approved_Count.is_monotonic_increasing)
        self.assertTrue(grid.loc[grid.Approved_Count == 0,'Realized_Default_Rate'].isna().all())
