"""Shared LTFS feature contract for policy simulation and individual scoring."""
from dataclasses import dataclass
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def parse_duration_to_months(s):
    if pd.isnull(s): return 0
    match = re.match(r'(\d+)yrs\s*(\d+)mon', str(s).strip())
    return int(match.group(1))*12 + int(match.group(2)) if match else 0

def parse_dob(d_str):
    if pd.isnull(d_str): return pd.NaT
    parts = d_str.strip().split('-')
    day, month, year = int(parts[0]), int(parts[1]), int(parts[2])
    return pd.Timestamp(year=year if year >= 100 else (2000+year if year<=18 else 1900+year), month=month, day=day)

def parse_disbursal(d_str):
    if pd.isnull(d_str): return pd.NaT
    parts = d_str.strip().split('-')
    day, month, year = int(parts[0]), int(parts[1]), int(parts[2])
    return pd.Timestamp(year=2000+year if year<100 else year, month=month, day=day)


def assign_bureau_band(row):
    score = row['PERFORM_CNS.SCORE']
    desc = str(row['PERFORM_CNS.SCORE.DESCRIPTION']).strip()
    if score == 0 or 'No Bureau History' in desc: return 'New to Credit'
    elif 11 <= score <= 18 or 'Not Scored' in desc: return 'Not Scored'
    elif 300 <= score <= 520: return 'Very High Risk (300-520)'
    elif 521 <= score <= 630: return 'High Risk (521-630)'
    elif 631 <= score <= 735: return 'Medium Risk (631-735)'
    elif 736 <= score <= 900: return 'Low Risk (736-900)'
    else: return 'Not Scored'


# Compress long tails without changing the raw amounts used for exposure.
log_features = [
    'PRI_CURRENT_BALANCE_floored', 'total_sanc_disb_gap',
    'credit_history_len_months', 'avg_acct_age_months', 'NO.OF_INQUIRIES',
    'PRIMARY.INSTAL.AMT', 'DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS',
    'total_active_accts', 'total_overdue_accts'
]
continuous_features = [
    'disbursed_amount', 'asset_cost', 'ltv', 'age_at_disbursal',
    *['log_' + name for name in log_features]
]
binary_flags = ['has_negative_sanc_disb_gap', 'has_zero_sanc_pos_disb',
                'has_zero_active_accts']


def engineer(raw):
    df = raw.copy()
    if not df['ltv'].between(0, 100).all():
        raise ValueError("LTV must be between 0 and 100 percent")
    if df['State_ID'].isna().any():
        raise ValueError("Missing State_ID")
    df['State_ID'] = df['State_ID'].astype(int)
    if 'PERFORM_CNS.SCORE.DESCRIPTION' not in df:
        df['PERFORM_CNS.SCORE.DESCRIPTION'] = ''
    df['parsed_disbursal'] = df['DisbursalDate'].apply(parse_disbursal)
    df['parsed_dob'] = df['Date.of.Birth'].apply(parse_dob)
    df['avg_acct_age_months'] = df['AVERAGE.ACCT.AGE'].apply(parse_duration_to_months)
    df['credit_history_len_months'] = df['CREDIT.HISTORY.LENGTH'].apply(parse_duration_to_months)
    df['age_at_disbursal'] = (df['parsed_disbursal'] - df['parsed_dob']).dt.days / 365.25

    df['PRI_CURRENT_BALANCE_floored'] = df['PRI.CURRENT.BALANCE'].clip(lower=0)
    df['PRI_SANCTIONED_floored'] = df['PRI.SANCTIONED.AMOUNT'].clip(lower=0)
    df['PRI_DISBURSED_floored'] = df['PRI.DISBURSED.AMOUNT'].clip(lower=0)
    df['SEC_SANCTIONED_floored'] = df['SEC.SANCTIONED.AMOUNT'].clip(lower=0)
    df['SEC_DISBURSED_floored'] = df['SEC.DISBURSED.AMOUNT'].clip(lower=0)

    df['pri_sanc_disb_gap'] = df['PRI_SANCTIONED_floored'] - df['PRI_DISBURSED_floored']
    df['sec_sanc_disb_gap'] = df['SEC_SANCTIONED_floored'] - df['SEC_DISBURSED_floored']
    df['total_sanc_disb_gap'] = df['pri_sanc_disb_gap'] + df['sec_sanc_disb_gap']
    df['has_negative_sanc_disb_gap'] = (df['total_sanc_disb_gap'] < 0).astype(int)
    df['has_zero_sanc_pos_disb'] = (
        ((df['PRI.SANCTIONED.AMOUNT'] == 0) & (df['PRI.DISBURSED.AMOUNT'] > 0)) |
        ((df['SEC.SANCTIONED.AMOUNT'] == 0) & (df['SEC.DISBURSED.AMOUNT'] > 0))
    ).astype(int)

    total_active = df['PRI.ACTIVE.ACCTS'] + df['SEC.ACTIVE.ACCTS']
    total_overdue = df['PRI.OVERDUE.ACCTS'] + df['SEC.OVERDUE.ACCTS']
    df['total_active_accts'] = total_active
    df['total_overdue_accts'] = total_overdue
    df['has_zero_active_accts'] = (total_active == 0).astype(int)

    for name in log_features:
        values = df[name].astype(float)
        df['log_' + name] = np.sign(values) * np.log1p(values.abs())

    df['bureau_score_band'] = df.apply(assign_bureau_band, axis=1)
    ltv_bins = [0, 60, 80, 90, np.inf]
    ltv_labels = ['<60%', '60-80%', '80-90%', '90-100%']
    df['ltv_band'] = pd.cut(df['ltv'], bins=ltv_bins, labels=ltv_labels, right=False).astype(str)
    df['Employment_Type_clean'] = df['Employment.Type'].fillna('Unknown')
    return df


def split_dates(df):
    """Keep complete disbursal days together, approximating 70/15/15 by row count."""
    dates = df['parsed_disbursal']
    if dates.isna().any() or dates.nunique() < 3:
        raise ValueError("Need three or more valid disbursal dates")
    counts = dates.value_counts().sort_index().cumsum().to_numpy()
    i = np.argmin(abs(counts[:-2] - len(df) * .70))
    j = i + 1 + np.argmin(abs(counts[i+1:-1] - len(df) * .85))
    ordered = df.sort_values('parsed_disbursal', kind='stable')
    return np.split(ordered.index.to_numpy(), [counts[i], counts[j]])


def build_lr_features(data_df, scaler):
    scaled_cont = pd.DataFrame(scaler.transform(data_df[continuous_features]), columns=[f'{c}_scaled' for c in continuous_features], index=data_df.index)
    bureau_ohe = pd.get_dummies(data_df['bureau_score_band'], prefix='bureau', dtype=int).drop(columns=['bureau_Low Risk (736-900)'], errors='ignore')
    ltv_ohe = pd.get_dummies(data_df['ltv_band'], prefix='ltv', dtype=int).drop(columns=['ltv_<60%'], errors='ignore')
    emp_ohe = pd.get_dummies(data_df['Employment_Type_clean'], prefix='emp', dtype=int).drop(columns=['emp_Salaried'], errors='ignore')
    state_ohe = pd.get_dummies(data_df['State_ID'], prefix='state', dtype=int)
    flags = data_df[binary_flags]
    return pd.concat([scaled_cont, flags, bureau_ohe, ltv_ohe, emp_ohe, state_ohe], axis=1)


@dataclass
class RiskModel:
    scaler: StandardScaler
    columns: list
    lr: LogisticRegression
    platt: LogisticRegression

    def matrix(self, raw):
        return build_lr_features(engineer(raw), self.scaler).reindex(columns=self.columns, fill_value=0)

    def predict(self, raw):
        return self.score_features(engineer(raw))

    def score_features(self, df):
        matrix = build_lr_features(df, self.scaler).reindex(columns=self.columns, fill_value=0)
        scores = self.lr.predict_proba(matrix)[:, 1]
        return self.platt.predict_proba(scores.reshape(-1, 1))[:, 1]


def train(raw, *, return_validation=False):
    df = engineer(raw.reset_index(drop=True))
    train_df, val_df, test_df = (df.loc[idx].copy() for idx in split_dates(df))
    model = fit_period(train_df, val_df)
    test_df['calibrated_pd'] = model.score_features(test_df)
    test_df['ead'] = test_df['disbursed_amount']
    if return_validation:
        val_df['calibrated_pd'] = model.score_features(val_df)
        return model, test_df, val_df
    return model, test_df


def fit_period(train_df, val_df):
    if train_df.parsed_disbursal.max() >= val_df.parsed_disbursal.min():
        raise ValueError("Training and calibration dates overlap")
    scaler = StandardScaler().fit(train_df[continuous_features])
    x = build_lr_features(train_df, scaler)
    val = build_lr_features(val_df, scaler).reindex(columns=x.columns, fill_value=0)
    lr = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    lr.fit(x, train_df['loan_default'])
    scores = lr.predict_proba(val)[:, 1]
    platt = LogisticRegression(C=1e5).fit(scores.reshape(-1, 1), val_df['loan_default'])
    return RiskModel(scaler, x.columns.tolist(), lr, platt)


def policy_grid(test_df):
    cutoffs_pct = list(range(1, 21)) + [22, 25, 28, 30, 32, 34, 35, 36, 38, 40, 45, 50]
    policy_results = []

    for c in cutoffs_pct:
        cutoff_val = c / 100.0
        approved_mask = test_df['calibrated_pd'] <= cutoff_val
        n_app = approved_mask.sum()
        app_rate = (n_app / len(test_df)) * 100
    
        if n_app > 0:
            realized_def_rate = test_df.loc[approved_mask, 'loan_default'].mean() * 100
            approved_ead = test_df.loc[approved_mask, 'ead'].sum()
    
            # Expected Loss under 3 LGD scenarios on approved portfolio
            el_opt = (test_df.loc[approved_mask, 'calibrated_pd'] * 0.30 * test_df.loc[approved_mask, 'ead']).sum()
            el_base = (test_df.loc[approved_mask, 'calibrated_pd'] * 0.50 * test_df.loc[approved_mask, 'ead']).sum()
            el_str = (test_df.loc[approved_mask, 'calibrated_pd'] * 0.65 * test_df.loc[approved_mask, 'ead']).sum()
    
            el_rate_base = (el_base / approved_ead) * 100
        else:
            realized_def_rate = np.nan
            approved_ead = 0.0
            el_opt, el_base, el_str, el_rate_base = 0.0, 0.0, 0.0, 0.0
    
        policy_results.append({
            'Cutoff_Pct': c,
            'Cutoff_PD': f'{c}%',
            'Approved_Count': n_app,
            'Approval_Rate': app_rate,
            'Realized_Default_Rate': realized_def_rate,
            'Approved_EAD_Cr': approved_ead / 1e7,
            'EL_Optimistic_Cr': el_opt / 1e7,
            'EL_Base_Cr': el_base / 1e7,
            'EL_Stressed_Cr': el_str / 1e7,
            'EL_Base_Rate_Pct': el_rate_base
        })
    return pd.DataFrame(policy_results)
