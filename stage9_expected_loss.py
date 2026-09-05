import pandas as pd
import numpy as np
import re
import os
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

df = pd.read_csv('train_LTFS.csv')

def parse_duration_to_months(s):
    if pd.isnull(s): return 0
    match = re.match(r'(\d+)yrs\s*(\d+)mon', str(s).strip())
    return int(match.group(1))*12 + int(match.group(2)) if match else 0

def parse_dob(d_str):
    if pd.isnull(d_str): return pd.NaT
    parts = d_str.strip().split('-')
    day, month, year = int(parts[0]), int(parts[1]), int(parts[2])
    return pd.Timestamp(year=2000+year if year<=18 else 1900+year, month=month, day=day)

def parse_disbursal(d_str):
    if pd.isnull(d_str): return pd.NaT
    parts = d_str.strip().split('-')
    day, month, year = int(parts[0]), int(parts[1]), int(parts[2])
    return pd.Timestamp(year=2000+year if year<100 else year, month=month, day=day)

df['parsed_disbursal'] = df['DisbursalDate'].apply(parse_disbursal)
df['parsed_dob'] = df['Date.of.Birth'].apply(parse_dob)
df['avg_acct_age_months'] = df['AVERAGE.ACCT.AGE'].apply(parse_duration_to_months)
df['credit_history_len_months'] = df['CREDIT.HISTORY.LENGTH'].apply(parse_duration_to_months)
df['age_at_disbursal'] = (df['parsed_disbursal'] - df['parsed_dob']).dt.days / 365.25

df['PRI_has_negative_balance'] = (df['PRI.CURRENT.BALANCE'] < 0).astype(int)
df['SEC_has_negative_balance'] = (df['SEC.CURRENT.BALANCE'] < 0).astype(int)
df['PRI_CURRENT_BALANCE_floored'] = df['PRI.CURRENT.BALANCE'].clip(lower=0)
df['SEC_CURRENT_BALANCE_floored'] = df['SEC.CURRENT.BALANCE'].clip(lower=0)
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
df['has_overdue_with_zero_active'] = ((total_active == 0) & (total_overdue > 0)).astype(int)
df['overdue_to_active_ratio'] = np.where(total_active > 0, total_overdue / total_active, 0.0)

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

df['bureau_score_band'] = df.apply(assign_bureau_band, axis=1)
ltv_bins = [0, 60, 80, 90, 100]
ltv_labels = ['<60%', '60-80%', '80-90%', '>90%']
df['ltv_band'] = pd.cut(df['ltv'], bins=ltv_bins, labels=ltv_labels, right=False).astype(str)
df['Employment_Type_clean'] = df['Employment.Type'].fillna('Unknown')

df = df.sort_values(by=['parsed_disbursal', 'UniqueID']).reset_index(drop=True)
n_total = len(df)
n_train = int(np.floor(0.70 * n_total))
n_val = int(np.floor(0.15 * n_total))
train_df = df.iloc[:n_train].copy()
val_df = df.iloc[n_train:n_train+n_val].copy()
test_df = df.iloc[n_train+n_val:].copy()

y_train = train_df['loan_default'].values
y_val = val_df['loan_default'].values
y_test = test_df['loan_default'].values

continuous_features = [
    'disbursed_amount', 'asset_cost', 'ltv', 'age_at_disbursal',
    'PRI_CURRENT_BALANCE_floored', 'SEC_CURRENT_BALANCE_floored',
    'total_sanc_disb_gap', 'overdue_to_active_ratio',
    'credit_history_len_months', 'avg_acct_age_months',
    'NO.OF_INQUIRIES', 'PRIMARY.INSTAL.AMT', 'SEC.INSTAL.AMT',
    'DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS', 'NEW.ACCTS.IN.LAST.SIX.MONTHS',
    'total_active_accts', 'total_overdue_accts'
]
binary_flags = [
    'Aadhar_flag', 'PAN_flag', 'VoterID_flag',
    'PRI_has_negative_balance', 'SEC_has_negative_balance',
    'has_negative_sanc_disb_gap', 'has_zero_sanc_pos_disb',
    'has_zero_active_accts', 'has_overdue_with_zero_active'
]

scaler = StandardScaler()
scaler.fit(train_df[continuous_features])

def build_lr_features(data_df):
    scaled_cont = pd.DataFrame(scaler.transform(data_df[continuous_features]), columns=[f'{c}_scaled' for c in continuous_features], index=data_df.index)
    bureau_ohe = pd.get_dummies(data_df['bureau_score_band'], prefix='bureau', dtype=int).drop(columns=['bureau_Low Risk (736-900)'], errors='ignore')
    ltv_ohe = pd.get_dummies(data_df['ltv_band'], prefix='ltv', dtype=int).drop(columns=['ltv_<60%'], errors='ignore')
    emp_ohe = pd.get_dummies(data_df['Employment_Type_clean'], prefix='emp', dtype=int).drop(columns=['emp_Salaried'], errors='ignore')
    state_ohe = pd.get_dummies(data_df['State_ID'], prefix='state', dtype=int).drop(columns=['state_1'], errors='ignore')
    flags = data_df[binary_flags]
    return pd.concat([scaled_cont, flags, bureau_ohe, ltv_ohe, emp_ohe, state_ohe], axis=1)

X_train_lr = build_lr_features(train_df)
train_lr_cols = X_train_lr.columns.tolist()
X_val_lr = build_lr_features(val_df).reindex(columns=train_lr_cols, fill_value=0)
X_test_lr = build_lr_features(test_df).reindex(columns=train_lr_cols, fill_value=0)

lr_model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42, C=1.0)
lr_model.fit(X_train_lr, y_train)

raw_p_val = lr_model.predict_proba(X_val_lr)[:, 1]
raw_p_test = lr_model.predict_proba(X_test_lr)[:, 1]

# Platt calibration fitted on Validation set
platt = LogisticRegression(C=1e5, solver='lbfgs')
platt.fit(raw_p_val.reshape(-1, 1), y_val)

calibrated_pd_test = platt.predict_proba(raw_p_test.reshape(-1, 1))[:, 1]
test_df['calibrated_pd'] = calibrated_pd_test

# Fixed LGD scenario assumptions (CRISIL/RBI retail auto recovery ranges)
LGD_OPTIMISTIC = 0.30
LGD_BASE       = 0.50
LGD_STRESSED   = 0.65

# EAD Proxy
test_df['ead'] = test_df['disbursed_amount']

# Calculate Expected Loss per applicant across scenarios
test_df['el_optimistic'] = test_df['calibrated_pd'] * LGD_OPTIMISTIC * test_df['ead']
test_df['el_base']       = test_df['calibrated_pd'] * LGD_BASE       * test_df['ead']
test_df['el_stressed']   = test_df['calibrated_pd'] * LGD_STRESSED   * test_df['ead']

def assign_risk_segment(pd_val):
    if pd_val < 0.15: return 'Low Risk (Prime)'
    elif pd_val < 0.25: return 'Medium Risk (Near-Prime)'
    else: return 'High Risk (Sub-Prime)'

test_df['risk_segment'] = test_df['calibrated_pd'].apply(assign_risk_segment)

tot_ead = test_df['ead'].sum()
tot_el_opt = test_df['el_optimistic'].sum()
tot_el_base = test_df['el_base'].sum()
tot_el_str = test_df['el_stressed'].sum()

print('================================================================================')
print('STAGE 9: EXPECTED LOSS FRAMEWORK & LGD/EAD ANCHORING (TEST PORTFOLIO: N = 34,974)')
print('================================================================================')
print('EAD Proxy Assumption:  disbursed_amount (Total Test Principal: INR %d)' % tot_ead)
print('LGD Scenarios Applied: Optimistic = 30%, Base Case = 50%, Stressed = 65%')
print('Citation Anchor:       CRISIL / ICRA rating commentary & RBI Financial Stability Reports on Indian retail auto NPA recovery (35%-70% recovery bounds).\n')

print('--- 1. PORTFOLIO-LEVEL EXPECTED LOSS TOTALS (TEST SET) ---')
print(f"Total Test Portfolio Principal (EAD):   INR {tot_ead:,} (INR {tot_ead/1e7:.2f} Cr)")
print(f"Optimistic Expected Loss (LGD = 30%):   INR {int(tot_el_opt):,} (INR {tot_el_opt/1e7:.2f} Cr) | {tot_el_opt/tot_ead*100:.2f}% of Portfolio")
print(f"Base Case Expected Loss  (LGD = 50%):   INR {int(tot_el_base):,} (INR {tot_el_base/1e7:.2f} Cr) | {tot_el_base/tot_ead*100:.2f}% of Portfolio")
print(f"Stressed Expected Loss   (LGD = 65%):   INR {int(tot_el_str):,} (INR {tot_el_str/1e7:.2f} Cr) | {tot_el_str/tot_ead*100:.2f}% of Portfolio")
print(f"Expected Loss Range:                    INR {tot_el_opt/1e7:.2f} Cr – INR {tot_el_str/1e7:.2f} Cr")

print('\n--- 2. PER-APPLICANT EXPECTED LOSS SUMMARY BY RISK SEGMENT ---')
segment_summary = test_df.groupby('risk_segment').agg(
    Applicants=('UniqueID', 'count'),
    Mean_Calibrated_PD=('calibrated_pd', lambda x: '%.2f%%' % (x.mean()*100)),
    Mean_EAD=('ead', lambda x: 'INR %s' % f'{int(x.mean()):,}'),
    Mean_EL_Optimistic=('el_optimistic', lambda x: 'INR %s' % f'{int(x.mean()):,}'),
    Mean_EL_Base=('el_base', lambda x: 'INR %s' % f'{int(x.mean()):,}'),
    Mean_EL_Stressed=('el_stressed', lambda x: 'INR %s' % f'{int(x.mean()):,}')
).reset_index()
print(segment_summary.to_string(index=False))

print('\n--- 3. SAMPLE INDIVIDUAL APPLICANTS (ILLUSTRATIVE DECISION EXAMPLES) ---')
sample_applicants = test_df.sample(n=5, random_state=42)[['UniqueID', 'bureau_score_band', 'ltv', 'disbursed_amount', 'calibrated_pd', 'risk_segment', 'el_optimistic', 'el_base', 'el_stressed']]
sample_display = []
for idx, r in sample_applicants.iterrows():
    disb_str = f"{int(r['disbursed_amount']):,}"
    opt_str = f"{int(r['el_optimistic']):,}"
    str_str = f"{int(r['el_stressed']):,}"
    base_str = f"{int(r['el_base']):,}"
    sample_display.append({
        'Applicant_ID': r['UniqueID'],
        'Bureau_Tier': r['bureau_score_band'],
        'LTV': '%.1f%%' % r['ltv'],
        'EAD (Principal)': 'INR ' + disb_str,
        'Calibrated_PD': '%.2f%%' % (r['calibrated_pd']*100),
        'Risk_Segment': r['risk_segment'],
        'Expected_Loss_Range': 'INR %s – INR %s (Base: INR %s)' % (opt_str, str_str, base_str)
    })
print(pd.DataFrame(sample_display).to_string(index=False))
