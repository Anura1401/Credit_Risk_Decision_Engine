import sys, os
sys.path.append(os.path.abspath('.'))
import pandas as pd
import numpy as np
import re
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Load and prepare data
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

df['ltv_band'] = pd.cut(
    df['ltv'],
    bins=[-np.inf, 50, 65, 75, 85, np.inf],
    labels=['LTV_le_50', 'LTV_50_65', 'LTV_65_75', 'LTV_75_85', 'LTV_gt_85']
)

df['bureau_score_band'] = pd.cut(
    df['PERFORM_CNS.SCORE'],
    bins=[-np.inf, 0, 300, 600, 750, np.inf],
    labels=['No_Score_0', 'Subprime_1_300', 'NearPrime_301_600', 'Prime_601_750', 'SuperPrime_751plus']
)

drop_cols = [
    'UniqueID', 'branch_id', 'supplier_id', 'Current_pincode_ID',
    'Date.of.Birth', 'DisbursalDate', 'Employee_code_ID',
    'MobileNo_Avl_Flag', 'Driving_flag', 'Passport_flag',
    'AVERAGE.ACCT.AGE', 'CREDIT.HISTORY.LENGTH',
    'PERFORM_CNS.SCORE.DESCRIPTION', 'parsed_dob',
    'PRI.CURRENT.BALANCE', 'SEC.CURRENT.BALANCE',
    'PRI.SANCTIONED.AMOUNT', 'PRI.DISBURSED.AMOUNT',
    'SEC.SANCTIONED.AMOUNT', 'SEC.DISBURSED.AMOUNT'
]

df_clean = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()
df_clean['Employment.Type'] = df_clean['Employment.Type'].fillna('Unknown')

# Keep State_ID for grouping, but exclude from non-state model
state_col = df_clean['State_ID'].copy()
df_clean_no_state = df_clean.drop(columns=['State_ID']).copy()

categorical_cols = ['Employment.Type', 'ltv_band', 'bureau_score_band']
df_encoded_no_state = pd.get_dummies(df_clean_no_state, columns=categorical_cols, drop_first=True)

df_encoded_no_state['parsed_disbursal'] = df['parsed_disbursal']
df_encoded_no_state['State_ID'] = state_col
df_encoded_no_state = df_encoded_no_state.sort_values('parsed_disbursal').reset_index(drop=True)

n = len(df_encoded_no_state)
train_end = int(0.70 * n)
val_end = int(0.85 * n)

train_df = df_encoded_no_state.iloc[:train_end].copy()
val_df = df_encoded_no_state.iloc[train_end:val_end].copy()
test_df = df_encoded_no_state.iloc[val_end:].copy()

feature_cols = [c for c in train_df.columns if c not in ['loan_default', 'parsed_disbursal', 'State_ID']]

X_train = train_df[feature_cols].copy()
y_train = train_df['loan_default'].values
X_val = val_df[feature_cols].copy()
y_val = val_df['loan_default'].values
X_test = test_df[feature_cols].copy()
y_test = test_df['loan_default'].values

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

lr_no_state = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
lr_no_state.fit(X_train_scaled, y_train)

raw_p_val = lr_no_state.predict_proba(X_val_scaled)[:, 1]
raw_p_test = lr_no_state.predict_proba(X_test_scaled)[:, 1]

platt = LogisticRegression(C=1e5, solver='lbfgs')
platt.fit(raw_p_val.reshape(-1, 1), y_val)

test_df['calibrated_pd_no_state'] = platt.predict_proba(raw_p_test.reshape(-1, 1))[:, 1]
test_df['residual_no_state'] = test_df['loan_default'] - test_df['calibrated_pd_no_state']

print("================================================================================")
print("CONTROLLED RESIDUAL ANALYSIS: MODEL FIT WITHOUT STATE_ID")
print("================================================================================")
print("Evaluating whether State_ID has unexplained residual risk after controlling for all other covariates:\n")

state_residuals = []
for state_id, group in test_df.groupby('State_ID'):
    n_loans = len(group)
    obs_def = group['loan_default'].mean() * 100
    pred_pd = group['calibrated_pd_no_state'].mean() * 100
    mean_residual = obs_def - pred_pd
    state_residuals.append({
        'State_ID': int(state_id),
        'N_Loans': n_loans,
        'Observed_Default_Pct': obs_def,
        'Predicted_PD_No_State_Pct': pred_pd,
        'Residual_Gap_Pct': mean_residual
    })

res_df = pd.DataFrame(state_residuals).sort_values('N_Loans', ascending=False).reset_index(drop=True)
print(res_df.to_string(index=False, float_format=lambda x: f'{x:.2f}'))

print("\n--------------------------------------------------------------------------------")
print("FOUR-FIFTHS RULE COMPLIANCE ON RELIABLE STATES (N >= 150):")
print("--------------------------------------------------------------------------------")
reliable_states = res_df[res_df['N_Loans'] >= 150].copy()
print(f"Total Reliable States (N >= 150): {len(reliable_states)} out of 22")
