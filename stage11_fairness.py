import pandas as pd
import numpy as np
import re
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shutil

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# -----------------------------------------------------------------------------
# 1. DATA PREPARATION & FEATURE PIPELINE
# -----------------------------------------------------------------------------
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
    'PERFORM_CNS.SCORE.DESCRIPTION', 'parsed_disbursal', 'parsed_dob',
    'PRI.CURRENT.BALANCE', 'SEC.CURRENT.BALANCE',
    'PRI.SANCTIONED.AMOUNT', 'PRI.DISBURSED.AMOUNT',
    'SEC.SANCTIONED.AMOUNT', 'SEC.DISBURSED.AMOUNT'
]

df_clean = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()
df_clean['Employment.Type'] = df_clean['Employment.Type'].fillna('Unknown')

categorical_cols = ['Employment.Type', 'ltv_band', 'bureau_score_band']
df_encoded = pd.get_dummies(df_clean, columns=categorical_cols, drop_first=True)

# -----------------------------------------------------------------------------
# 2. TIME-BASED SPLIT & MODEL SCORING
# -----------------------------------------------------------------------------
df_encoded['parsed_disbursal'] = df['parsed_disbursal']
df_encoded = df_encoded.sort_values('parsed_disbursal').reset_index(drop=True)

n = len(df_encoded)
train_end = int(0.70 * n)
val_end = int(0.85 * n)

train_df = df_encoded.iloc[:train_end].copy()
val_df = df_encoded.iloc[train_end:val_end].copy()
test_df = df_encoded.iloc[val_end:].copy()

feature_cols = [c for c in train_df.columns if c not in ['loan_default', 'parsed_disbursal']]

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

lr_model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
lr_model.fit(X_train_scaled, y_train)

raw_p_val = lr_model.predict_proba(X_val_scaled)[:, 1]
raw_p_test = lr_model.predict_proba(X_test_scaled)[:, 1]

platt = LogisticRegression(C=1e5, solver='lbfgs')
platt.fit(raw_p_val.reshape(-1, 1), y_val)

test_df['calibrated_pd'] = platt.predict_proba(raw_p_test.reshape(-1, 1))[:, 1]
test_df['ead'] = test_df['disbursed_amount']

# -----------------------------------------------------------------------------
# 3. FAIRNESS & DEMOGRAPHIC PARITY ANALYSIS ACROSS STATES (STAGE 11)
# -----------------------------------------------------------------------------
# Policy Thresholds
T_cons = 0.19  # Conservative (32.16% overall approval)
T_mod  = 0.25  # Moderate (60.77% overall approval)
T_gro  = 0.34  # Growth (90.11% overall approval)

state_summary = []

for state_id, group in test_df.groupby('State_ID'):
    n_state = len(group)
    pct_share = (n_state / len(test_df)) * 100
    avg_pd = group['calibrated_pd'].mean() * 100
    realized_def = group['loan_default'].mean() * 100
    
    app_cons = (group['calibrated_pd'] <= T_cons).mean() * 100
    app_mod  = (group['calibrated_pd'] <= T_mod).mean() * 100
    app_gro  = (group['calibrated_pd'] <= T_gro).mean() * 100
    
    # Selection parity ratio relative to portfolio moderate approval (60.77%)
    parity_ratio_mod = app_mod / 60.77
    
    # Demographic / credit feature drivers
    avg_ltv = group['ltv'].mean()
    avg_score = group['PERFORM_CNS.SCORE'].mean()
    pct_no_score = (group['PERFORM_CNS.SCORE'] == 0).mean() * 100
    avg_disb = group['disbursed_amount'].mean()
    
    state_summary.append({
        'State_ID': int(state_id),
        'N_Loans': n_state,
        'Portfolio_Share_Pct': pct_share,
        'Mean_Calibrated_PD_Pct': avg_pd,
        'Realized_Default_Rate_Pct': realized_def,
        'Approve_Rate_Conservative_Pct': app_cons,
        'Approve_Rate_Moderate_Pct': app_mod,
        'Approve_Rate_Growth_Pct': app_gro,
        'Parity_Ratio_Moderate': parity_ratio_mod,
        'Mean_LTV': avg_ltv,
        'Mean_CNS_Score': avg_score,
        'Pct_Zero_CNS_Score': pct_no_score,
        'Mean_Disbursed_INR': avg_disb
    })

state_df = pd.DataFrame(state_summary).sort_values('N_Loans', ascending=False).reset_index(drop=True)

print('================================================================================')
print('STAGE 11: FAIRNESS & REGIONAL PARITY ANALYSIS ACROSS STATES (HELD-OUT TEST SET)')
print('================================================================================')
print(f'Total States: {len(state_df)} | Total Test Loans: {len(test_df):,}\n')

display_cols = [
    'State_ID', 'N_Loans', 'Portfolio_Share_Pct', 'Mean_Calibrated_PD_Pct',
    'Realized_Default_Rate_Pct', 'Approve_Rate_Conservative_Pct',
    'Approve_Rate_Moderate_Pct', 'Approve_Rate_Growth_Pct', 'Parity_Ratio_Moderate'
]

formatted_table = state_df[display_cols].copy()
formatted_table.columns = [
    'State ID', 'Test N', 'Share (%)', 'Mean PD (%)', 'Realized Def (%)',
    'Approve (19%)', 'Approve (25%)', 'Approve (34%)', 'Parity Ratio (25%)'
]

print(formatted_table.to_string(index=False, float_format=lambda x: f'{x:.2f}'))

# Summary stats across states
print('\n--------------------------------------------------------------------------------')
print('KEY REGIONAL DISPARITY FINDINGS:')
print('--------------------------------------------------------------------------------')
max_def_state = state_df.loc[state_df['Realized_Default_Rate_Pct'].idxmax()]
min_def_state = state_df.loc[state_df['Realized_Default_Rate_Pct'].idxmin()]
max_app_state = state_df.loc[state_df['Approve_Rate_Moderate_Pct'].idxmax()]
min_app_state = state_df.loc[state_df['Approve_Rate_Moderate_Pct'].idxmin()]

print(f"1. Highest Default State: State {int(max_def_state['State_ID'])} (N={int(max_def_state['N_Loans']):,}) -> Realized Default = {max_def_state['Realized_Default_Rate_Pct']:.2f}%, Mean PD = {max_def_state['Mean_Calibrated_PD_Pct']:.2f}%, Moderate Approval = {max_def_state['Approve_Rate_Moderate_Pct']:.2f}%")
print(f"2. Lowest Default State:  State {int(min_def_state['State_ID'])} (N={int(min_def_state['N_Loans']):,}) -> Realized Default = {min_def_state['Realized_Default_Rate_Pct']:.2f}%, Mean PD = {min_def_state['Mean_Calibrated_PD_Pct']:.2f}%, Moderate Approval = {min_def_state['Approve_Rate_Moderate_Pct']:.2f}%")
print(f"3. Highest Approval State (25% Cutoff): State {int(max_app_state['State_ID'])} -> Approval Rate = {max_app_state['Approve_Rate_Moderate_Pct']:.2f}% (Parity Ratio = {max_app_state['Parity_Ratio_Moderate']:.2f})")
print(f"4. Lowest Approval State (25% Cutoff):  State {int(min_app_state['State_ID'])} -> Approval Rate = {min_app_state['Approve_Rate_Moderate_Pct']:.2f}% (Parity Ratio = {min_app_state['Parity_Ratio_Moderate']:.2f})")

# -----------------------------------------------------------------------------
# 4. PLOTTING REGIONAL FAIRNESS & DISPARITY VISUALIZATION
# -----------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Subplot 1: Approval Rate vs Realized Default Rate across States
sorted_by_def = state_df.sort_values('Realized_Default_Rate_Pct', ascending=True)
states_str = [f"State {int(s)}" for s in sorted_by_def['State_ID']]
y_pos = np.arange(len(states_str))

ax1.barh(y_pos - 0.2, sorted_by_def['Approve_Rate_Moderate_Pct'], height=0.4, label='Moderate Approval Rate (PD <= 25%)', color='royalblue', alpha=0.85)
ax1.barh(y_pos + 0.2, sorted_by_def['Realized_Default_Rate_Pct'], height=0.4, label='Realized Default Rate (%)', color='crimson', alpha=0.85)
ax1.axvline(60.77, color='royalblue', linestyle='--', alpha=0.7, label='Portfolio Avg Approval (60.77%)')
ax1.axvline(26.36, color='crimson', linestyle='--', alpha=0.7, label='Portfolio Avg Default (26.36%)')
ax1.set_yticks(y_pos)
ax1.set_yticklabels(states_str, fontsize=9)
ax1.set_xlabel('Percentage (%)', fontsize=11, fontweight='bold')
ax1.set_title('Approval Rate (PD <= 25%) vs. Realized Default Rate by State', fontsize=12, fontweight='bold')
ax1.legend(loc='lower right', fontsize=9)
ax1.grid(True, alpha=0.3, axis='x')

# Subplot 2: Demographic Parity Ratio (State Approval Rate / Portfolio Approval Rate)
sorted_by_parity = state_df.sort_values('Parity_Ratio_Moderate', ascending=True)
states_parity_str = [f"State {int(s)}" for s in sorted_by_parity['State_ID']]
y_pos2 = np.arange(len(states_parity_str))

colors = ['salmon' if r < 0.8 else 'skyblue' for r in sorted_by_parity['Parity_Ratio_Moderate']]
ax2.barh(y_pos2, sorted_by_parity['Parity_Ratio_Moderate'], color=colors, height=0.6)
ax2.axvline(1.0, color='navy', linestyle='-', lw=1.5, label='Parity Baseline (1.00)')
ax2.axvline(0.8, color='darkred', linestyle=':', lw=1.5, label='80% Disparate Impact Threshold (0.80)')
ax2.set_yticks(y_pos2)
ax2.set_yticklabels(states_parity_str, fontsize=9)
ax2.set_xlabel('Selection Parity Ratio (State Rate / Overall Rate)', fontsize=11, fontweight='bold')
ax2.set_title('Demographic Parity Ratio across States (Moderate Cutoff 25%)', fontsize=12, fontweight='bold')
ax2.legend(loc='lower right', fontsize=9)
ax2.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('fairness_state_disparity_stage11.png', dpi=200, bbox_inches='tight')

artifact_dir = r'C:\Users\anura\.gemini\antigravity-ide\brain\d38f9112-50c0-4e02-ab11-db986c0be355'
if os.path.exists(artifact_dir):
    shutil.copy('fairness_state_disparity_stage11.png', os.path.join(artifact_dir, 'fairness_state_disparity_stage11.png'))

print('\nFairness chart successfully generated and saved to: fairness_state_disparity_stage11.png')
