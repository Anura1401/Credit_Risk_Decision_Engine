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

platt = LogisticRegression(C=1e5, solver='lbfgs')
platt.fit(raw_p_val.reshape(-1, 1), y_val)

calibrated_pd_test = platt.predict_proba(raw_p_test.reshape(-1, 1))[:, 1]
test_df['calibrated_pd'] = calibrated_pd_test
test_df['ead'] = test_df['disbursed_amount']

# -----------------------------------------------------------------------------
# STAGE 10: POLICY SIMULATION GRID (Cutoffs 1% to 50%)
# -----------------------------------------------------------------------------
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
        realized_def_rate = 0.0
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

policy_df = pd.DataFrame(policy_results)

print('================================================================================')
print('STAGE 10: THRESHOLD & POLICY SIMULATION (HELD-OUT TEST SET: N = 34,974)')
print('================================================================================')
print('Grid of PD Cutoffs (1% to 50%):\n')

grid_display = policy_df.copy()
display_table = pd.DataFrame({
    'Cutoff (PD)': grid_display['Cutoff_PD'],
    'Approved Loans': grid_display['Approved_Count'].apply(lambda x: f'{x:,}'),
    'Approval Rate': grid_display['Approval_Rate'].apply(lambda x: f'{x:.2f}%'),
    'Realized Default Rate': grid_display['Realized_Default_Rate'].apply(lambda x: f'{x:.2f}%'),
    'EL Opt (30%)': grid_display['EL_Optimistic_Cr'].apply(lambda x: f'INR {x:.2f} Cr'),
    'EL Base (50%)': grid_display['EL_Base_Cr'].apply(lambda x: f'INR {x:.2f} Cr'),
    'EL Stressed (65%)': grid_display['EL_Stressed_Cr'].apply(lambda x: f'INR {x:.2f} Cr'),
    'EL Rate (Base % of EAD)': grid_display['EL_Base_Rate_Pct'].apply(lambda x: f'{x:.2f}%')
})
print(display_table.to_string(index=False))

print('\n================================================================================')
print('RISK-APPETITE CONSTRAINT EXAMPLES (EL_max Scenarios)')
print('================================================================================')
print('Selection Rule: For each risk appetite, the recommended cutoff is the highest PD threshold whose base-case expected loss stays within the stated EL_max.\n')

# Example 1: Conservative Risk Appetite (EL_max = INR 5.0 Cr Base Case)
c1 = policy_df[policy_df['EL_Base_Cr'] <= 5.0].iloc[-1]
print(f"1. Conservative Risk Appetite (EL_max <= INR 5.0 Cr Base Case):")
print(f"   - Recommended Cutoff: PD <= {c1['Cutoff_PD']}")
print(f"   - Approval Rate:      {c1['Approval_Rate']:.2f}% ({c1['Approved_Count']:,} loans approved)")
print(f"   - Realized Default:   {c1['Realized_Default_Rate']:.2f}%")
print(f"   - Expected Loss:      INR {c1['EL_Optimistic_Cr']:.2f} Cr – INR {c1['EL_Stressed_Cr']:.2f} Cr (Base: INR {c1['EL_Base_Cr']:.2f} Cr)\n")

# Example 2: Moderate / Balanced Risk Appetite (EL_max = INR 12.0 Cr Base Case)
c2 = policy_df[policy_df['EL_Base_Cr'] <= 12.0].iloc[-1]
print(f"2. Moderate / Balanced Risk Appetite (EL_max <= INR 12.0 Cr Base Case):")
print(f"   - Recommended Cutoff: PD <= {c2['Cutoff_PD']}")
print(f"   - Approval Rate:      {c2['Approval_Rate']:.2f}% ({c2['Approved_Count']:,} loans approved)")
print(f"   - Realized Default:   {c2['Realized_Default_Rate']:.2f}%")
print(f"   - Expected Loss:      INR {c2['EL_Optimistic_Cr']:.2f} Cr – INR {c2['EL_Stressed_Cr']:.2f} Cr (Base: INR {c2['EL_Base_Cr']:.2f} Cr)\n")

# Example 3: Growth / Aggressive Risk Appetite (EL_max = INR 20.0 Cr Base Case)
c3 = policy_df[policy_df['EL_Base_Cr'] <= 20.0].iloc[-1]
print(f"3. Growth / Aggressive Risk Appetite (EL_max <= INR 20.0 Cr Base Case):")
print(f"   - Recommended Cutoff: PD <= {c3['Cutoff_PD']}")
print(f"   - Approval Rate:      {c3['Approval_Rate']:.2f}% ({c3['Approved_Count']:,} loans approved)")
print(f"   - Realized Default:   {c3['Realized_Default_Rate']:.2f}%")
print(f"   - Expected Loss:      INR {c3['EL_Optimistic_Cr']:.2f} Cr – INR {c3['EL_Stressed_Cr']:.2f} Cr (Base: INR {c3['EL_Base_Cr']:.2f} Cr)\n")

# Generate Policy Simulation Charts
fig, ax1 = plt.subplots(figsize=(12, 6))

color1 = 'tab:blue'
ax1.set_xlabel('Probability of Default (PD) Cutoff (%)', fontsize=11, fontweight='bold')
ax1.set_ylabel('Approval Rate (%) / Realized Default Rate (%)', color=color1, fontsize=11, fontweight='bold')
l1 = ax1.plot(policy_df['Cutoff_Pct'], policy_df['Approval_Rate'], color='royalblue', lw=2.5, marker='o', label='Approval Rate (%)')
l2 = ax1.plot(policy_df['Cutoff_Pct'], policy_df['Realized_Default_Rate'], color='crimson', lw=2, linestyle='--', marker='s', label='Realized Default Rate among Approved (%)')
ax1.tick_params(axis='y', labelcolor=color1)
ax1.grid(True, alpha=0.3)
ax1.set_xlim([1, 45])

ax2 = ax1.twinx()
color2 = 'tab:purple'
ax2.set_ylabel('Total Portfolio Expected Loss (INR Crore)', color=color2, fontsize=11, fontweight='bold')
l3 = ax2.plot(policy_df['Cutoff_Pct'], policy_df['EL_Base_Cr'], color='purple', lw=2.5, marker='^', label='Expected Loss (Base Case LGD=50%)')
ax2.fill_between(policy_df['Cutoff_Pct'], policy_df['EL_Optimistic_Cr'], policy_df['EL_Stressed_Cr'], color='purple', alpha=0.15, label='EL Scenario Range (30%–65% LGD)')
ax2.tick_params(axis='y', labelcolor=color2)

# Add Illustrative Three-Zone Threshold Annotations
ax1.axvline(19, color='darkgreen', linestyle=':', lw=2, label='T1 = 19.0% (Auto-Approve Cutoff)')
ax1.axvline(25, color='darkorange', linestyle=':', lw=2, label='T2 = 25.0% (Manual Review Cutoff)')

# Combine legends
lines = l1 + l2 + l3
labels = [l.get_label() for l in lines] + ['EL Scenario Range (30%-65% LGD)', 'T1 = 19.0% (Auto-Approve)', 'T2 = 25.0% (Manual Review)']
ax1.legend(lines + [plt.Rectangle((0,0),1,1, color='purple', alpha=0.15), plt.Line2D([0],[0], color='darkgreen', linestyle=':', lw=2), plt.Line2D([0],[0], color='darkorange', linestyle=':', lw=2)], labels, loc='center left')

plt.title('Threshold & Policy Simulation with Decision Zones (T1=19%, T2=25%)', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('policy_simulation_stage10.png', dpi=200, bbox_inches='tight')

artifact_dir = r'C:\Users\anura\.gemini\antigravity-ide\brain\d38f9112-50c0-4e02-ab11-db986c0be355'
if os.path.exists(artifact_dir):
    shutil.copy('policy_simulation_stage10.png', os.path.join(artifact_dir, 'policy_simulation_stage10.png'))

print('Policy simulation chart successfully updated and saved to: policy_simulation_stage10.png')

