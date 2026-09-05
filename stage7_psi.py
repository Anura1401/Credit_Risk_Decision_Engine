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
import xgboost as xgb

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
n_test = n_total - n_train - n_val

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
X_test_lr = build_lr_features(test_df).reindex(columns=train_lr_cols, fill_value=0)

lr_model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42, C=1.0)
lr_model.fit(X_train_lr, y_train)

y_pred_lr_train = lr_model.predict_proba(X_train_lr)[:, 1]
y_pred_lr_test = lr_model.predict_proba(X_test_lr)[:, 1]

# PSI Calculation Function
def calculate_psi(expected, actual, num_buckets=10):
    # Determine bucket bounds from expected (train) distribution
    percentiles = np.linspace(0, 100, num_buckets + 1)
    bucket_bounds = np.percentile(expected, percentiles)
    bucket_bounds[0] = -np.inf
    bucket_bounds[-1] = np.inf
    
    # Handle non-unique bounds if distribution has repeated values
    unique_bounds = np.unique(bucket_bounds)
    if len(unique_bounds) < len(bucket_bounds):
        # Add tiny jitter for binning
        bucket_bounds = bucket_bounds + np.linspace(0, 1e-6, len(bucket_bounds))
        bucket_bounds[0] = -np.inf
        bucket_bounds[-1] = np.inf
    
    # Bucket counts
    expected_counts = np.histogram(expected, bins=bucket_bounds)[0]
    actual_counts = np.histogram(actual, bins=bucket_bounds)[0]
    
    # Convert to proportions with epsilon smoothing for zero bins
    eps = 1e-4
    expected_pct = np.maximum(expected_counts / len(expected), eps)
    actual_pct = np.maximum(actual_counts / len(actual), eps)
    
    # Re-normalize
    expected_pct = expected_pct / np.sum(expected_pct)
    actual_pct = actual_pct / np.sum(actual_pct)
    
    # Individual bin PSI components
    psi_components = (actual_pct - expected_pct) * np.log(actual_pct / expected_pct)
    total_psi = np.sum(psi_components)
    
    # Build detailed decile table
    decile_records = []
    for i in range(len(psi_components)):
        b_min = bucket_bounds[i] if i > 0 else expected.min()
        b_max = bucket_bounds[i+1] if i < len(psi_components)-1 else expected.max()
        decile_records.append({
            'Decile': f'Decile {i+1}',
            'Score_Range': f'[{b_min:.4f}, {b_max:.4f}]',
            'Expected_Train_Count': expected_counts[i],
            'Expected_Train_Pct': f'{expected_pct[i]*100:.2f}%',
            'Actual_Test_Count': actual_counts[i],
            'Actual_Test_Pct': f'{actual_pct[i]*100:.2f}%',
            'PSI_Contribution': f'{psi_components[i]:.5f}'
        })
        
    return total_psi, pd.DataFrame(decile_records), expected_pct, actual_pct

psi_lr, decile_df, exp_p, act_p = calculate_psi(y_pred_lr_train, y_pred_lr_test, num_buckets=10)

print('================================================================================')
print('STAGE 7: POPULATION STABILITY INDEX (PSI) AUDIT — LOGISTIC REGRESSION SCORE')
print('================================================================================')
print(f'Total Model Score PSI: {psi_lr:.5f}\n')

if psi_lr < 0.10:
    stability_flag = 'STABLE (PSI < 0.10)'
    action = 'Minimal distribution shift between training and test periods. The model score distribution remains stable and suitable for deployment without recalibration.'
elif 0.10 <= psi_lr <= 0.25:
    stability_flag = 'MODERATE SHIFT (0.10 <= PSI <= 0.25)'
    action = 'Moderate population shift detected. The model can be used but requires active monitoring and surveillance.'
else:
    stability_flag = 'MATERIAL SHIFT (PSI > 0.25)'
    action = 'Significant population divergence. Model recalibration or feature retraining required.'

print(f'Stability Status: {stability_flag}')
print(f'Action Guidance:  {action}')

print('\nDetailed 10-Decile Score Distribution & PSI Breakdown:')
print(decile_df.to_string(index=False))

# Feature-Level PSI Checks for Key Inputs
print('\n================================================================================')
print('FEATURE-LEVEL POPULATION STABILITY AUDIT (KEY RISK DRIVERS)')
print('================================================================================')
key_features_psi = ['ltv', 'disbursed_amount', 'asset_cost', 'age_at_disbursal', 'credit_history_len_months', 'total_active_accts']
feat_psi_records = []
for feat in key_features_psi:
    f_psi, _, _, _ = calculate_psi(train_df[feat].values, test_df[feat].values, num_buckets=10)
    feat_psi_records.append({
        'Feature': feat,
        'Feature_PSI': round(f_psi, 5),
        'Status': 'Stable (<0.10)' if f_psi < 0.10 else ('Moderate Shift' if f_psi <= 0.25 else 'Material Shift')
    })
print(pd.DataFrame(feat_psi_records).to_string(index=False))

# Plot Decile Comparison
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(10)
width = 0.35

ax.bar(x - width/2, exp_p*100, width, label='Train Period (Expected Baseline)', color='steelblue', alpha=0.85)
ax.bar(x + width/2, act_p*100, width, label='Test Period (Actual Out-of-Time)', color='crimson', alpha=0.85)
ax.set_xlabel('Score Decile Bins (Lowest Risk to Highest Risk)')
ax.set_ylabel('Population Share (%)')
ax.set_title(f'Score Distribution Stability: Train vs Test Period (Overall PSI = {psi_lr:.4f} — {stability_flag})', fontsize=11, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([f'D{i+1}' for i in range(10)])
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('psi_stability_stage7.png', dpi=200, bbox_inches='tight')

artifact_dir = r'C:\Users\anura\.gemini\antigravity-ide\brain\d38f9112-50c0-4e02-ab11-db986c0be355'
if os.path.exists(artifact_dir):
    shutil.copy('psi_stability_stage7.png', os.path.join(artifact_dir, 'psi_stability_stage7.png'))

print('\nPSI stability chart generated and saved to: psi_stability_stage7.png')
