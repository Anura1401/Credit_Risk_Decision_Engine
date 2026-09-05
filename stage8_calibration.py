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
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score, log_loss
from sklearn.isotonic import IsotonicRegression

# 1. Load Data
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

# Chronological Sort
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
X_val_lr = build_lr_features(val_df).reindex(columns=train_lr_cols, fill_value=0)
X_test_lr = build_lr_features(test_df).reindex(columns=train_lr_cols, fill_value=0)

# Train Base Logistic Regression with balanced class weights
lr_model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42, C=1.0)
lr_model.fit(X_train_lr, y_train)

# 2. Raw Uncalibrated Predictions
raw_p_train = lr_model.predict_proba(X_train_lr)[:, 1]
raw_p_val = lr_model.predict_proba(X_val_lr)[:, 1]
raw_p_test = lr_model.predict_proba(X_test_lr)[:, 1]

# 3. Fit Calibrators on Untouched Validation Set ONLY (Real-Distribution Holdout)
# Platt Scaling (Sigmoid)
platt_calibrator = LogisticRegression(C=1e5, solver='lbfgs')  # Unregularized 1D logistic fit
platt_calibrator.fit(raw_p_val.reshape(-1, 1), y_val)

cal_p_val_platt = platt_calibrator.predict_proba(raw_p_val.reshape(-1, 1))[:, 1]
cal_p_test_platt = platt_calibrator.predict_proba(raw_p_test.reshape(-1, 1))[:, 1]

# Isotonic Regression
iso_calibrator = IsotonicRegression(out_of_bounds='clip')
iso_calibrator.fit(raw_p_val, y_val)

cal_p_val_iso = iso_calibrator.predict(raw_p_val)
cal_p_test_iso = iso_calibrator.predict(raw_p_test)

# 4. Calibration Evaluation Metrics
print('================================================================================')
print('STAGE 8: PROBABILITY CALIBRATION AUDIT (PLATT SCALING vs ISOTONIC vs UNCALIBRATED)')
print('================================================================================')
print('Validation Base Default Rate (True Real Distribution): %.2f%%' % (np.mean(y_val)*100))
print('Test Base Default Rate       (Out-of-Time Test Window): %.2f%%\n' % (np.mean(y_test)*100))

val_metrics = pd.DataFrame({
    'Metric / Property': ['Mean Predicted PD', 'Brier Score (Lower is better)', 'Log Loss', 'ROC-AUC'],
    'Uncalibrated (Balanced)': [f'{np.mean(raw_p_val)*100:.2f}%', f'{brier_score_loss(y_val, raw_p_val):.4f}', f'{log_loss(y_val, raw_p_val):.4f}', f'{roc_auc_score(y_val, raw_p_val):.4f}'],
    'Platt Scaling (Sigmoid)': [f'{np.mean(cal_p_val_platt)*100:.2f}%', f'{brier_score_loss(y_val, cal_p_val_platt):.4f}', f'{log_loss(y_val, cal_p_val_platt):.4f}', f'{roc_auc_score(y_val, cal_p_val_platt):.4f}'],
    'Isotonic Regression':     [f'{np.mean(cal_p_val_iso)*100:.2f}%', f'{brier_score_loss(y_val, cal_p_val_iso):.4f}', f'{log_loss(y_val, cal_p_val_iso):.4f}', f'{roc_auc_score(y_val, cal_p_val_iso):.4f}']
})
print('VALIDATION SET PERFORMANCE (Calibration Fitting Holdout):')
print(val_metrics.to_string(index=False))

test_metrics = pd.DataFrame({
    'Metric / Property': ['Mean Predicted PD', 'Brier Score (Lower is better)', 'Log Loss', 'ROC-AUC'],
    'Uncalibrated (Balanced)': [f'{np.mean(raw_p_test)*100:.2f}%', f'{brier_score_loss(y_test, raw_p_test):.4f}', f'{log_loss(y_test, raw_p_test):.4f}', f'{roc_auc_score(y_test, raw_p_test):.4f}'],
    'Platt Scaling (Sigmoid)': [f'{np.mean(cal_p_test_platt)*100:.2f}%', f'{brier_score_loss(y_test, cal_p_test_platt):.4f}', f'{log_loss(y_test, cal_p_test_platt):.4f}', f'{roc_auc_score(y_test, cal_p_test_platt):.4f}'],
    'Isotonic Regression':     [f'{np.mean(cal_p_test_iso)*100:.2f}%', f'{brier_score_loss(y_test, cal_p_test_iso):.4f}', f'{log_loss(y_test, cal_p_test_iso):.4f}', f'{roc_auc_score(y_test, cal_p_test_iso):.4f}']
})
print('\nTEST SET PERFORMANCE (Out-of-Time Held-Out Generalization):')
print(test_metrics.to_string(index=False))

# 5. Reliability Diagram Data (10 Deciles)
def compute_reliability_table(y_true, y_prob, n_bins=10):
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy='quantile')
    table = []
    for i in range(len(prob_true)):
        table.append({
            'Bucket': f'Decile {i+1}',
            'Mean_Predicted_PD': f'{prob_pred[i]*100:.2f}%',
            'Observed_Default_Rate': f'{prob_true[i]*100:.2f}%',
            'Calibration_Error': f'{(prob_true[i] - prob_pred[i])*100:+.2f}%'
        })
    return pd.DataFrame(table), prob_true, prob_pred

val_rel_df, vt_p, vp_p = compute_reliability_table(y_val, cal_p_val_platt, n_bins=10)
test_rel_df, tt_p, tp_p = compute_reliability_table(y_test, cal_p_test_platt, n_bins=10)

print('\n================================================================================')
print('RELIABILITY TABLE (PLATT CALIBRATED PD vs OBSERVED DEFAULT RATE — VALIDATION SET)')
print('================================================================================')
print(val_rel_df.to_string(index=False))

print('\n================================================================================')
print('RELIABILITY TABLE (PLATT CALIBRATED PD vs OBSERVED DEFAULT RATE — OUT-OF-TIME TEST SET)')
print('================================================================================')
print(test_rel_df.to_string(index=False))

# 6. Generate Visual Calibration Plots
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Validation Plot
axes[0].plot([0, 1], [0, 1], 'k--', label='Perfect Calibration (y = x)')
# Raw
r_vt, r_vp = calibration_curve(y_val, raw_p_val, n_bins=10, strategy='quantile')
axes[0].plot(r_vp, r_vt, marker='s', color='gray', linestyle=':', label='Raw Uncalibrated (Brier = %.4f)' % brier_score_loss(y_val, raw_p_val))
# Platt
axes[0].plot(vp_p, vt_p, marker='o', color='navy', lw=2, label='Platt Scaled (Brier = %.4f)' % brier_score_loss(y_val, cal_p_val_platt))
# Isotonic
i_vt, i_vp = calibration_curve(y_val, cal_p_val_iso, n_bins=10, strategy='quantile')
axes[0].plot(i_vp, i_vt, marker='^', color='forestgreen', lw=1.5, label='Isotonic (Brier = %.4f)' % brier_score_loss(y_val, cal_p_val_iso))
axes[0].set_title('Reliability Diagram: Validation Set (Holdout)', fontsize=11, fontweight='bold')
axes[0].set_xlabel('Mean Predicted Probability of Default (PD)')
axes[0].set_ylabel('Observed Default Rate')
axes[0].set_xlim([0, 0.6])
axes[0].set_ylim([0, 0.6])
axes[0].legend(loc='upper left')
axes[0].grid(True, alpha=0.3)

# Test Plot
axes[1].plot([0, 1], [0, 1], 'k--', label='Perfect Calibration (y = x)')
# Raw
r_tt, r_tp = calibration_curve(y_test, raw_p_test, n_bins=10, strategy='quantile')
axes[1].plot(r_tp, r_tt, marker='s', color='gray', linestyle=':', label='Raw Uncalibrated (Brier = %.4f)' % brier_score_loss(y_test, raw_p_test))
# Platt
axes[1].plot(tp_p, tt_p, marker='o', color='crimson', lw=2, label='Platt Scaled (Brier = %.4f)' % brier_score_loss(y_test, cal_p_test_platt))
# Isotonic
i_tt, i_tp = calibration_curve(y_test, cal_p_test_iso, n_bins=10, strategy='quantile')
axes[1].plot(i_tp, i_tt, marker='^', color='forestgreen', lw=1.5, label='Isotonic (Brier = %.4f)' % brier_score_loss(y_test, cal_p_test_iso))
axes[1].set_title('Reliability Diagram: Test Set (Out-of-Time)', fontsize=11, fontweight='bold')
axes[1].set_xlabel('Mean Predicted Probability of Default (PD)')
axes[1].set_ylabel('Observed Default Rate')
axes[1].set_xlim([0, 0.6])
axes[1].set_ylim([0, 0.6])
axes[1].legend(loc='upper left')
axes[1].grid(True, alpha=0.3)

plt.suptitle('Probability Calibration Audit: Reliability Diagrams (Validation Holdout vs Out-of-Time Test)', fontsize=13, fontweight='bold', y=0.98)
plt.tight_layout()
plt.savefig('calibration_reliability_stage8.png', dpi=200, bbox_inches='tight')

artifact_dir = r'C:\Users\anura\.gemini\antigravity-ide\brain\d38f9112-50c0-4e02-ab11-db986c0be355'
if os.path.exists(artifact_dir):
    shutil.copy('calibration_reliability_stage8.png', os.path.join(artifact_dir, 'calibration_reliability_stage8.png'))

print('Calibration visualization successfully generated and saved to: calibration_reliability_stage8.png')
