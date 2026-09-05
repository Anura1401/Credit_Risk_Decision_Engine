import pandas as pd
import numpy as np
import re
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve, precision_recall_curve
import xgboost as xgb
import shap

# 1. Load Data & Clean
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

# Stage 2 negative balance flags and floored balances
df['PRI_has_negative_balance'] = (df['PRI.CURRENT.BALANCE'] < 0).astype(int)
df['SEC_has_negative_balance'] = (df['SEC.CURRENT.BALANCE'] < 0).astype(int)
df['PRI_CURRENT_BALANCE_floored'] = df['PRI.CURRENT.BALANCE'].clip(lower=0)
df['SEC_CURRENT_BALANCE_floored'] = df['SEC.CURRENT.BALANCE'].clip(lower=0)
df['PRI_SANCTIONED_floored'] = df['PRI.SANCTIONED.AMOUNT'].clip(lower=0)
df['PRI_DISBURSED_floored'] = df['PRI.DISBURSED.AMOUNT'].clip(lower=0)
df['SEC_SANCTIONED_floored'] = df['SEC.SANCTIONED.AMOUNT'].clip(lower=0)
df['SEC_DISBURSED_floored'] = df['SEC.DISBURSED.AMOUNT'].clip(lower=0)

# Stage 4 feature engineering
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

# Common continuous and binary features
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

# -------------------------------------------------------------
# LOGISTIC REGRESSION DESIGN MATRIX (Standardized + One-Hot with Reference Baselines)
# -------------------------------------------------------------
scaler = StandardScaler()
scaler.fit(train_df[continuous_features])

def build_lr_features(data_df):
    scaled_cont = pd.DataFrame(
        scaler.transform(data_df[continuous_features]),
        columns=[f'{c}_scaled' for c in continuous_features],
        index=data_df.index
    )
    # One-hot categoricals with domain-selected reference baselines (drop_first)
    bureau_ohe = pd.get_dummies(data_df['bureau_score_band'], prefix='bureau', dtype=int)
    # Base = Low Risk (736-900)
    if 'bureau_Low Risk (736-900)' in bureau_ohe.columns:
        bureau_ohe = bureau_ohe.drop(columns=['bureau_Low Risk (736-900)'])
        
    ltv_ohe = pd.get_dummies(data_df['ltv_band'], prefix='ltv', dtype=int)
    # Base = <60%
    if 'ltv_<60%' in ltv_ohe.columns:
        ltv_ohe = ltv_ohe.drop(columns=['ltv_<60%'])
        
    emp_ohe = pd.get_dummies(data_df['Employment_Type_clean'], prefix='emp', dtype=int)
    # Base = Salaried
    if 'emp_Salaried' in emp_ohe.columns:
        emp_ohe = emp_ohe.drop(columns=['emp_Salaried'])
        
    state_ohe = pd.get_dummies(data_df['State_ID'], prefix='state', dtype=int)
    # Base = State 1
    if 'state_1' in state_ohe.columns:
        state_ohe = state_ohe.drop(columns=['state_1'])
        
    flags = data_df[binary_flags]
    return pd.concat([scaled_cont, flags, bureau_ohe, ltv_ohe, emp_ohe, state_ohe], axis=1)

X_train_lr = build_lr_features(train_df)
# Ensure val/test have identical columns as train
train_lr_cols = X_train_lr.columns.tolist()

X_val_lr = build_lr_features(val_df).reindex(columns=train_lr_cols, fill_value=0)
X_test_lr = build_lr_features(test_df).reindex(columns=train_lr_cols, fill_value=0)

# Train Logistic Regression with balanced class weights
lr_model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42, solver='lbfgs', C=1.0)
lr_model.fit(X_train_lr, y_train)

y_pred_lr_train = lr_model.predict_proba(X_train_lr)[:, 1]
y_pred_lr_val = lr_model.predict_proba(X_val_lr)[:, 1]
y_pred_lr_test = lr_model.predict_proba(X_test_lr)[:, 1]

# -------------------------------------------------------------
# XGBOOST DESIGN MATRIX (Ordinal/Categorical Integer + Raw Continuous + Flags)
# -------------------------------------------------------------
bureau_map = {
    'Low Risk (736-900)': 0,
    'Medium Risk (631-735)': 1,
    'Not Scored': 2,
    'New to Credit': 3,
    'High Risk (521-630)': 4,
    'Very High Risk (300-520)': 5
}
ltv_map = {'<60%': 0, '60-80%': 1, '80-90%': 2, '>90%': 3}
emp_map = {'Salaried': 0, 'Self employed': 1, 'Unknown': 2}

def build_xgb_features(data_df):
    feats = data_df[continuous_features + binary_flags].copy()
    feats['bureau_score_band_ord'] = data_df['bureau_score_band'].map(bureau_map)
    feats['ltv_band_ord'] = data_df['ltv_band'].map(ltv_map)
    feats['emp_type_ord'] = data_df['Employment_Type_clean'].map(emp_map)
    feats['State_ID'] = data_df['State_ID'].astype(int)
    feats['PERFORM_CNS.SCORE_raw'] = data_df['PERFORM_CNS.SCORE']
    feats['manufacturer_id'] = data_df['manufacturer_id'].astype(int)
    return feats

X_train_xgb = build_xgb_features(train_df)
X_val_xgb = build_xgb_features(val_df)
X_test_xgb = build_xgb_features(test_df)

# Imbalance handling: scale_pos_weight = sum(negative) / sum(positive)
scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)

xgb_model = xgb.XGBClassifier(
    n_estimators=250,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=-1,
    eval_metric='logloss'
)
xgb_model.fit(X_train_xgb, y_train, eval_set=[(X_val_xgb, y_val)], verbose=False)

y_pred_xgb_train = xgb_model.predict_proba(X_train_xgb)[:, 1]
y_pred_xgb_val = xgb_model.predict_proba(X_val_xgb)[:, 1]
y_pred_xgb_test = xgb_model.predict_proba(X_test_xgb)[:, 1]

# -------------------------------------------------------------
# EVALUATION METRICS (TEST SET)
# -------------------------------------------------------------
lr_test_auc = roc_auc_score(y_test, y_pred_lr_test)
lr_test_prauc = average_precision_score(y_test, y_pred_lr_test)
lr_test_brier = brier_score_loss(y_test, y_pred_lr_test)

xgb_test_auc = roc_auc_score(y_test, y_pred_xgb_test)
xgb_test_prauc = average_precision_score(y_test, y_pred_xgb_test)
xgb_test_brier = brier_score_loss(y_test, y_pred_xgb_test)

auc_lift = xgb_test_auc - lr_test_auc
prauc_lift = xgb_test_prauc - lr_test_prauc

print('================================================================================')
print('STAGE 6: MODEL EVALUATION & DISCRIMINATION COMPARISON (ON HELD-OUT TEST SET)')
print('================================================================================')
print(f'Test Baseline Default Rate (FPD): {np.mean(y_test)*100:.2f}%\n')

eval_summary = pd.DataFrame({
    'Metric': ['ROC-AUC', 'PR-AUC (Avg Precision)', 'Uncalibrated Brier Score'],
    'Logistic Regression (Baseline)': [f'{lr_test_auc:.4f}', f'{lr_test_prauc:.4f}', f'{lr_test_brier:.4f}'],
    'XGBoost (Comparison)': [f'{xgb_test_auc:.4f}', f'{xgb_test_prauc:.4f}', f'{xgb_test_brier:.4f}'],
    'XGBoost Absolute Lift': [f'{auc_lift:+.4f}', f'{prauc_lift:+.4f}', f'{xgb_test_brier - lr_test_brier:+.4f}']
})
print(eval_summary.to_string(index=False))

# -------------------------------------------------------------
# SMOTE ALTERNATIVE DOCUMENTATION (Section 9.2)
# -------------------------------------------------------------
print('\n================================================================================')
print('IMBALANCE STRATEGY & REJECTED SMOTE ALTERNATIVE (Section 9.2)')
print('================================================================================')
print('Production Strategy: Class-weighting (class_weight=\"balanced\" / scale_pos_weight = {:.2f})'.format(scale_pos_weight))
print('Rejected Alternative: SMOTE (Synthetic Minority Over-sampling Technique)')
print('Rejection Rationale:  At a moderate imbalance ratio of ~1:3.6 (21.7% default rate), SMOTE synthesizes artificial data points in high-dimensional space without altering true Bayes decision boundaries, adding interpolation noise without measurable discrimination gain while distorting posterior calibration probabilities.')

# -------------------------------------------------------------
# DECISION RULE (Section 9.3)
# -------------------------------------------------------------
print('\n================================================================================')
print('EXPLICIT DECISION RULE APPLICATION (Section 9.3)')
print('================================================================================')
print(f'ROC-AUC Lift of XGBoost over Logistic Regression: {auc_lift:+.4f} points ({auc_lift/lr_test_auc*100:+.2f}%)')
print(f'PR-AUC Lift of XGBoost over Logistic Regression:  {prauc_lift:+.4f} points ({prauc_lift/lr_test_prauc*100:+.2f}%)')

if auc_lift >= 0.02:
    decision = 'XGBoost SELECTED for Production Candidate (Significant Discrimination Lift)'
    rationale = f'XGBoost provides a meaningful +{auc_lift:.4f} ROC-AUC lift (+{prauc_lift:.4f} PR-AUC). Per Section 9.3, we accept the interpretability trade-off, retain XGBoost for the expected-loss pipeline, and pair it with SHAP TreeExplainer at the applicant level to restore auditable feature-attribution transparency.'
else:
    decision = 'Logistic Regression SELECTED for Production Candidate'
    rationale = f'XGBoost lift is marginal (<0.02). Per Section 9.3, regulated lending decisions favor auditable scorecard coefficients over minor accuracy gains.'

print(f'Decision:  {decision}')
print(f'Rationale: {rationale}')

# -------------------------------------------------------------
# SHAP FEATURE IMPORTANCE FOR XGBOOST
# -------------------------------------------------------------
explainer = shap.TreeExplainer(xgb_model)
# Sample 1000 test observations for fast explainability
sample_indices = np.random.RandomState(42).choice(len(X_test_xgb), size=1000, replace=False)
X_test_sample = X_test_xgb.iloc[sample_indices]
shap_values = explainer.shap_values(X_test_sample)

# Generate and save model comparison curves + SHAP summary
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# ROC Curves
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_pred_lr_test)
fpr_xgb, tpr_xgb, _ = roc_curve(y_test, y_pred_xgb_test)
axes[0].plot(fpr_lr, tpr_lr, label=f'Logistic Reg (AUC = {lr_test_auc:.4f})', color='navy', lw=2)
axes[0].plot(fpr_xgb, tpr_xgb, label=f'XGBoost (AUC = {xgb_test_auc:.4f})', color='darkorange', lw=2)
axes[0].plot([0, 1], [0, 1], 'k--', lw=1)
axes[0].set_title('Out-of-Time ROC Curves (Test Set)', fontsize=11, fontweight='bold')
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate')
axes[0].legend(loc='lower right')
axes[0].grid(True, alpha=0.3)

# PR Curves
prec_lr, rec_lr, _ = precision_recall_curve(y_test, y_pred_lr_test)
prec_xgb, rec_xgb, _ = precision_recall_curve(y_test, y_pred_xgb_test)
axes[1].plot(rec_lr, prec_lr, label=f'Logistic Reg (PR-AUC = {lr_test_prauc:.4f})', color='navy', lw=2)
axes[1].plot(rec_xgb, prec_xgb, label=f'XGBoost (PR-AUC = {xgb_test_prauc:.4f})', color='darkorange', lw=2)
axes[1].axhline(np.mean(y_test), color='k', linestyle='--', label=f'Baseline ({np.mean(y_test):.2f})', lw=1)
axes[1].set_title('Precision-Recall Curves (Test Set)', fontsize=11, fontweight='bold')
axes[1].set_xlabel('Recall')
axes[1].set_ylabel('Precision')
axes[1].legend(loc='upper right')
axes[1].grid(True, alpha=0.3)

# SHAP Bar Plot for Top 10 Drivers
shap_mean = np.abs(shap_values).mean(axis=0)
top_idx = np.argsort(shap_mean)[-10:]
axes[2].barh(range(10), shap_mean[top_idx], color='teal', alpha=0.8)
axes[2].set_yticks(range(10))
axes[2].set_yticklabels([X_test_xgb.columns[i] for i in top_idx])
axes[2].set_title('Top 10 Risk Drivers (Mean |SHAP|)', fontsize=11, fontweight='bold')
axes[2].set_xlabel('Mean |SHAP Value| (Log-Odds Impact)')
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('model_comparison_stage6.png', dpi=200, bbox_inches='tight')

artifact_dir = r'C:\Users\anura\.gemini\antigravity-ide\brain\d38f9112-50c0-4e02-ab11-db986c0be355'
if os.path.exists(artifact_dir):
    import shutil
    shutil.copy('model_comparison_stage6.png', os.path.join(artifact_dir, 'model_comparison_stage6.png'))

print('\nModel comparison visual successfully saved to: model_comparison_stage6.png')
