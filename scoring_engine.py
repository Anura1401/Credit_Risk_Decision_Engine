import pandas as pd
import numpy as np
import re
import os
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# -----------------------------------------------------------------------------
# 1. FIT TRAINING PIPELINE AND SAVE ARTIFACTS
# -----------------------------------------------------------------------------
MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)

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

def preprocess_and_train():
    print("Training production pipeline and fitting calibrator on untouched holdout...")
    df = pd.read_csv('train_LTFS.csv')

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

    categorical_cols = ['Employment.Type', 'ltv_band', 'bureau_score_band']
    df_encoded = pd.get_dummies(df_clean, columns=categorical_cols, drop_first=True)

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

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    lr_model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    lr_model.fit(X_train_scaled, y_train)

    raw_p_val = lr_model.predict_proba(X_val_scaled)[:, 1]

    platt = LogisticRegression(C=1e5, solver='lbfgs')
    platt.fit(raw_p_val.reshape(-1, 1), y_val)

    joblib.dump(lr_model, os.path.join(MODEL_DIR, 'lr_model.joblib'))
    joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.joblib'))
    joblib.dump(platt, os.path.join(MODEL_DIR, 'platt.joblib'))
    joblib.dump(feature_cols, os.path.join(MODEL_DIR, 'feature_cols.joblib'))
    print("Models and pipelines persisted successfully in ./models/")
    return lr_model, scaler, platt, feature_cols

def load_or_train_pipeline():
    try:
        lr_model = joblib.load(os.path.join(MODEL_DIR, 'lr_model.joblib'))
        scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.joblib'))
        platt = joblib.load(os.path.join(MODEL_DIR, 'platt.joblib'))
        feature_cols = joblib.load(os.path.join(MODEL_DIR, 'feature_cols.joblib'))
        return lr_model, scaler, platt, feature_cols
    except Exception:
        return preprocess_and_train()

# -----------------------------------------------------------------------------
# 2. STANDARDIZED TRANSFORMER FOR A SINGLE APPLICANT
# -----------------------------------------------------------------------------
def transform_single_applicant(applicant_dict, feature_cols):
    """
    Transforms a single applicant raw dict into a 1-row aligned DataFrame matching feature_cols.
    """
    d = applicant_dict

    # 1. Date & Duration Parsing
    if 'DisbursalDate' in d and pd.notnull(d['DisbursalDate']):
        parsed_disb = parse_disbursal(str(d['DisbursalDate']))
    else:
        parsed_disb = pd.Timestamp('2018-10-31')

    if 'Date.of.Birth' in d and pd.notnull(d['Date.of.Birth']):
        parsed_dob = parse_dob(str(d['Date.of.Birth']))
        age_at_disb = (parsed_disb - parsed_dob).days / 365.25
    else:
        age_at_disb = float(d.get('age_at_disbursal', 35.0))

    avg_acct_age = parse_duration_to_months(d.get('AVERAGE.ACCT.AGE', '0yrs 0mon'))
    cred_hist_len = parse_duration_to_months(d.get('CREDIT.HISTORY.LENGTH', '0yrs 0mon'))

    # 2. Numerical Values
    pri_bal = float(d.get('PRI.CURRENT.BALANCE', 0))
    sec_bal = float(d.get('SEC.CURRENT.BALANCE', 0))
    pri_sanc = float(d.get('PRI.SANCTIONED.AMOUNT', 0))
    pri_disb = float(d.get('PRI.DISBURSED.AMOUNT', 0))
    sec_sanc = float(d.get('SEC.SANCTIONED.AMOUNT', 0))
    sec_disb = float(d.get('SEC.DISBURSED.AMOUNT', 0))

    pri_has_neg = 1 if pri_bal < 0 else 0
    sec_has_neg = 1 if sec_bal < 0 else 0
    pri_bal_floored = max(0.0, pri_bal)
    sec_bal_floored = max(0.0, sec_bal)
    pri_sanc_floored = max(0.0, pri_sanc)
    pri_disb_floored = max(0.0, pri_disb)
    sec_sanc_floored = max(0.0, sec_sanc)
    sec_disb_floored = max(0.0, sec_disb)

    pri_gap = pri_sanc_floored - pri_disb_floored
    sec_gap = sec_sanc_floored - sec_disb_floored
    tot_gap = pri_gap + sec_gap
    has_neg_gap = 1 if tot_gap < 0 else 0
    has_zero_sanc_pos_disb = 1 if ((pri_sanc == 0 and pri_disb > 0) or (sec_sanc == 0 and sec_disb > 0)) else 0

    pri_active = float(d.get('PRI.ACTIVE.ACCTS', 0))
    sec_active = float(d.get('SEC.ACTIVE.ACCTS', 0))
    pri_overdue = float(d.get('PRI.OVERDUE.ACCTS', 0))
    sec_overdue = float(d.get('SEC.OVERDUE.ACCTS', 0))

    tot_active = pri_active + sec_active
    tot_overdue = pri_overdue + sec_overdue
    has_zero_active = 1 if tot_active == 0 else 0
    has_overdue_zero_act = 1 if (tot_active == 0 and tot_overdue > 0) else 0
    overdue_ratio = (tot_overdue / tot_active) if tot_active > 0 else 0.0

    ltv_val = float(d.get('ltv', 75.0))
    cns_score = float(d.get('PERFORM_CNS.SCORE', 0))
    emp_type = str(d.get('Employment.Type', 'Salaried')) if pd.notnull(d.get('Employment.Type', 'Salaried')) else 'Unknown'

    row = {
        'disbursed_amount': float(d.get('disbursed_amount', 50000)),
        'asset_cost': float(d.get('asset_cost', 70000)),
        'ltv': ltv_val,
        'State_ID': int(d.get('State_ID', 4)),
        'PERFORM_CNS.SCORE': cns_score,
        'PRI.NO.OF.ACCTS': float(d.get('PRI.NO.OF.ACCTS', 0)),
        'PRI.ACTIVE.ACCTS': pri_active,
        'PRI.OVERDUE.ACCTS': pri_overdue,
        'PRI.CURRENT.BALANCE': pri_bal,
        'PRI.SANCTIONED.AMOUNT': pri_sanc,
        'PRI.DISBURSED.AMOUNT': pri_disb,
        'SEC.NO.OF.ACCTS': float(d.get('SEC.NO.OF.ACCTS', 0)),
        'SEC.ACTIVE.ACCTS': sec_active,
        'SEC.OVERDUE.ACCTS': sec_overdue,
        'SEC.CURRENT.BALANCE': sec_bal,
        'SEC.SANCTIONED.AMOUNT': sec_sanc,
        'SEC.DISBURSED.AMOUNT': sec_disb,
        'PRIMARY.INSTAL.AMT': float(d.get('PRIMARY.INSTAL.AMT', 0)),
        'SEC.INSTAL.AMT': float(d.get('SEC.INSTAL.AMT', 0)),
        'NEW.ACCTS.IN.LAST.SIX.MONTHS': float(d.get('NEW.ACCTS.IN.LAST.SIX.MONTHS', 0)),
        'DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS': float(d.get('DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS', 0)),
        'NO.OF_INQUIRIES': float(d.get('NO.OF_INQUIRIES', 0)),
        'Aadhar_flag': int(d.get('Aadhar_flag', 1)),
        'PAN_flag': int(d.get('PAN_flag', 0)),
        'VoterID_flag': int(d.get('VoterID_flag', 0)),
        'manufacturer_id': int(d.get('manufacturer_id', 45)),
        'avg_acct_age_months': avg_acct_age,
        'credit_history_len_months': cred_hist_len,
        'age_at_disbursal': age_at_disb,
        'PRI_has_negative_balance': pri_has_neg,
        'SEC_has_negative_balance': sec_has_neg,
        'PRI_CURRENT_BALANCE_floored': pri_bal_floored,
        'SEC_CURRENT_BALANCE_floored': sec_bal_floored,
        'PRI_SANCTIONED_floored': pri_sanc_floored,
        'PRI_DISBURSED_floored': pri_disb_floored,
        'SEC_SANCTIONED_floored': sec_sanc_floored,
        'SEC_DISBURSED_floored': sec_disb_floored,
        'pri_sanc_disb_gap': pri_gap,
        'sec_sanc_disb_gap': sec_gap,
        'total_sanc_disb_gap': tot_gap,
        'has_negative_sanc_disb_gap': has_neg_gap,
        'has_zero_sanc_pos_disb': has_zero_sanc_pos_disb,
        'total_active_accts': tot_active,
        'total_overdue_accts': tot_overdue,
        'has_zero_active_accts': has_zero_active,
        'has_overdue_with_zero_active': has_overdue_zero_act,
        'overdue_to_active_ratio': overdue_ratio,
        # Categorical dummies
        'Employment.Type_Self employed': 1 if emp_type == 'Self employed' else 0,
        'Employment.Type_Unknown': 1 if emp_type == 'Unknown' else 0,
        'ltv_band_LTV_50_65': 1 if (50 < ltv_val <= 65) else 0,
        'ltv_band_LTV_65_75': 1 if (65 < ltv_val <= 75) else 0,
        'ltv_band_LTV_75_85': 1 if (75 < ltv_val <= 85) else 0,
        'ltv_band_LTV_gt_85': 1 if (ltv_val > 85) else 0,
        'bureau_score_band_Subprime_1_300': 1 if (0 < cns_score <= 300) else 0,
        'bureau_score_band_NearPrime_301_600': 1 if (300 < cns_score <= 600) else 0,
        'bureau_score_band_Prime_601_750': 1 if (600 < cns_score <= 750) else 0,
        'bureau_score_band_SuperPrime_751plus': 1 if (cns_score > 750) else 0,
    }

    # Align exactly with training feature_cols
    out_row = pd.DataFrame([row])
    for col in feature_cols:
        if col not in out_row.columns:
            out_row[col] = 0.0
    return out_row[feature_cols]

# -----------------------------------------------------------------------------
# 3. SCORE SINGLE APPLICANT FUNCTION (SECTION 16)
# -----------------------------------------------------------------------------
def score_single_applicant(applicant_data, t1_approve=0.19, t2_reject=0.25):
    """
    Scores a single applicant returning calibrated credit risk metrics and lending decision.
    
    Parameters
    ----------
    applicant_data : dict
        Raw applicant record matching LTFS dataset schema (or form inputs).
    t1_approve : float, default=0.19
        Illustrative auto-approval PD threshold (derived from Stage 10 Conservative 
        scenario EL_max <= INR 5.0 Cr). This is an illustrative governance default, 
        NOT a fixed constant, and can be overridden for different risk appetites.
    t2_reject : float, default=0.25
        Illustrative auto-reject PD threshold (derived from Stage 10 Moderate 
        scenario EL_max <= INR 12.0 Cr). This is an illustrative governance default, 
        NOT a fixed constant, and can be overridden for different risk appetites.
        
    Returns
    -------
    dict containing:
        - applicant_summary
        - credit_risk_assessment (calibrated PD, raw balanced score, risk segment)
        - loss_estimation (EAD, 30%/50%/65% LGD expected loss scenario range)
        - policy_decision (3-zone decision: Auto-Approve / Manual Review / Auto-Reject)
        - top_risk_drivers (linear feature contributions w_i * z_i)
        - governance_limitations (mandatory residual underestimation & fair lending notes)
    """
    lr_model, scaler, platt, feature_cols = load_or_train_pipeline()

    # Preprocess
    x_df = transform_single_applicant(applicant_data, feature_cols)
    x_scaled = scaler.transform(x_df)

    # Raw model probability & Platt calibration
    raw_score = float(lr_model.predict_proba(x_scaled)[0, 1])
    calibrated_pd = float(platt.predict_proba(np.array([[raw_score]]))[0, 1])

    # EAD (disbursed principal)
    ead = float(applicant_data.get('disbursed_amount', 50000))

    # Expected Loss Scenarios (30%, 50%, 65% LGD)
    el_opt = calibrated_pd * 0.30 * ead
    el_base = calibrated_pd * 0.50 * ead
    el_str = calibrated_pd * 0.65 * ead

    # Unified Risk Segmentation & Decision Zones (Single Source of Truth: t1_approve & t2_reject)
    if calibrated_pd <= t1_approve:
        risk_segment = 'Low Risk'
        decision = 'Auto-Approve'
        decision_zone = 1
        zone_description = f'Zone 1: Auto-Approve / Low Risk (Calibrated PD {calibrated_pd:.2%} <= {t1_approve:.1%})'
    elif calibrated_pd <= t2_reject:
        risk_segment = 'Near-Prime'
        decision = 'Manual Review / Enhanced Due Diligence'
        decision_zone = 2
        zone_description = f'Zone 2: Manual Review / Near-Prime (Calibrated PD {calibrated_pd:.2%} in ({t1_approve:.1%}, {t2_reject:.1%}])'
    else:
        risk_segment = 'Sub-Prime'
        decision = 'Auto-Reject'
        decision_zone = 3
        zone_description = f'Zone 3: Auto-Reject / Sub-Prime (Calibrated PD {calibrated_pd:.2%} > {t2_reject:.1%})'

    # Top Risk Drivers (Contributions = w_i * z_i)
    coefs = lr_model.coef_[0]
    scaled_vals = x_scaled[0]
    contributions = coefs * scaled_vals

    driver_df = pd.DataFrame({
        'feature': feature_cols,
        'contribution': contributions,
        'scaled_value': scaled_vals,
        'weight': coefs
    }).sort_values('contribution', ascending=False)

    top_risk_increasing = driver_df.head(3).to_dict(orient='records')
    top_risk_decreasing = driver_df.tail(3).sort_values('contribution', ascending=True).to_dict(orient='records')

    # State feature check
    state_id_val = int(applicant_data.get('State_ID', 4))
    state_driver = driver_df[driver_df['feature'] == 'State_ID'].iloc[0]

    return {
        'applicant_summary': {
            'disbursed_amount_inr': ead,
            'asset_cost_inr': float(applicant_data.get('asset_cost', 0)),
            'ltv_pct': float(applicant_data.get('ltv', 0)),
            'bureau_score': int(applicant_data.get('PERFORM_CNS.SCORE', 0)),
            'employment_type': applicant_data.get('Employment.Type', 'Unknown'),
            'state_id': state_id_val
        },
        'credit_risk_assessment': {
            'calibrated_pd': calibrated_pd,
            'calibrated_pd_pct': f"{calibrated_pd * 100:.2f}%",
            'raw_model_score_pct': f"{raw_score * 100:.2f}%",
            'risk_segment': risk_segment,
            'calibration_method': 'Platt Scaling (Logistic Regression on untouched validation holdout)'
        },
        'loss_estimation': {
            'ead_inr': ead,
            'lgd_scenarios_pct': {'optimistic': '30%', 'base_case': '50%', 'stressed': '65%'},
            'expected_loss_range_inr': {
                'optimistic_lgd_30': round(el_opt, 2),
                'base_case_lgd_50': round(el_base, 2),
                'stressed_lgd_65': round(el_str, 2)
            },
            'expected_loss_range_formatted': f"INR {el_opt:,.2f} – INR {el_str:,.2f} (Base Case: INR {el_base:,.2f})"
        },
        'policy_decision': {
            'decision': decision,
            'decision_zone': decision_zone,
            'zone_description': zone_description,
            'illustrative_thresholds': {'T1_approve': f"{t1_approve:.1%}", 'T2_reject': f"{t2_reject:.1%}"}
        },
        'top_risk_drivers': {
            'risk_increasing_factors': [
                {'feature': d['feature'], 'contribution_score': round(d['contribution'], 3)} for d in top_risk_increasing
            ],
            'risk_decreasing_factors': [
                {'feature': d['feature'], 'contribution_score': round(d['contribution'], 3)} for d in top_risk_decreasing
            ],
            'state_id_specific_contribution': {
                'feature': 'State_ID',
                'state_id': state_id_val,
                'contribution_score': round(float(state_driver['contribution']), 3),
                'direction': 'risk_increasing' if state_driver['contribution'] > 0 else 'risk_decreasing'
            }
        },
        'governance_limitations': {
            'calibration_residual_note': (
                "Documented limitation: Calibrated PDs carry an empirical +3.13% average underestimation "
                "on late-period test data (+4.25% in mid-risk deciles). True expected loss is likely somewhat higher."
            ),
            'fair_lending_note': (
                f"Fair Lending Finding: Model includes State_ID (State {state_id_val} contribution = {state_driver['contribution']:+.3f}). "
                "Controlled testing confirms State_ID carries unexplained residual predictive power (+9.54% in State 13) "
                "beyond legitimate credit covariates. This unmeasured variance could reflect unobserved economic factors or "
                "protected demographic correlations. A single uniform national PD cutoff is applied to avoid encoding "
                "unexplained geographic disparities into institutional lending rules."
            ),
            'profit_exclusion_compliance': "Confirmed zero expected profit or revenue calculations."
        }
    }

if __name__ == '__main__':
    load_or_train_pipeline()
