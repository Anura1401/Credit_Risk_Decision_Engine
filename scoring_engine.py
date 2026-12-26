"""Individual scoring using the policy simulator's fitted model."""
import os
from functools import lru_cache
import pandas as pd
from risk_pipeline import train
from economics import Terms, assess


@lru_cache(maxsize=1)
def load_or_train_pipeline():
    return train(pd.read_csv(os.environ.get('LTFS_CSV', 'train_LTFS.csv')))[0]


def score_single_applicant(applicant_data, t1_approve=0.19, t2_reject=0.25, *, model=None, terms=None):
    """Score a complete LTFS row. Both thresholds are illustrative."""
    if not 0 <= t1_approve <= t2_reject <= 1:
        raise ValueError('Invalid decision thresholds')
    if model is None:
        model = load_or_train_pipeline()
    matrix = model.matrix(pd.DataFrame([applicant_data]))
    lr_model = model.lr
    feature_cols = model.columns
    x_scaled = matrix.to_numpy()
    raw_score = float(lr_model.predict_proba(matrix)[0, 1])
    calibrated_pd = float(model.platt.predict_proba([[raw_score]])[0, 1])
    ead = float(applicant_data['disbursed_amount'])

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
    state_effect = driver_df.loc[driver_df.feature == f'state_{state_id_val}', 'contribution'].sum()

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
        'economic_scenario': assess(ead, calibrated_pd, terms or Terms()),
        # Legacy PD-only benchmark retained for existing callers.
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
                'contribution_score': round(float(state_effect), 3),
                'direction': 'risk_increasing' if state_effect > 0 else ('risk_decreasing' if state_effect < 0 else 'neutral')
            }
        },
        'governance_limitations': {
            'calibration_residual_note': 'Check out-of-time calibration before interpreting loss scenarios.',
            'fair_lending_note': 'State is a categorical predictor. Audit geographic disparities separately.',
            'scope': 'Illustrative terms only. No observed profit or lifetime loss data.'
        }
    }
