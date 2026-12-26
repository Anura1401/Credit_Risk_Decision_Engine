import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import joblib

from scoring_engine import score_single_applicant

# -----------------------------------------------------------------------------
# 1. PAGE CONFIG & MODERN ADAPTIVE DESIGN SYSTEM (LIGHT & DARK MODE READY)
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Credit Risk Decision Engine",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Adaptive Modern FinTech CSS Theme (Works in Light & Dark Mode)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    code, pre {
        font-family: 'JetBrains Mono', monospace !important;
    }
    
    /* Compact, Sleek Header Bar */
    .top-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.6rem 1rem;
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 10px;
        margin-bottom: 1.2rem;
    }
    
    .top-header-title {
        font-size: 1.15rem;
        font-weight: 700;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    .status-pill {
        background: rgba(16, 185, 129, 0.12);
        color: #059669;
        border: 1px solid rgba(16, 185, 129, 0.3);
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    
    .tag-pill {
        background: rgba(148, 163, 184, 0.12);
        color: #475569;
        border: 1px solid rgba(148, 163, 184, 0.25);
        padding: 0.2rem 0.5rem;
        border-radius: 6px;
        font-size: 0.72rem;
        font-weight: 500;
    }

    /* Adaptive Bento KPI Card */
    .card-kpi {
        background: rgba(248, 250, 252, 0.7);
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
        margin-bottom: 0.5rem;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    
    @media (prefers-color-scheme: dark) {
        .card-kpi {
            background: #131B2E;
            border-color: rgba(255, 255, 255, 0.08);
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.2);
        }
    }
    
    .card-kpi:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.06);
    }
    
    .card-kpi-label {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748B;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    
    .card-kpi-value {
        font-size: 1.75rem;
        font-weight: 800;
        margin: 0.3rem 0 0.1rem 0;
        letter-spacing: -0.02em;
    }
    
    .card-kpi-sub {
        font-size: 0.78rem;
        color: #64748B;
        font-weight: 500;
    }
    
    /* Decision Banners */
    .banner-approve {
        background: rgba(16, 185, 129, 0.12);
        border: 1.5px solid #10B981;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        color: #065F46;
    }
    
    .banner-review {
        background: rgba(245, 158, 11, 0.12);
        border: 1.5px solid #F59E0B;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        color: #92400E;
    }
    
    .banner-reject {
        background: rgba(239, 68, 68, 0.12);
        border: 1.5px solid #EF4444;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        color: #991B1B;
    }
    
    @media (prefers-color-scheme: dark) {
        .banner-approve { color: #34D399; background: rgba(16, 185, 129, 0.2); }
        .banner-review { color: #FBBF24; background: rgba(245, 158, 11, 0.2); }
        .banner-reject { color: #F87171; background: rgba(239, 68, 68, 0.2); }
    }
    
    .banner-title {
        font-size: 1.4rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }
    
    .banner-sub {
        font-size: 0.9rem;
        font-weight: 500;
        opacity: 0.9;
    }
    
    /* Governance & Disclaimer Boxes */
    .box-info {
        background: rgba(59, 130, 246, 0.07);
        border: 1px solid rgba(59, 130, 246, 0.2);
        border-left: 4px solid #3B82F6;
        border-radius: 8px;
        padding: 0.85rem 1.1rem;
        font-size: 0.86rem;
        margin: 0.8rem 0;
        line-height: 1.5;
    }
    
    .box-alert {
        background: rgba(245, 158, 11, 0.08);
        border: 1px solid rgba(245, 158, 11, 0.25);
        border-left: 4px solid #F59E0B;
        border-radius: 8px;
        padding: 0.85rem 1.1rem;
        font-size: 0.86rem;
        margin: 0.8rem 0;
        line-height: 1.5;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. DATA LOADING (CACHED)
# -----------------------------------------------------------------------------
from risk_pipeline import train, policy_grid
from economics import Terms, schedule, portfolio
from drift import rates, mix_shift, GROUPS, rolling


@st.cache_resource
def load_app_data(csv_path, modified_ns):
    model, test, val = train(pd.read_csv(csv_path), return_validation=True)
    return model, test, policy_grid(test), val


csv_path = os.environ.get('LTFS_CSV', 'train_LTFS.csv')
if not os.path.exists(csv_path):
    st.error('Place train_LTFS.csv in the project directory to rebuild the shared model. Legacy scores are incompatible.')
    st.stop()
model, test_df, policy_df, val_df = load_app_data(csv_path, os.stat(csv_path).st_mtime_ns)
from sklearn.metrics import roc_auc_score, brier_score_loss
observed = test_df.loan_default
predicted = test_df.calibrated_pd

# -----------------------------------------------------------------------------
# 3. COMPACT TOP HEADER BAR
# -----------------------------------------------------------------------------
st.markdown("""
<div class='top-header'>
    <div class='top-header-title'>
        <span>🛡️</span> <b>Credit Risk Decision Engine</b> <span style='font-size: 0.85rem; font-weight: 400; opacity: 0.7;'>| LTFS Vehicle Portfolio (N = 233,154)</span>
    </div>
    <div style='display: flex; gap: 0.5rem; align-items: center;'>
        <span class='tag-pill'>Champion: Logistic Scorecard</span>
        <span class='tag-pill'>Platt Scaled</span>
        <span class='status-pill'>Research simulation</span>
    </div>
</div>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 4. SIDEBAR NAVIGATION
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🧭 **Navigation**")
    view_mode = st.radio(
        "Select Workspace:",
        [
            "📊 Portfolio Overview & Governance",
            "Lending economics",
            "⚖️ Policy & Cutoff Simulator",
            "🔍 Single-Applicant Underwriting Lookup"
        ],
        index=0
    )
    
    st.markdown("---")
    st.markdown("### 📋 **Model Governance**")
    st.caption("**Champion Model:** Balanced Logistic Regression")
    st.caption(f"ROC-AUC {roc_auc_score(observed, predicted):.4f} · Brier {brier_score_loss(observed, predicted):.4f}")
    st.caption("**Recovery Scenarios:** 30% (Opt), 50% (Base), 65% (Stress)")
    
    st.markdown("---")
    st.caption("Research simulation. Loss scenarios assume recovery rates.")

    with st.expander("Loan assumptions · illustrative"):
        rate_input = st.number_input("Annual lending rate (%)", 0., 100., 18.)
        funding = st.number_input("Annual funding rate (%)", 0., 100., 9.)
        months = st.number_input("Term in months", 1, 360, 24)
        cost = st.number_input("Upfront cost per loan (INR)", 0., 1000000., 1000.)
        conversion = st.number_input("Events leading to loss path (%)", 0., 100., 50.)
        lgd = st.number_input("Loss severity on loss path (%)", 0., 100., 50.)
        delay = st.number_input("Recovery month", 1, 360, 6)
        cap = st.number_input("Event risk cap (%)", 0., 100., 25.)
    terms = Terms(rate_input/100, funding/100, months, cost, lgd/100, conversion/100, delay, cap/100)

# Universal Plotly Theme Helper
def get_chart_layout(title="", height=350):
    return dict(
        title=dict(text=title, font=dict(family="Plus Jakarta Sans", size=13, weight=700)),
        template="plotly_white",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0.02)',
        font=dict(family="Plus Jakarta Sans", size=11),
        margin=dict(l=20, r=20, t=40, b=20),
        height=height,
        xaxis=dict(gridcolor="rgba(128,128,128,0.15)"),
        yaxis=dict(gridcolor="rgba(128,128,128,0.15)")
    )

# =============================================================================
# VIEW 1: PORTFOLIO OVERVIEW & GOVERNANCE
# =============================================================================
if view_mode == "📊 Portfolio Overview & Governance":
    st.subheader("Out-of-time portfolio")
    st.caption(f"Disbursed {test_df.parsed_disbursal.min():%d %b %Y} through {test_df.parsed_disbursal.max():%d %b %Y}")
    metrics = st.columns(4)
    metrics[0].metric("Test loans", f"{len(test_df):,}")
    metrics[1].metric("Mean predicted risk", f"{predicted.mean():.2%}")
    metrics[2].metric("Observed event rate", f"{observed.mean():.2%}")
    metrics[3].metric("Observed minus predicted", f"{100*(observed.mean()-predicted.mean()):+.2f} pp")
    st.subheader("Calibration by predicted risk")
    groups = pd.qcut(predicted, 10, duplicates="drop")
    audit = test_df.groupby(groups, observed=True).agg(
        loans=("loan_default", "size"), predicted=("calibrated_pd", "mean"),
        observed=("loan_default", "mean")).reset_index(drop=True)
    audit.index += 1
    st.plotly_chart(px.line(audit, x=audit.index, y=["predicted", "observed"], markers=True, labels={"index": "Risk group", "value": "Event rate"}))
    st.dataframe(audit)
    st.caption("Groups run from lowest to highest predicted risk. The event is the dataset label, not a measured lifetime loss.")
    st.subheader("Where did risk change?")
    st.caption("Calibration period versus test period. Gap = observed minus predicted in percentage points.")
    key = st.selectbox("Group by", GROUPS)
    shift = mix_shift(val_df, test_df, key)
    st.write(f"Change in group shares {shift['mix_pp']:+.2f} pp · Change within groups {shift['within_pp']:+.2f} pp")
    st.caption(f"Shared groups cover {shift['earlier_coverage']:.1%} and {shift['later_coverage']:.1%} of each period. This comparison does not establish cause.")
    st.dataframe(rates(test_df, key))
    st.dataframe(rates(test_df, 'parsed_disbursal'))
    st.caption("Weekly recalibration is a retrospective check. Repayment outcome availability dates are missing.")
    if st.button("Compare frozen and prior-week calibration"):
        st.dataframe(rolling(pd.read_csv(csv_path)))
    with st.expander("Archived analysis from the previous model"):
        st.warning("All figures and conclusions below refer to the earlier split and model. They do not evaluate this refit.")
        st.markdown("### **Portfolio Risk & Model Governance Overview**")
        st.caption("Executive audit of scorecard calibration, portfolio loss horizon, and geographic state parity.")

        # Executive KPI Cards
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown("""
            <div class='card-kpi'>
                <div class='card-kpi-label'><span>Test Portfolio EAD</span> <span>💳</span></div>
                <div class='card-kpi-value' style='color: #2563EB;'>₹197.26 Cr</div>
                <div class='card-kpi-sub'>34,974 Active Test Loans</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown("""
            <div class='card-kpi'>
                <div class='card-kpi-label'><span>Observed Default Rate</span> <span>📈</span></div>
                <div class='card-kpi-value' style='color: #DC2626;'>26.36%</div>
                <div class='card-kpi-sub'>+5.78% Late-Period Drift</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown("""
            <div class='card-kpi'>
                <div class='card-kpi-label'><span>Scorecard PSI</span> <span>⚡</span></div>
                <div class='card-kpi-value' style='color: #059669;'>0.0029</div>
                <div class='card-kpi-sub'>High Stability (&lt; 0.10)</div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown("""
            <div class='card-kpi'>
                <div class='card-kpi-label'><span>Expected Loss Range</span> <span>🛡️</span></div>
                <div class='card-kpi-value' style='color: #7C3AED;'>₹14.2–30.7 Cr</div>
                <div class='card-kpi-sub'>Base Case: ₹23.60 Cr (50% LGD)</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Governance Tabs
        tab1, tab2, tab3, tab4 = st.tabs([
            "🎯 Scorecard & Calibration",
            "📊 Portfolio Expected Loss",
            "⚖️ Fair Lending & State Disparity",
            "🌊 Concept Drift Deepdive"
        ])

        with tab1:
            st.markdown("##### **1. Production Scorecard vs. Benchmark & Platt Reliability Curve**")
            g1, g2 = st.columns(2)
            with g1:
                st.markdown("""
                **Model Selection & Performance Summary:**
                - **Champion (Logistic Regression):** ROC-AUC = `0.6246`, PR-AUC = `0.3545`, Test Brier = `0.1881`
                - **Challenger (XGBoost Benchmark):** ROC-AUC = `0.6420`, PR-AUC = `0.3757`, Test Brier = `0.1832`
                - **Selection Rationale:** Under Section 9.3 governance rules, Logistic Regression was selected as production champion to guarantee full linear odds-ratio auditability and regulatory transparency.
                """)
                
                comp_table = pd.DataFrame({
                    'Dimension': ['ROC-AUC Score', 'PR-AUC Score', 'Brier Score (Calibrated)', 'Interpretability', 'Governance Role'],
                    'Logistic Scorecard': ['0.6246', '0.3545', '0.1881', 'Linear Log-Odds (w_i · z_i)', 'Production Champion'],
                    'XGBoost Benchmark': ['0.6420', '0.3757', '0.1832', 'Non-linear Tree Ensemble', 'Challenger Benchmark']
                })
                st.dataframe(comp_table, hide_index=True, use_container_width=True)

            with g2:
                pred_dec = [9.96, 13.91, 16.92, 19.89, 22.84, 25.80, 28.76, 31.72, 34.73, 37.86]
                obs_dec = [11.08, 16.32, 18.52, 23.63, 27.24, 29.80, 32.74, 35.97, 37.77, 40.47]
                
                fig_rel = go.Figure()
                fig_rel.add_trace(go.Scatter(x=pred_dec, y=obs_dec, mode='lines+markers', name='Test Holdout Calibration', line=dict(color='#2563EB', width=2.5)))
                fig_rel.add_trace(go.Scatter(x=[5, 45], y=[5, 45], mode='lines', name='Perfect Baseline (y=x)', line=dict(color='#94A3B8', dash='dash')))
                fig_rel.update_layout(get_chart_layout("Reliability Diagram (Held-Out Test Set)", height=320), xaxis_title="Calibrated Predicted PD (%)", yaxis_title="Observed Default Rate (%)")
                st.plotly_chart(fig_rel, use_container_width=True)

            st.markdown("""
            <div class='box-alert'>
                <b>Mandatory Calibration Audit Note:</b> Platt-calibrated PDs exhibit an empirical +3.13% average underestimation on late-period test data (+4.25% in mid-risk deciles 4–9). Out-of-sample expected loss is therefore likely somewhat higher than base projections.
            </div>
            """, unsafe_allow_html=True)

        with tab2:
            st.markdown("##### **2. Portfolio Capital at Risk across LGD Scenarios**")
            st.caption("Expected Loss ($EL = PD \\times LGD \\times EAD$) across standard secured-retail recovery bounds.")
            
            l1, l2, l3 = st.columns(3)
            with l1:
                st.metric("Optimistic Scenario (30% LGD)", "₹14.16 Cr", "7.18% of Principal")
            with l2:
                st.metric("Base Case Benchmark (50% LGD)", "₹23.60 Cr", "11.96% of Principal")
            with l3:
                st.metric("Stressed Liquidation (65% LGD)", "₹30.68 Cr", "15.55% of Principal")

            fig_el_sc = go.Figure()
            fig_el_sc.add_trace(go.Bar(
                x=['Optimistic (30% LGD)', 'Base Case (50% LGD)', 'Stressed (65% LGD)'],
                y=[14.16, 23.60, 30.68],
                marker_color=['#10B981', '#6366F1', '#EF4444'],
                text=['₹14.16 Cr (7.18%)', '₹23.60 Cr (11.96%)', '₹30.68 Cr (15.55%)'],
                textposition='auto'
            ))
            fig_el_sc.update_layout(get_chart_layout("Expected Loss by LGD Scenario (INR Crore)", height=300), yaxis_title="Expected Loss (INR Crore)")
            st.plotly_chart(fig_el_sc, use_container_width=True)

        with tab3:
            st.markdown("##### **3. Fair Lending Risk & State Selection Parity**")
            st.markdown("""
            <div class='box-alert'>
                <b>Fair Lending Risk Finding:</b> Controlled residual testing (model without <code>State_ID</code>) confirms that <b>State 13 ($N = 2,631$) displays an observed default rate of $35.42\%$ against a covariate-predicted PD of $25.88\%$ — a $+9.54\%$ unexplained residual default excess</b>.<br>
                Because this residual could reflect unmeasured economic factors or protected demographic correlations, <b>applying a single uniform national cutoff (rather than state-differentiated thresholds) is the required policy governance standard</b>.
            </div>
            """, unsafe_allow_html=True)

            state_records = [
                {"State": "State 4", "Sample N": 6435, "Portfolio Share": "18.4%", "Mean PD": "21.83%", "Realized Default": "26.31%", "Approval (25% Cutoff)": 68.58, "Parity Ratio": 1.13, "80% Rule Compliance": "Compliant"},
                {"State": "State 3", "Sample N": 6333, "Portfolio Share": "18.1%", "Mean PD": "21.53%", "Realized Default": "22.45%", "Approval (25% Cutoff)": 69.87, "Parity Ratio": 1.15, "80% Rule Compliance": "Compliant"},
                {"State": "State 6", "Sample N": 4628, "Portfolio Share": "13.2%", "Mean PD": "22.47%", "Realized Default": "25.80%", "Approval (25% Cutoff)": 63.72, "Parity Ratio": 1.05, "80% Rule Compliance": "Compliant"},
                {"State": "State 13", "Sample N": 2631, "Portfolio Share": "7.5%", "Mean PD": "27.72%", "Realized Default": "35.42%", "Approval (25% Cutoff)": 33.33, "Parity Ratio": 0.55, "80% Rule Compliance": "Fails 80% Rule"},
                {"State": "State 5", "Sample N": 2355, "Portfolio Share": "6.7%", "Mean PD": "20.64%", "Realized Default": "24.25%", "Approval (25% Cutoff)": 73.72, "Parity Ratio": 1.21, "80% Rule Compliance": "Compliant"},
                {"State": "State 9", "Sample N": 1893, "Portfolio Share": "5.4%", "Mean PD": "24.35%", "Realized Default": "26.36%", "Approval (25% Cutoff)": 52.98, "Parity Ratio": 0.87, "80% Rule Compliance": "Compliant"},
                {"State": "State 8", "Sample N": 1827, "Portfolio Share": "5.2%", "Mean PD": "22.90%", "Realized Default": "28.90%", "Approval (25% Cutoff)": 59.77, "Parity Ratio": 0.98, "80% Rule Compliance": "Compliant"},
                {"State": "State 14", "Sample N": 1433, "Portfolio Share": "4.1%", "Mean PD": "25.33%", "Realized Default": "31.75%", "Approval (25% Cutoff)": 41.87, "Parity Ratio": 0.69, "80% Rule Compliance": "Fails 80% Rule"},
                {"State": "State 1", "Sample N": 1168, "Portfolio Share": "3.3%", "Mean PD": "20.61%", "Realized Default": "22.52%", "Approval (25% Cutoff)": 74.23, "Parity Ratio": 1.22, "80% Rule Compliance": "Compliant"},
                {"State": "State 11", "Sample N": 964, "Portfolio Share": "2.8%", "Mean PD": "25.44%", "Realized Default": "21.27%", "Approval (25% Cutoff)": 47.82, "Parity Ratio": 0.79, "80% Rule Compliance": "Fails 80% Rule"},
                {"State": "State 15", "Sample N": 953, "Portfolio Share": "2.7%", "Mean PD": "26.51%", "Realized Default": "26.97%", "Approval (25% Cutoff)": 41.03, "Parity Ratio": 0.68, "80% Rule Compliance": "Fails 80% Rule"},
                {"State": "State 7", "Sample N": 797, "Portfolio Share": "2.3%", "Mean PD": "22.89%", "Realized Default": "25.22%", "Approval (25% Cutoff)": 61.48, "Parity Ratio": 1.01, "80% Rule Compliance": "Compliant"},
                {"State": "State 17", "Sample N": 778, "Portfolio Share": "2.2%", "Mean PD": "24.92%", "Realized Default": "29.82%", "Approval (25% Cutoff)": 45.37, "Parity Ratio": 0.75, "80% Rule Compliance": "Fails 80% Rule"},
                {"State": "State 18", "Sample N": 702, "Portfolio Share": "2.0%", "Mean PD": "27.97%", "Realized Default": "26.92%", "Approval (25% Cutoff)": 33.76, "Parity Ratio": 0.56, "80% Rule Compliance": "Fails 80% Rule"},
                {"State": "State 2", "Sample N": 577, "Portfolio Share": "1.6%", "Mean PD": "21.02%", "Realized Default": "33.62%", "Approval (25% Cutoff)": 75.56, "Parity Ratio": 1.24, "80% Rule Compliance": "Compliant"},
                {"State": "State 10", "Sample N": 481, "Portfolio Share": "1.4%", "Mean PD": "23.04%", "Realized Default": "22.45%", "Approval (25% Cutoff)": 61.12, "Parity Ratio": 1.01, "80% Rule Compliance": "Compliant"},
                {"State": "State 16", "Sample N": 422, "Portfolio Share": "1.2%", "Mean PD": "27.61%", "Realized Default": "23.46%", "Approval (25% Cutoff)": 35.78, "Parity Ratio": 0.59, "80% Rule Compliance": "Fails 80% Rule"},
                {"State": "State 12", "Sample N": 351, "Portfolio Share": "1.0%", "Mean PD": "21.49%", "Realized Default": "38.18%", "Approval (25% Cutoff)": 74.36, "Parity Ratio": 1.22, "80% Rule Compliance": "Compliant"}
            ]
            s_df = pd.DataFrame(state_records)
            
            fig_st = px.bar(
                s_df,
                x='Parity Ratio',
                y='State',
                orientation='h',
                color='80% Rule Compliance',
                color_discrete_map={'Compliant': '#2563EB', 'Fails 80% Rule': '#DC2626'},
                title="Selection Parity Ratio by State (Moderate 25% Cutoff, N >= 150)"
            )
            fig_st.add_vline(x=1.0, line_dash="dash", line_color="#475569", annotation_text="Parity Baseline (1.00)")
            fig_st.add_vline(x=0.8, line_dash="dot", line_color="#DC2626", annotation_text="80% Disparate Impact (0.80)")
            fig_st.update_layout(get_chart_layout(height=450))
            st.plotly_chart(fig_st, use_container_width=True)
            st.dataframe(s_df, hide_index=True, use_container_width=True)

        with tab4:
            st.markdown("##### **4. Covariate Stability vs. Verified Concept Drift**")
            st.markdown("""
            - **Covariate Stability:** Key borrower attributes (`PERFORM_CNS.SCORE`, `ltv`, tradelines) demonstrated high temporal stability ($\text{PSI} < 0.012$). `asset_cost` shifted moderately ($\text{PSI} = 0.1896$) but has near-zero correlation with default ($r = 0.014$).
            - **Outcome Drift:** Default rates rose across *all* borrower segments in late October (Super-Prime default rate rose from 9.98% to 15.36%).
            - **Operational Non-Processing Dates:** Zero-volume disbursal days matched verified Indian holidays (Aug 15 Independence Day, Oct 2 Gandhi Jayanti, and clearing weekends).
            """)

    # =============================================================================
    # VIEW 2: POLICY & CUTOFF SIMULATOR (FIXED DUAL-AXIS CHART)
    # =============================================================================
elif view_mode == "Lending economics":
    st.subheader("Portfolio stress test")
    st.write("Change loan assumptions in the sidebar. Each row keeps the same borrowers across scenarios.")
    st.warning("Hypothetical terms on historically disbursed loans. The dataset does not measure lifetime losses or profit.")
    pools = portfolio(test_df.ead, predicted, terms)
    st.dataframe(pools.style.format(precision=0, thousands=","))
    st.caption("Review and decline rows show what those pools would be worth if funded. Only the Approve row counts as automatically funded.")
    st.write("Decline above the risk cap or at negative base NPV. Approve only with positive base and adverse NPV. Review the remainder.")
    st.write("Adverse multiplies event probability by 1.25 and adds 10 percentage points to severity and 2 to funding. Severe uses 1.5, 20 and 4. Rates are capped at 100%.")
    st.caption("Cash flows use the funding rate as the discount rate. Performing loans pay monthly. Loss cases pay only the assumed recovery. The upfront cost is charged once.")
    st.caption("Open the single-applicant view to inspect an amortisation schedule and break-even probability.")

elif view_mode == "⚖️ Policy & Cutoff Simulator":
    st.info("Legacy cutoff benchmark only. Use Lending economics for cash-flow decisions.")
    st.markdown("### **Interactive Lending Policy & Threshold Simulator**")
    st.caption("Simulate portfolio approval volume, realized default rates, and expected loss scenario ranges under adjustable PD thresholds.")

    st.markdown("""
    <div class='box-info'>
        <b>Unified Policy Architecture:</b> Setting <b>Auto-Approve Cutoff ($T_1$)</b> and <b>Auto-Reject Cutoff ($T_2$)</b> establishes the 3 institutional operational tiers:
        <br>• <b>Zone 1: Auto-Approve</b> ($\text{PD} \le T_1$) — Low Risk
        <br>• <b>Zone 2: Manual Review / Enhanced Due Diligence</b> ($T_1 < \text{PD} \le T_2$) — Near-Prime
        <br>• <b>Zone 3: Auto-Reject</b> ($\text{PD} > T_2$) — Sub-Prime
    </div>
    """, unsafe_allow_html=True)

    # Preset Quick-Load Buttons
    p1, p2, p3, _ = st.columns([1, 1, 1, 1.5])
    with p1:
        if st.button("🛡️ Load Conservative ($EL_{\\max} \\le ₹5\\text{Cr}$)", use_container_width=True):
            st.session_state['sl_t1'] = 19.0
            st.session_state['sl_t2'] = 25.0
    with p2:
        if st.button("⚖️ Load Moderate ($EL_{\\max} \\le ₹12\\text{Cr}$)", use_container_width=True):
            st.session_state['sl_t1'] = 22.0
            st.session_state['sl_t2'] = 25.0
    with p3:
        if st.button("🚀 Load Growth ($EL_{\\max} \\le ₹20\\text{Cr}$)", use_container_width=True):
            st.session_state['sl_t1'] = 25.0
            st.session_state['sl_t2'] = 34.0

    val_t1 = st.session_state.get('sl_t1', 19.0)
    val_t2 = st.session_state.get('sl_t2', 25.0)

    # Sliders
    sc1, sc2 = st.columns(2)
    with sc1:
        t1_input = st.slider("Auto-Approve Cutoff T1 (% PD)", 5.0, 30.0, float(val_t1), 1.0, help="Applicants with Calibrated PD <= T1 are automatically approved.")
    with sc2:
        t2_input = st.slider("Auto-Reject Cutoff T2 (% PD)", 15.0, 45.0, float(val_t2), 1.0, help="Applicants with Calibrated PD > T2 are automatically rejected.")

    if t1_input > t2_input:
        st.error("Error: Auto-Approve Cutoff T1 cannot exceed Auto-Reject Cutoff T2.")
        st.stop()

    # Simulation Logic
    pds = test_df['calibrated_pd'].values
    eads = test_df['ead'].values
    defaults = test_df['loan_default'].values
    n_tot = len(test_df)

    m_z1 = pds <= (t1_input / 100.0)
    m_z2 = (pds > (t1_input / 100.0)) & (pds <= (t2_input / 100.0))
    m_z3 = pds > (t2_input / 100.0)

    n_z1, n_z2, n_z3 = m_z1.sum(), m_z2.sum(), m_z3.sum()
    d_z1 = (defaults[m_z1].mean() * 100) if n_z1 > 0 else 0.0
    d_z2 = (defaults[m_z2].mean() * 100) if n_z2 > 0 else 0.0
    d_z3 = (defaults[m_z3].mean() * 100) if n_z3 > 0 else 0.0

    el_opt_z1 = (pds[m_z1] * 0.30 * eads[m_z1]).sum() / 1e7
    el_base_z1 = (pds[m_z1] * 0.50 * eads[m_z1]).sum() / 1e7
    el_str_z1 = (pds[m_z1] * 0.65 * eads[m_z1]).sum() / 1e7

    # KPI Result Cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f"""
        <div class='card-kpi' style='border-top: 3px solid #10B981;'>
            <div class='card-kpi-label'><span>Zone 1: Auto-Approve</span></div>
            <div class='card-kpi-value' style='color: #059669;'>{n_z1:,}</div>
            <div class='card-kpi-sub'>{(n_z1/n_tot)*100:.2f}% of Total ({d_z1:.2f}% Default)</div>
        </div>
        """, unsafe_allow_html=True)
    with k2:
        st.markdown(f"""
        <div class='card-kpi' style='border-top: 3px solid #F59E0B;'>
            <div class='card-kpi-label'><span>Zone 2: Manual Review</span></div>
            <div class='card-kpi-value' style='color: #D97706;'>{n_z2:,}</div>
            <div class='card-kpi-sub'>{(n_z2/n_tot)*100:.2f}% of Total ({d_z2:.2f}% Default)</div>
        </div>
        """, unsafe_allow_html=True)
    with k3:
        st.markdown(f"""
        <div class='card-kpi' style='border-top: 3px solid #EF4444;'>
            <div class='card-kpi-label'><span>Zone 3: Auto-Reject</span></div>
            <div class='card-kpi-value' style='color: #DC2626;'>{n_z3:,}</div>
            <div class='card-kpi-sub'>{(n_z3/n_tot)*100:.2f}% of Total ({d_z3:.2f}% Default)</div>
        </div>
        """, unsafe_allow_html=True)
    with k4:
        st.markdown(f"""
        <div class='card-kpi' style='border-top: 3px solid #7C3AED;'>
            <div class='card-kpi-label'><span>Zone 1 Expected Loss</span></div>
            <div class='card-kpi-value' style='color: #7C3AED;'>₹{el_base_z1:.2f} Cr</div>
            <div class='card-kpi-sub'>Range: ₹{el_opt_z1:.2f}–{el_str_z1:.2f} Cr</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Robust Dual-Axis Plotly Subplot Creation (Zero JS Errors)
    fig_sim = make_subplots(specs=[[{"secondary_y": True}]])

    # Primary Y Axis (Rates %)
    fig_sim.add_trace(
        go.Scatter(
            x=policy_df['Cutoff_Pct'], y=policy_df['Approval_Rate'],
            mode='lines+markers', name='Approval Rate (%)',
            line=dict(color='#2563EB', width=2.5)
        ),
        secondary_y=False
    )
    fig_sim.add_trace(
        go.Scatter(
            x=policy_df['Cutoff_Pct'], y=policy_df['Realized_Default_Rate'],
            mode='lines+markers', name='Realized Default Rate (%)',
            line=dict(color='#DC2626', width=2, dash='dash')
        ),
        secondary_y=False
    )

    # Secondary Y Axis (Expected Loss in Cr)
    fig_sim.add_trace(
        go.Scatter(
            x=policy_df['Cutoff_Pct'], y=policy_df['EL_Base_Cr'],
            mode='lines+markers', name='Base Expected Loss (INR Cr)',
            line=dict(color='#7C3AED', width=2.5)
        ),
        secondary_y=True
    )

    # Threshold annotations
    fig_sim.add_vline(x=t1_input, line_dash="dot", line_color="#059669", annotation_text=f"T1 = {t1_input:.1f}% (Auto-Approve)")
    fig_sim.add_vline(x=t2_input, line_dash="dot", line_color="#D97706", annotation_text=f"T2 = {t2_input:.1f}% (Auto-Reject)")

    fig_sim.update_layout(
        get_chart_layout("Policy Frontier: Approval Volume vs. Realized Default vs. Expected Loss", height=450),
        xaxis_title="Probability of Default (PD) Cutoff (%)",
        legend=dict(x=0.02, y=0.98, bgcolor='rgba(255,255,255,0.7)')
    )
    fig_sim.update_yaxes(title_text="Portfolio Rate (%)", secondary_y=False, title_font=dict(color="#2563EB"))
    fig_sim.update_yaxes(title_text="Expected Loss (INR Crore)", secondary_y=True, title_font=dict(color="#7C3AED"))

    st.plotly_chart(fig_sim, use_container_width=True)

# =============================================================================
# VIEW 3: SINGLE-APPLICANT UNDERWRITING LOOKUP
# =============================================================================
elif view_mode == "🔍 Single-Applicant Underwriting Lookup":
    st.markdown("### **Single-Applicant Underwriting Decision Lookup**")
    st.caption("Real-time credit evaluation, calibrated default probability, loss scenario ranges, and linear risk driver decomposition.")

    st.markdown("##### **1. Select Sample Profile or Enter Custom Attributes**")
    archetype = st.selectbox(
        "Load Canonical Applicant Archetype:",
        [
            "Custom Underwriting Input",
            "Profile 1: Super-Prime Salaried (Score 785, LTV 73.3%, Salaried, State 4)",
            "Profile 2: Near-Prime Salaried (Score 620, LTV 77.3%, Salaried, State 4)",
            "Profile 3: Deep Sub-Prime (No Bureau Score 0, LTV 90.0%, Inquiries 3, State 13)"
        ]
    )

    if "Profile 1" in archetype:
        u_disb, u_asset, u_ltv, u_score, u_emp, u_state, u_inq, u_del = 55000, 75000, 73.33, 785, "Salaried", 4, 0, 0
    elif "Profile 2" in archetype:
        u_disb, u_asset, u_ltv, u_score, u_emp, u_state, u_inq, u_del = 58000, 75000, 77.33, 620, "Salaried", 4, 1, 0
    elif "Profile 3" in archetype:
        u_disb, u_asset, u_ltv, u_score, u_emp, u_state, u_inq, u_del = 72000, 80000, 90.00, 0, "Self employed", 13, 3, 1
    else:
        u_disb, u_asset, u_ltv, u_score, u_emp, u_state, u_inq, u_del = 55000, 75000, 73.33, 650, "Salaried", 4, 0, 0

    with st.form("dossier_form"):
        st.markdown("###### **Borrower Financial & Bureau Dossier**")
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            in_disb = st.number_input("Disbursed Amount (₹)", min_value=1, value=u_disb, step=5000)
            in_asset = st.number_input("Asset Cost (₹)", min_value=1, value=u_asset, step=5000)
        with f2:
            in_ltv = st.number_input("Loan-to-Value (LTV %)", value=float(u_ltv), min_value=0.0, max_value=100.0, step=1.0)
            in_score = st.number_input("Bureau Score (0–900)", value=u_score, min_value=0, max_value=900, step=10)
        with f3:
            in_emp = st.selectbox("Employment Stability", ["Salaried", "Self employed", "Unknown"], index=0 if u_emp=="Salaried" else 1)
            in_state = st.number_input("State Jurisdiction ID", value=u_state, min_value=1, max_value=22, step=1)
        with f4:
            in_inq = st.number_input("Credit Inquiries (6M)", value=u_inq, min_value=0, max_value=20, step=1)
            in_del = st.number_input("Delinquent Accounts (6M)", value=u_del, min_value=0, max_value=10, step=1)

        eval_btn = st.form_submit_button("⚡ Evaluate Credit Risk & Decision", use_container_width=True)

    # Score Applicant
    eval_record = {
        'disbursed_amount': in_disb,
        'asset_cost': in_asset,
        'ltv': in_ltv,
        'PERFORM_CNS.SCORE': in_score,
        'Employment.Type': in_emp,
        'State_ID': in_state,
        'NO.OF_INQUIRIES': in_inq,
        'DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS': in_del,
        'PRI.ACTIVE.ACCTS': 1 if in_score > 0 else 0,
        'PRI.OVERDUE.ACCTS': in_del,
        'PRI.CURRENT.BALANCE': 15000 if in_score > 0 else 0,
        'PRI.SANCTIONED.AMOUNT': 60000 if in_score > 0 else 0,
        'PRI.DISBURSED.AMOUNT': 60000 if in_score > 0 else 0,
        'AVERAGE.ACCT.AGE': '1yrs 6mon' if in_score > 0 else '0yrs 0mon',
        'CREDIT.HISTORY.LENGTH': '2yrs 0mon' if in_score > 0 else '0yrs 0mon',
        'Date.of.Birth': '15-05-90',
        'DisbursalDate': '28-10-18',
    }

    st.caption("Illustrative scenario. Birth date, loan date, account history and balances are assumed. Unspecified instalments and secondary accounts are zero.")
    eval_record.update(dict.fromkeys([
        'SEC.ACTIVE.ACCTS', 'SEC.OVERDUE.ACCTS',
        'SEC.SANCTIONED.AMOUNT', 'SEC.DISBURSED.AMOUNT', 'PRIMARY.INSTAL.AMT',
    ], 0))
    res = score_single_applicant(eval_record, model=model, terms=terms)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("##### **2. Underwriting Intelligence & Decision Output**")

    result = res['economic_scenario']
    base = result['scenarios']['Base']
    st.subheader(f"{result['decision']} · {result['reason']}")
    st.caption("Illustrative scenario using sidebar terms. This event model has no measured lifetime loss data.")
    # Applicant Metric Cards
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
        <div class='card-kpi'>
            <div class='card-kpi-label'><span>Calibrated PD</span> <span>🎯</span></div>
            <div class='card-kpi-value' style='color: #2563EB;'>{res['credit_risk_assessment']['calibrated_pd_pct']}</div>
            <div class='card-kpi-sub'>Raw Score: {res['credit_risk_assessment']['raw_model_score_pct']}</div>
        </div>
        """, unsafe_allow_html=True)
    m2.metric("Base NPV", f"₹{base['npv']:,.0f}")
    m3.metric("Monthly payment", f"₹{base['emi']:,.0f}")
    be = result['break_even_event']
    m4.metric("Break-even event risk", f"{be:.2%}" if be is not None else "No unique cutoff")
    st.dataframe(pd.DataFrame(result['scenarios']).T)
    st.caption("Event and loss probability are fractions. All cash amounts are INR. The loss path receives recovery only. Other loans make every payment.")
    with st.expander("Monthly amortisation and discounted cash flows"):
        flows = schedule(in_disb, base['event'], terms)
        st.caption("Interest, principal and balance show the performing loan. Expected cash combines both paths.")
        st.dataframe(flows.round(2), hide_index=True)
        st.download_button("Download schedule", flows.to_csv(index=False), "loan_schedule.csv")

    # Feature Contribution Chart
    st.markdown("##### **3. Linear Odds-Ratio Risk Decomposition ($w_i \\cdot z_i$)**")
    inc_df = pd.DataFrame(res['top_risk_drivers']['risk_increasing_factors'])
    inc_df['Direction'] = 'Risk Escalator (Increasing PD)'
    dec_df = pd.DataFrame(res['top_risk_drivers']['risk_decreasing_factors'])
    dec_df['Direction'] = 'Risk Mitigator (Decreasing PD)'
    driver_df = pd.concat([inc_df, dec_df]).sort_values('contribution_score', ascending=True)

    fig_waterfall = px.bar(
        driver_df,
        x='contribution_score',
        y='feature',
        orientation='h',
        color='Direction',
        color_discrete_map={'Risk Escalator (Increasing PD)': '#DC2626', 'Risk Mitigator (Decreasing PD)': '#059669'},
        title="Top Feature Contributions to Log-Odds"
    )
    fig_waterfall.update_layout(get_chart_layout(height=320), yaxis_title="Feature Name", xaxis_title="Contribution Score (w_i · z_i)")
    st.plotly_chart(fig_waterfall, use_container_width=True)

    # Disclaimers
    st.markdown("##### **4. Mandatory Regulatory & Governance Disclaimers**")
    st.markdown(f"""
    <div class='box-info'>
        <b>Calibration Residual Disclaimer:</b> {res['governance_limitations']['calibration_residual_note']}
    </div>
    <div class='box-alert'>
        <b>Fair Lending Geographic Disclaimer:</b> {res['governance_limitations']['fair_lending_note']}
    </div>
    """, unsafe_allow_html=True)
