import pandas as pd
import numpy as np
import re
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shutil

from risk_pipeline import train, policy_grid

model, test_df = train(pd.read_csv(os.environ.get('LTFS_CSV', 'train_LTFS.csv')))
policy_df = policy_grid(test_df)

print('================================================================================')
print(f'STAGE 10: THRESHOLD & POLICY SIMULATION (HELD-OUT TEST SET: N = {len(test_df):,})')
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

