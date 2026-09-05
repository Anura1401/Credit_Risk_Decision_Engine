import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import shutil

df = pd.read_csv('train_LTFS.csv')

def parse_disbursal(d_str):
    if pd.isnull(d_str): return pd.NaT
    parts = d_str.strip().split('-')
    day, month, year = int(parts[0]), int(parts[1]), int(parts[2])
    return pd.Timestamp(year=2000+year if year<100 else year, month=month, day=day)

df['parsed_disbursal'] = df['DisbursalDate'].apply(parse_disbursal)
df = df.sort_values(by=['parsed_disbursal', 'UniqueID']).reset_index(drop=True)

n_total = len(df)
n_train = int(np.floor(0.70 * n_total))
n_val = int(np.floor(0.15 * n_total))
train_df = df.iloc[:n_train].copy()
val_df = df.iloc[n_train:n_train+n_val].copy()
test_df = df.iloc[n_train+n_val:].copy()

print('================================================================================')
print('1. DAILY LOAN ORIGINATIONS & RATE DYNAMICS')
print('================================================================================')
daily = df.groupby('parsed_disbursal').agg(
    Loan_Count=('UniqueID', 'count'),
    Defaults=('loan_default', 'sum'),
    Default_Rate=('loan_default', 'mean')
).reset_index()

tr_days = train_df['parsed_disbursal'].nunique()
val_days = val_df['parsed_disbursal'].nunique()
ts_days = test_df['parsed_disbursal'].nunique()

print('Daily volume statistics across time:')
print('Train Period (Aug 01 - Oct 16): %d days, Total Loans: %d, Daily Avg: %.1f' % (tr_days, len(train_df), len(train_df)/tr_days))
print('Val Period   (Oct 16 - Oct 25): %d days, Total Loans: %d, Daily Avg: %.1f' % (val_days, len(val_df), len(val_df)/val_days))
print('Test Period  (Oct 25 - Oct 31): %d days, Total Loans: %d, Daily Avg: %.1f' % (ts_days, len(test_df), len(test_df)/ts_days))

print('\n================================================================================')
print('2. TOP 5 BRANCHES & TOP 5 SUPPLIERS CONCENTRATION AUDIT')
print('================================================================================')
# Top 5 branches in Train
tr_b = train_df['branch_id'].value_counts()
tr_b_top5 = pd.DataFrame({
    'Train_Branch_ID': tr_b.head(5).index,
    'Train_Volume': tr_b.head(5).values,
    'Train_Share_Pct': (tr_b.head(5).values / len(train_df) * 100).round(2)
})

# Top 5 branches in Test
ts_b = test_df['branch_id'].value_counts()
ts_b_top5 = pd.DataFrame({
    'Test_Branch_ID': ts_b.head(5).index,
    'Test_Volume': ts_b.head(5).values,
    'Test_Share_Pct': (ts_b.head(5).values / len(test_df) * 100).round(2)
})

print('Top 5 Branches in Train Period:')
print(tr_b_top5.to_string(index=False))
print('Total Top 5 Branches Train Share: %.2f%%' % tr_b_top5['Train_Share_Pct'].sum())

print('\nTop 5 Branches in Test Period:')
print(ts_b_top5.to_string(index=False))
print('Total Top 5 Branches Test Share:  %.2f%%' % ts_b_top5['Test_Share_Pct'].sum())

# Top 5 suppliers in Train
tr_s = train_df['supplier_id'].value_counts()
tr_s_top5 = pd.DataFrame({
    'Train_Supplier_ID': tr_s.head(5).index,
    'Train_Volume': tr_s.head(5).values,
    'Train_Share_Pct': (tr_s.head(5).values / len(train_df) * 100).round(2)
})

# Top 5 suppliers in Test
ts_s = test_df['supplier_id'].value_counts()
ts_s_top5 = pd.DataFrame({
    'Test_Supplier_ID': ts_s.head(5).index,
    'Test_Volume': ts_s.head(5).values,
    'Test_Share_Pct': (ts_s.head(5).values / len(test_df) * 100).round(2)
})

print('\nTop 5 Suppliers in Train Period:')
print(tr_s_top5.to_string(index=False))
print('Total Top 5 Suppliers Train Share: %.2f%%' % tr_s_top5['Train_Share_Pct'].sum())

print('\nTop 5 Suppliers in Test Period:')
print(ts_s_top5.to_string(index=False))
print('Total Top 5 Suppliers Test Share:  %.2f%%' % ts_s_top5['Test_Share_Pct'].sum())

print('\n================================================================================')
print('3. ASSET_COST DECILE BREAKDOWN & PSI ANALYSIS (PSI = 0.18962)')
print('================================================================================')
expected_asset = train_df['asset_cost'].values
actual_asset = test_df['asset_cost'].values

percentiles = np.linspace(0, 100, 11)
asset_bounds = np.percentile(expected_asset, percentiles)
asset_bounds[0] = -np.inf
asset_bounds[-1] = np.inf

exp_counts = np.histogram(expected_asset, bins=asset_bounds)[0]
act_counts = np.histogram(actual_asset, bins=asset_bounds)[0]

exp_pct = exp_counts / len(expected_asset)
act_pct = act_counts / len(actual_asset)
psi_comp = (act_pct - exp_pct) * np.log(act_pct / exp_pct)

asset_deciles = []
for i in range(10):
    b_min = asset_bounds[i] if i > 0 else expected_asset.min()
    b_max = asset_bounds[i+1] if i < 9 else expected_asset.max()
    asset_deciles.append({
        'Decile': 'D%d' % (i+1),
        'Asset_Cost_Range (INR)': '[%s, %s]' % (f'{int(b_min):,}', f'{int(b_max):,}'),
        'Train_Share_Pct': '%.2f%%' % (exp_pct[i]*100),
        'Test_Share_Pct': '%.2f%%' % (act_pct[i]*100),
        'Difference_Pct': '%+.2f%%' % ((act_pct[i]-exp_pct[i])*100),
        'PSI_Contribution': '%.5f' % psi_comp[i]
    })
print(pd.DataFrame(asset_deciles).to_string(index=False))
print('Total Asset Cost PSI: %.5f' % np.sum(psi_comp))

print('\n--- Manufacturer Shift Analysis (Train vs Test) ---')
mfg_comp = pd.DataFrame({
    'Train_Volume': train_df['manufacturer_id'].value_counts(),
    'Train_Share_Pct': (train_df['manufacturer_id'].value_counts(normalize=True)*100).round(2),
    'Test_Volume': test_df['manufacturer_id'].value_counts(),
    'Test_Share_Pct': (test_df['manufacturer_id'].value_counts(normalize=True)*100).round(2)
}).fillna(0)
mfg_comp['Share_Shift_Pct'] = mfg_comp['Test_Share_Pct'] - mfg_comp['Train_Share_Pct']
print(mfg_comp.sort_values(by='Train_Volume', ascending=False).to_string())

# Generate visualization
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
plt.subplots_adjust(hspace=0.35, wspace=0.25)

# Plot 1: Daily Loan Originations
ax1 = axes[0, 0]
ax1.plot(daily['parsed_disbursal'], daily['Loan_Count'], color='navy', lw=2, marker='o', markersize=3, label='Daily Volume')
ax1.axvline(train_df['parsed_disbursal'].max(), color='forestgreen', linestyle='--', lw=2, label='Train End (Oct 16)')
ax1.axvline(val_df['parsed_disbursal'].max(), color='crimson', linestyle='--', lw=2, label='Val End (Oct 25)')
ax1.set_title('Daily Origination Volume Timeline', fontsize=11, fontweight='bold')
ax1.set_ylabel('Loans Disbursed / Day')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: Daily Default Rate Timeline
ax2 = axes[0, 1]
ax2.plot(daily['parsed_disbursal'], daily['Default_Rate']*100, color='darkorange', lw=2, marker='s', markersize=3, label='Daily FPD Default Rate (%)')
ax2.axvline(train_df['parsed_disbursal'].max(), color='forestgreen', linestyle='--', lw=2)
ax2.axvline(val_df['parsed_disbursal'].max(), color='crimson', linestyle='--', lw=2)
ax2.axhline(df['loan_default'].mean()*100, color='gray', linestyle=':', label='Overall Mean (%.2f%%)' % (df['loan_default'].mean()*100))
ax2.set_title('Daily Realized Default Rate Timeline', fontsize=11, fontweight='bold')
ax2.set_ylabel('Default Rate (%)')
ax2.legend()
ax2.grid(True, alpha=0.3)

# Plot 3: Asset Cost Decile Shift
ax3 = axes[1, 0]
x_idx = np.arange(10)
width = 0.35
ax3.bar(x_idx - width/2, exp_pct*100, width, label='Train (Expected)', color='steelblue', alpha=0.85)
ax3.bar(x_idx + width/2, act_pct*100, width, label='Test (Actual)', color='crimson', alpha=0.85)
ax3.set_title('Asset Cost Distribution Shift (PSI = %.4f — Moderate Shift)' % np.sum(psi_comp), fontsize=11, fontweight='bold')
ax3.set_xlabel('Asset Cost Deciles')
ax3.set_ylabel('Population Share (%)')
ax3.set_xticks(x_idx)
ax3.set_xticklabels(['D%d' % (i+1) for i in range(10)])
ax3.legend()
ax3.grid(True, alpha=0.3)

# Plot 4: Top Manufacturers Share Shift
ax4 = axes[1, 1]
top_mfgs = mfg_comp.head(6).index.astype(str)
x_mfg = np.arange(len(top_mfgs))
ax4.bar(x_mfg - width/2, mfg_comp.loc[mfg_comp.head(6).index, 'Train_Share_Pct'], width, label='Train Share %', color='steelblue', alpha=0.85)
ax4.bar(x_mfg + width/2, mfg_comp.loc[mfg_comp.head(6).index, 'Test_Share_Pct'], width, label='Test Share %', color='crimson', alpha=0.85)
ax4.set_title('Top Manufacturer Shares: Train vs Test', fontsize=11, fontweight='bold')
ax4.set_xlabel('Manufacturer ID')
ax4.set_ylabel('Share of Volume (%)')
ax4.set_xticks(x_mfg)
ax4.set_xticklabels(top_mfgs)
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.suptitle('Temporal Origination, Concentration & Covariate Drift Deep-Dive (Aug-Oct 2018)', fontsize=13, fontweight='bold', y=0.98)
plt.savefig('stage7_drift_deepdive.png', dpi=200, bbox_inches='tight')

artifact_dir = r'C:\Users\anura\.gemini\antigravity-ide\brain\d38f9112-50c0-4e02-ab11-db986c0be355'
if os.path.exists(artifact_dir):
    shutil.copy('stage7_drift_deepdive.png', os.path.join(artifact_dir, 'stage7_drift_deepdive.png'))

print('Deep-dive visualization successfully generated and saved to: stage7_drift_deepdive.png')
