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

daily = df.groupby('parsed_disbursal').agg(
    Loan_Count=('UniqueID', 'count'),
    Defaults=('loan_default', 'sum'),
    Default_Rate=('loan_default', 'mean')
).reset_index()

n_total = len(df)
n_train = int(np.floor(0.70 * n_total))
n_val = int(np.floor(0.15 * n_total))
train_df = df.iloc[:n_train]
val_df = df.iloc[n_train:n_train+n_val]
test_df = df.iloc[n_train+n_val:]

tr_days = train_df['parsed_disbursal'].nunique()
val_days = val_df['parsed_disbursal'].nunique()
ts_days = test_df['parsed_disbursal'].nunique()

print('=== 1. DAILY VOLUME SUMMARY BY PERIOD ===')
print('Train Period: %d days, %d loans (Mean: %.1f loans/day)' % (tr_days, len(train_df), len(train_df)/tr_days))
print('Val Period:   %d days, %d loans (Mean: %.1f loans/day)' % (val_days, len(val_df), len(val_df)/val_days))
print('Test Period:  %d days, %d loans (Mean: %.1f loans/day)' % (ts_days, len(test_df), len(test_df)/ts_days))

print('\n=== 2. BRANCH & SUPPLIER CONCENTRATION IN TRAIN vs TEST ===')
tr_b5 = train_df['branch_id'].value_counts(normalize=True).head(5).sum() * 100
ts_b5 = test_df['branch_id'].value_counts(normalize=True).head(5).sum() * 100
print('Top 5 Branches Volume Share: Train = %.2f%%, Test = %.2f%%' % (tr_b5, ts_b5))
print('Active Branches Count:       Train = %d, Test = %d' % (train_df['branch_id'].nunique(), test_df['branch_id'].nunique()))

tr_s10 = train_df['supplier_id'].value_counts(normalize=True).head(10).sum() * 100
ts_s10 = test_df['supplier_id'].value_counts(normalize=True).head(10).sum() * 100
print('Top 10 Suppliers Volume Share: Train = %.2f%%, Test = %.2f%%' % (tr_s10, ts_s10))
print('Active Suppliers Count:        Train = %d, Test = %d' % (train_df['supplier_id'].nunique(), test_df['supplier_id'].nunique()))

print('\n=== 3. STATE VOLUME SHARE SHIFT (TOP 5 STATES) ===')
st_comp = pd.DataFrame({
    'Train_Share_Pct': (train_df['State_ID'].value_counts(normalize=True).head(5)*100).round(2),
    'Test_Share_Pct': (test_df['State_ID'].value_counts(normalize=True).head(5)*100).round(2)
})
print(st_comp.to_string())

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

# Subplot 1: Daily Loan Originations
ax1.plot(daily['parsed_disbursal'], daily['Loan_Count'], color='navy', lw=2, marker='o', markersize=3, label='Daily Originations')
ax1.axvline(train_df['parsed_disbursal'].max(), color='forestgreen', linestyle='--', lw=2, label='Train / Val Boundary (Oct 16)')
ax1.axvline(val_df['parsed_disbursal'].max(), color='crimson', linestyle='--', lw=2, label='Val / Test Boundary (Oct 25)')
ax1.set_ylabel('Number of Loans Disbursed')
ax1.set_title('Daily Vehicle Loan Origination Volume (Aug 01 – Oct 31, 2018)', fontsize=12, fontweight='bold')
ax1.legend(loc='upper left')
ax1.grid(True, alpha=0.3)

# Subplot 2: Daily Default Rate
ax2.plot(daily['parsed_disbursal'], daily['Default_Rate']*100, color='darkorange', lw=2, marker='s', markersize=3, label='Daily Realized Default Rate (%)')
ax2.axvline(train_df['parsed_disbursal'].max(), color='forestgreen', linestyle='--', lw=2)
ax2.axvline(val_df['parsed_disbursal'].max(), color='crimson', linestyle='--', lw=2)
ax2.axhline(df['loan_default'].mean()*100, color='gray', linestyle=':', label='Portfolio Mean (%.2f%%)' % (df['loan_default'].mean()*100))
ax2.set_ylabel('Realized Default Rate (%)')
ax2.set_xlabel('Disbursal Date')
ax2.set_title('Daily Realized First-Payment Default Rate (%) Across Time', fontsize=12, fontweight='bold')
ax2.legend(loc='upper left')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('daily_volume_drift_investigation.png', dpi=200, bbox_inches='tight')

artifact_dir = r'C:\Users\anura\.gemini\antigravity-ide\brain\d38f9112-50c0-4e02-ab11-db986c0be355'
if os.path.exists(artifact_dir):
    shutil.copy('daily_volume_drift_investigation.png', os.path.join(artifact_dir, 'daily_volume_drift_investigation.png'))

print('Daily volume plot generated and saved successfully.')
