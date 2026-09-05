import sys, os
sys.path.append(os.path.abspath('.'))
import pandas as pd
import stage11_fairness as s11
df = s11.test_df

print("Detailed State Driver Breakdown:")
for s in [13, 14, 18, 1, 3, 4, 5]:
    sub = df[df['State_ID'] == s]
    def_rate = sub['loan_default'].mean() * 100
    mean_pd = sub['calibrated_pd'].mean() * 100
    mean_ltv = sub['ltv'].mean()
    zero_cns = (sub['PERFORM_CNS.SCORE'] == 0).mean() * 100
    mean_active = sub['total_active_accts'].mean()
    mean_overdue = sub['total_overdue_accts'].mean()
    app_mod = (sub['calibrated_pd'] <= 0.25).mean() * 100
    print(f"State {s:2d} (N={len(sub):4d}): Default={def_rate:.2f}%, PD={mean_pd:.2f}%, App(25%)={app_mod:.2f}%, LTV={mean_ltv:.2f}, ZeroCNS={zero_cns:.2f}%, Active={mean_active:.2f}, Overdue={mean_overdue:.2f}")
