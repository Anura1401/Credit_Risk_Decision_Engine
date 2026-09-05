import sys, os
sys.path.append(os.path.abspath('.'))
import pandas as pd
import stage10_policy_simulation as s10

df = s10.test_df

# Zone 1: PD <= 18%
z1 = df['calibrated_pd'] <= 0.18
# Zone 2: 18% < PD <= 25%
z2 = (df['calibrated_pd'] > 0.18) & (df['calibrated_pd'] <= 0.25)
# Zone 3: PD > 25%
z3 = df['calibrated_pd'] > 0.25

print(f"Zone 1 (PD <= 18%): N = {z1.sum():,} ({z1.mean()*100:.2f}%), Realized Default Rate = {df.loc[z1, 'loan_default'].mean()*100:.2f}%")
print(f"Zone 2 (18% < PD <= 25%): N = {z2.sum():,} ({z2.mean()*100:.2f}%), Realized Default Rate = {df.loc[z2, 'loan_default'].mean()*100:.2f}%")
print(f"Zone 3 (PD > 25%): N = {z3.sum():,} ({z3.mean()*100:.2f}%), Realized Default Rate = {df.loc[z3, 'loan_default'].mean()*100:.2f}%")

z1_19 = df['calibrated_pd'] <= 0.19
z2_19 = (df['calibrated_pd'] > 0.19) & (df['calibrated_pd'] <= 0.25)
print(f"\nIf T1 = 19% (exact Conservative scenario cutoff):")
print(f"Zone 1 (PD <= 19%): N = {z1_19.sum():,} ({z1_19.mean()*100:.2f}%), Realized Default Rate = {df.loc[z1_19, 'loan_default'].mean()*100:.2f}%")
print(f"Zone 2 (19% < PD <= 25%): N = {z2_19.sum():,} ({z2_19.mean()*100:.2f}%), Realized Default Rate = {df.loc[z2_19, 'loan_default'].mean()*100:.2f}%")
