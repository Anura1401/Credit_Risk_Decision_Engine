import os
import pandas as pd
import numpy as np
import joblib

DATA_DIR = 'data'
os.makedirs(DATA_DIR, exist_ok=True)

import stage10_policy_simulation as s10

test_df = s10.test_df.copy()

# Save scored test dataset
test_export = test_df[[
    'disbursed_amount', 'asset_cost', 'ltv', 'State_ID',
    'PERFORM_CNS.SCORE', 'loan_default', 'calibrated_pd', 'ead'
]].copy()
test_export.to_parquet(os.path.join(DATA_DIR, 'test_scored.parquet'))

# Save policy simulation table
policy_df = s10.policy_df.copy()
policy_df.to_parquet(os.path.join(DATA_DIR, 'policy_grid.parquet'))

print("Dashboard cached datasets successfully prepared in ./data/")
