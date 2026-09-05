import sys, os
sys.path.append(os.path.abspath('.'))
import pprint
from scoring_engine import score_single_applicant

print("================================================================================")
print("STAGE 12: VERIFICATION OF UNIFIED RISK SEGMENTATION & THREE-ZONE DECISION ENGINE")
print("================================================================================\n")

# Profile 1: Prime Salaried Applicant (Zone 1 Auto-Approve / Low Risk)
applicant_1 = {
    'disbursed_amount': 55000,
    'asset_cost': 75000,
    'ltv': 73.33,
    'Date.of.Birth': '15-05-88',
    'DisbursalDate': '28-10-18',
    'Employment.Type': 'Salaried',
    'State_ID': 4,
    'PERFORM_CNS.SCORE': 785,
    'PRI.NO.OF.ACCTS': 4,
    'PRI.ACTIVE.ACCTS': 2,
    'PRI.OVERDUE.ACCTS': 0,
    'PRI.CURRENT.BALANCE': 45000,
    'PRI.SANCTIONED.AMOUNT': 150000,
    'PRI.DISBURSED.AMOUNT': 150000,
    'PRIMARY.INSTAL.AMT': 3200,
    'NEW.ACCTS.IN.LAST.SIX.MONTHS': 1,
    'DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS': 0,
    'AVERAGE.ACCT.AGE': '2yrs 4mon',
    'CREDIT.HISTORY.LENGTH': '3yrs 8mon',
    'NO.OF_INQUIRIES': 0,
    'Aadhar_flag': 1,
    'PAN_flag': 1,
    'manufacturer_id': 45
}

# Profile 2: Near-Prime Salaried Applicant (Zone 2 Manual Review / Near-Prime)
applicant_2 = {
    'disbursed_amount': 58000,
    'asset_cost': 75000,
    'ltv': 77.33,
    'Date.of.Birth': '10-06-90',
    'DisbursalDate': '29-10-18',
    'Employment.Type': 'Salaried',
    'State_ID': 4,
    'PERFORM_CNS.SCORE': 620,
    'PRI.NO.OF.ACCTS': 2,
    'PRI.ACTIVE.ACCTS': 1,
    'PRI.OVERDUE.ACCTS': 0,
    'PRI.CURRENT.BALANCE': 15000,
    'PRI.SANCTIONED.AMOUNT': 60000,
    'PRI.DISBURSED.AMOUNT': 60000,
    'PRIMARY.INSTAL.AMT': 2000,
    'NEW.ACCTS.IN.LAST.SIX.MONTHS': 1,
    'DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS': 0,
    'AVERAGE.ACCT.AGE': '1yrs 6mon',
    'CREDIT.HISTORY.LENGTH': '2yrs 0mon',
    'NO.OF_INQUIRIES': 1,
    'Aadhar_flag': 1,
    'manufacturer_id': 45
}

# Profile 3: Deep Sub-Prime Applicant (Zone 3 Auto-Reject / Sub-Prime)
applicant_3 = {
    'disbursed_amount': 72000,
    'asset_cost': 80000,
    'ltv': 90.00,
    'Date.of.Birth': '22-03-95',
    'DisbursalDate': '30-10-18',
    'Employment.Type': 'Self employed',
    'State_ID': 13,
    'PERFORM_CNS.SCORE': 0,
    'PRI.NO.OF.ACCTS': 0,
    'PRI.ACTIVE.ACCTS': 0,
    'PRI.OVERDUE.ACCTS': 0,
    'PRI.CURRENT.BALANCE': 0,
    'PRI.SANCTIONED.AMOUNT': 0,
    'PRI.DISBURSED.AMOUNT': 0,
    'PRIMARY.INSTAL.AMT': 0,
    'NEW.ACCTS.IN.LAST.SIX.MONTHS': 0,
    'DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS': 1,
    'AVERAGE.ACCT.AGE': '0yrs 0mon',
    'CREDIT.HISTORY.LENGTH': '0yrs 0mon',
    'NO.OF_INQUIRIES': 3,
    'Aadhar_flag': 1,
    'manufacturer_id': 45
}

profiles = [
    ("Applicant 1: Super-Prime (Score 785, LTV 73.3%, Salaried)", applicant_1),
    ("Applicant 2: Near-Prime (Score 620, LTV 77.3%, Salaried)", applicant_2),
    ("Applicant 3: Sub-Prime (No Score 0, LTV 90.0%, Inquiries 3, State 13)", applicant_3)
]

for label, p in profiles:
    print("--------------------------------------------------------------------------------")
    print(f"EVALUATION: {label}")
    print("--------------------------------------------------------------------------------")
    res = score_single_applicant(p)
    pprint.pprint(res, sort_dicts=False, width=100)
    print("\n")
