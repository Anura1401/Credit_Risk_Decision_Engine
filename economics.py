"""Illustrative two-path loan cash flows in INR. Nominal annual rates, monthly payments."""
from dataclasses import dataclass, replace
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Terms:
    rate: float = .18
    funding: float = .09
    months: int = 24
    cost: float = 1000
    lgd: float = .50
    loss_if_event: float = .50
    recovery_month: int = 6
    risk_cap: float = .25
    shock: float = 1.

    def __post_init__(self):
        for x in (self.rate, self.funding, self.lgd, self.loss_if_event, self.risk_cap):
            if not 0 <= x <= 1:
                raise ValueError("Rates must be fractions in [0,1]")
        for x in (self.months, self.recovery_month):
            if not isinstance(x, int) or not 1 <= x <= 360:
                raise ValueError("Months must be integers in [1,360]")
        if not np.isfinite([self.cost, self.shock]).all() or min(self.cost, self.shock) < 0:
            raise ValueError("Invalid cost or shock")


def scenarios(t):
    return {'Base': t,
            'Adverse': replace(t, shock=1.25, lgd=min(1., t.lgd+.10),
                               funding=min(1., t.funding+.02)),
            'Severe': replace(t, shock=1.50, lgd=min(1., t.lgd+.20),
                              funding=min(1., t.funding+.04))}


def annuity(rate, months):
    return months if rate == 0 else -np.expm1(-months*np.log1p(rate))/rate


def evaluate(principal, probability, t):
    a, p = np.broadcast_arrays(np.asarray(principal, float), np.asarray(probability, float))
    if not np.isfinite(a).all() or (a <= 0).any() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Positive principal and valid event probability required")
    p = np.minimum(p*t.shock, 1.)
    q = p*t.loss_if_event
    emi = a / annuity(t.rate/12, t.months)
    good = emi*annuity(t.funding/12, t.months)
    bad = a*(1-t.lgd)/(1+t.funding/12)**t.recovery_month
    margin = good-a-t.cost
    sensitivity = (good-bad)*t.loss_if_event
    cutoff = np.divide(margin, sensitivity, out=np.full_like(a, np.nan),
                       where=sensitivity > 1e-9)
    return dict(event=p, loss_probability=q, emi=emi, performing_pv=good,
                recovery_pv=bad, expected_principal_loss=q*t.lgd*a,
                npv=margin-p*sensitivity, break_even=cutoff)


def policy(principal, probability, terms):
    cases = {k:evaluate(principal, probability, t) for k,t in scenarios(terms).items()}
    b = cases['Base']
    # Fixed origination pool. Severe is a sensitivity check only.
    reject = (b['npv'] < -.005) | (b['event'] > terms.risk_cap)
    approve = (b['npv'] > .005) & (cases['Adverse']['npv'] > .005)
    return np.where(reject, 'Decline', np.where(approve, 'Approve', 'Review')), cases


def schedule(amount, probability, t):
    v = evaluate(amount, probability, t)
    q = float(v['loss_probability'])
    rows = []
    balance = amount
    for m in range(max(t.months, t.recovery_month)+1):
        payment = float(v['emi']) if 0 < m <= t.months else 0.
        interest = balance*t.rate/12 if payment else 0.
        principal = payment-interest
        balance = max(0., balance-principal)
        recovery = amount*(1-t.lgd) if m == t.recovery_month else 0.
        cash = (1-q)*payment+q*recovery if m else -amount-t.cost
        rows.append([m, payment, interest, principal, balance, recovery, cash,
                     cash/(1+t.funding/12)**m])
    return pd.DataFrame(rows, columns=['Month','EMI','Interest','Principal','Balance',
                                       'Recovery','Expected cash','Discounted cash'])


def portfolio(amounts, probabilities, terms):
    decisions, cases = policy(amounts, probabilities, terms)
    rows = []
    for name, mask in [('All loans', np.ones(decisions.shape, dtype=bool)),
                       ('Approve', decisions == 'Approve'), ('Review', decisions == 'Review'),
                       ('Decline', decisions == 'Decline')]:
        row = {'Pool': name, 'Loans': int(mask.sum()),
               'Principal (INR)': float(np.asarray(amounts)[mask].sum())}
        for key, data in cases.items():
            row[key+' NPV (INR)'] = float(data['npv'][mask].sum())
        rows.append(row)
    return pd.DataFrame(rows).set_index('Pool')


def assess(amount, probability, terms):
    decision, cases = policy(amount, probability, terms)
    base = cases['Base']
    if probability > terms.risk_cap:
        reason = 'Above the event risk cap'
    elif base['npv'] < -.005:
        reason = 'Negative base NPV'
    elif base['npv'] <= .005:
        reason = 'At break-even'
    elif cases['Adverse']['npv'] <= .005:
        reason = 'Adverse NPV is zero or negative'
    else:
        reason = 'Within the cap with positive base and adverse NPV'
    threshold = float(base['break_even'])
    return {'decision': decision.item(), 'reason': reason,
            'break_even_event': threshold if 0 <= threshold <= 1 else None,
            'scenarios': {k: {field:float(x) for field,x in v.items() if field != 'break_even'}
                          for k,v in cases.items()}}
