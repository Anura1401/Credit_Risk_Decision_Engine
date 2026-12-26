"""Retrospective diagnostics only. Outcome availability dates are absent."""
import os
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.linear_model import LogisticRegression
from risk_pipeline import engineer, fit_period, train

GROUPS = ['bureau_score_band', 'ltv_band', 'Employment_Type_clean']


def rates(df, key):
    result = df.groupby(key, observed=True, dropna=False).agg(
        loans=('loan_default', 'size'), predicted=('calibrated_pd', 'mean'),
        observed=('loan_default', 'mean'))
    result['gap_pp'] = 100 * (result.observed - result.predicted)
    return result


def mix_shift(before, after, key):
    # Reweight earlier rates to later segment shares, common support only.
    a = rates(before, key)
    b = rates(after, key)
    joined = a.join(b, lsuffix='_old', rsuffix='_new', how='inner')
    old = joined.loans_old / joined.loans_old.sum()
    new = joined.loans_new / joined.loans_new.sum()
    return dict(mix_pp=100*((new-old)*joined.observed_old).sum(),
                within_pp=100*(new*(joined.observed_new-joined.observed_old)).sum(),
                earlier_coverage=joined.loans_old.sum()/len(before),
                later_coverage=joined.loans_new.sum()/len(after))


def rolling(raw):
    """Freeze LR and initial sigmoid. Compare a prior-week sigmoid on the same LR."""
    df = engineer(raw.reset_index(drop=True))
    dates = df.parsed_disbursal
    week = pd.Timedelta(days=7)
    first = dates.max() + pd.Timedelta(days=1) - 5*week
    if dates.min() >= first-week:
        raise ValueError('Need more than six weeks of data')
    model = fit_period(df[dates < first-week], df[(dates >= first-week) & (dates < first)])
    scores = model.lr.predict_proba(model.matrix(raw.reset_index(drop=True)))[:, 1:2]
    rows = []
    for i in range(1, 5):
        start = first + i*week
        past = (dates >= start-week) & (dates < start)
        current = (dates >= start) & (dates < start+week)
        update = LogisticRegression(C=1e5).fit(scores[past], df.loan_default[past])
        y = df.loan_default[current]
        row = {'week': str(start.date()), 'loans': len(y)}
        for name, cal in [('fixed', model.platt), ('rolling', update)]:
            p = cal.predict_proba(scores[current])[:, 1]
            row[name+'_brier'] = brier_score_loss(y, p)
            row[name+'_logloss'] = log_loss(y, p, labels=[0,1])
            row[name+'_gap_pp'] = 100*(y.mean()-p.mean())
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    raw = pd.read_csv(os.getenv('LTFS_CSV', 'train_LTFS.csv'))
    _, test, val = train(raw, return_validation=True)
    print(rates(test, 'parsed_disbursal'))
    for key in GROUPS:
        print(key, mix_shift(val, test, key))
        print(rates(test, key))
    print(rolling(raw).to_string(index=False))
