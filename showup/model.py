"""The prediction engine. Same code runs on synthetic, CHLA or a hospital's own export."""
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss

def add_history(a, pid='patient_id', y='noshow'):
    """Patient history using EARLIER days only (no leakage)."""
    g = a.groupby([pid, 'day'])[y].agg(['sum', 'count']).reset_index().sort_values([pid, 'day'])
    g['h_noshow'] = g.groupby(pid)['sum'].cumsum() - g['sum']
    g['h_visits'] = g.groupby(pid)['count'].cumsum() - g['count']
    g['days_since_last'] = g.groupby(pid).day.diff().dt.days.fillna(999)
    a = a.drop(columns=[c for c in ['h_noshow', 'h_visits', 'days_since_last'] if c in a], errors='ignore')
    a = a.merge(g[[pid, 'day', 'h_noshow', 'h_visits', 'days_since_last']], on=[pid, 'day'])
    a['h_rate'] = (a.h_noshow + 0.1) / (a.h_visits + 1)        # shrunk toward ~10%
    return a

BASE = ['lead']
CORE = ['lead', 'age', 'new', 'hour', 'dow', 'month', 'h_noshow', 'h_visits', 'h_rate', 'days_since_last']
LOCAL = ['miles', 'trip_cost', 'medicaid']
SIG = ['post_holiday', 'xmas_period', 'unusual_heat', 'snow_day', 'heavy_rain']

def prep(a):
    a = a.copy(); a['dow'] = a.day.dt.dayofweek; a['month'] = a.day.dt.month
    a['medicaid'] = (a.payer == 'Medicaid').astype(int) if 'payer' in a else 0
    return add_history(a)

def fit(train, feats, seed=0):
    return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=50,
                              subsample=0.8, subsample_freq=1, random_state=seed, verbose=-1).fit(train[feats], train.noshow)

def evaluate(test, p):
    y = test.noshow.values; o = np.argsort(-p); top = o[:max(1, len(o) // 10)]
    dec = pd.qcut(p, 10, labels=False, duplicates='drop')
    cal = pd.DataFrame({'d': dec, 'p': p, 'y': y}).groupby('d').agg(pred=('p', 'mean'), actual=('y', 'mean')).round(3)
    return dict(auc=round(roc_auc_score(y, p), 3), brier=round(brier_score_loss(y, p), 4),
                top10_rate=round(y[top].mean(), 3), top10_capture=round(y[top].sum() / y.sum(), 3),
                base_rate=round(y.mean(), 3), calibration=cal.to_dict('list'))

def compare(train, test):
    out = {}
    lr = LogisticRegression(max_iter=1000).fit(np.log1p(train[BASE]), train.noshow)
    out['baseline: lead time only (logistic)'] = evaluate(test, lr.predict_proba(np.log1p(test[BASE]))[:, 1])
    for name, f in [('+ patient history', CORE), ('+ distance, trip cost, payer', CORE + LOCAL), ('+ calendar & weather signals', CORE + LOCAL + SIG)]:
        f = [c for c in f if c in train]
        out[name] = evaluate(test, fit(train, f).predict_proba(test[f])[:, 1])
    return out
