"""Baseline vs LightGBM vs neural network (with learned area/clinic embeddings), same held-out tests.
A) NHS England: daily missed-visit rate per area (106 areas). Train 2024-25, test Jan-Oct 2026.
B) CHLA: patient-level no-show. Train 2018-2022, test Jan-Jun 2023."""
import pandas as pd, numpy as np, lightgbm as lgb, json, torch, torch.nn as nn, sys
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
torch.set_num_threads(2)
NHS = sys.argv[1] if len(sys.argv) > 1 else '/home/claude/nhs'
CHLA = sys.argv[2] if len(sys.argv) > 2 else '/home/claude/chla/analysis.parquet'
OUT = {}

class Net(nn.Module):
    """Small feed-forward network. Each area/clinic gets a learned vector (embedding):
    areas that behave alike end up with similar vectors, i.e. the network learns 'similar clinics' itself."""
    def __init__(s, n_num, n_groups, emb=8, hidden=64, out_sig=False):
        super().__init__(); s.e = nn.Embedding(n_groups, emb); s.sig = out_sig
        s.f = nn.Sequential(nn.Linear(n_num + emb, hidden), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1))
    def forward(s, x, g):
        y = s.f(torch.cat([x, s.e(g)], 1)).squeeze(1)
        return y

def train_net(Xtr, gtr, ytr, wtr, Xva, gva, yva, wva, n_groups, task, seed, epochs=60, lr=2e-3):
    torch.manual_seed(seed); np.random.seed(seed)
    m = Net(Xtr.shape[1], n_groups); opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-5)
    T = lambda a, dt=torch.float32: torch.tensor(np.asarray(a), dtype=dt)
    Xtr, gtr, ytr, wtr = T(Xtr), T(gtr, torch.long), T(ytr), T(wtr); Xva, gva, yva, wva = T(Xva), T(gva, torch.long), T(yva), T(wva)
    lossf = (lambda p, y, w: (w * (p - y) ** 2).sum() / w.sum()) if task == 'reg' else \
            (lambda p, y, w: (w * nn.functional.binary_cross_entropy_with_logits(p, y, reduction='none')).sum() / w.sum())
    best, state, bad = 1e9, None, 0
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(ytr))
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]; opt.zero_grad(); l = lossf(m(Xtr[b], gtr[b]), ytr[b], wtr[b]); l.backward(); opt.step()
        m.eval()
        with torch.no_grad(): v = lossf(m(Xva, gva), yva, wva).item()
        if v < best - 1e-7: best, state, bad = v, {k: t.clone() for k, t in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 8: break          # early stopping on the validation months
    if state is not None: m.load_state_dict(state)
    m.eval(); return m

def predict(m, X, g, task):
    with torch.no_grad():
        p = m(torch.tensor(np.asarray(X), dtype=torch.float32), torch.tensor(np.asarray(g), dtype=torch.long)).numpy()
    return 1 / (1 + np.exp(-p)) if task == 'clf' else p

# ---------------- A) NHS area-day forecasting ----------------
p = pd.read_parquet(f'{NHS}/cells.parquet'); p['known'] = p.attended + p.dna
cell = p.groupby(['time_between_book_and_appt', 'appt_mode'])[['dna', 'known']].sum(); cell['r'] = cell.dna / cell.known
p = p.join(cell.r, on=['time_between_book_and_appt', 'appt_mode']); p['exp'] = p.r * p.known
p['same_day'] = np.where(p.time_between_book_and_appt == 'Same Day', p.known, 0); p['f2f'] = np.where(p.appt_mode == 'Face-to-Face', p.known, 0)
a = p.groupby(['sub_icb_location_code', 'region_ons_code', 'date'])[['dna', 'known', 'exp', 'same_day', 'f2f']].sum().reset_index()
s = pd.read_csv(f'{NHS}/out/shock_calendar.csv', parse_dates=['date'])
w = pd.read_csv(f'{NHS}/weather/region_daily.csv', parse_dates=['date'])
a = a.merge(s, on='date').merge(w[['region_ons_code', 'date', 'tmax', 'tmin', 'tmax_anom', 'rain', 'rain_hours', 'snow_any', 'gust', 'frost', 'hot_anom', 'rain_prev']], on=['region_ons_code', 'date'])
a = a[(a.date.dt.dayofweek < 5) & (a.bank_holiday == 0) & (a.known >= 200) & (a.it_outage == 0)].copy()
a['rate'] = a.dna / a.known; a['exp_rate'] = a.exp / a.known; a['sd_share'] = a.same_day / a.known; a['f2f_share'] = a.f2f / a.known
a['dow'] = a.date.dt.dayofweek; a['month'] = a.date.dt.month; a['area_code'] = a.sub_icb_location_code.astype('category').cat.codes
a = a.sort_values(['area_code', 'date']); g = a.groupby('area_code')
a['lag7'] = g.rate.shift(5); a['roll_prior'] = g.rate.transform(lambda x: x.shift(5).rolling(20, min_periods=10).mean())
d = a.dropna(subset=['lag7', 'roll_prior']).copy()
base = ['area_code', 'dow', 'month', 'exp_rate', 'sd_share', 'f2f_share', 'lag7', 'roll_prior']
calf = ['post_holiday', 'xmas_period', 'storm', 'heat_alert', 'england_match_day', 'england_next_day', 'school_holiday']
wx = ['tmax', 'tmin', 'tmax_anom', 'rain', 'rain_hours', 'snow_any', 'gust', 'frost', 'rain_prev']
full = base + calf + wx
tr, te = d[d.date < '2026-01-01'], d[d.date >= '2026-01-01']
masks = {'all days': None, 'first day after long weekend': te.post_holiday == 1, 'morning after England match': te.england_next_day == 1,
         'unusually hot': te.hot_anom == 1, 'frost': te.frost == 1}
def mae(pr, m=None):
    k = np.ones(len(te), bool) if m is None else m.values
    return round(float(np.average(np.abs(pr[k] - te.rate.values[k]), weights=te.known.values[k]) * 100), 4)
R = {}
R['naive: last 4 weeks average'] = {k: mae(te.roll_prior.values, v) for k, v in masks.items()}
def lgbm(f):
    m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.9, random_state=0, verbose=-1)
    m.fit(tr[f], tr.rate, sample_weight=tr.known, categorical_feature=['area_code']); return m.predict(te[f])
R['LightGBM, internal only'] = {k: mae(pr, v) for pr in [lgbm(base)] for k, v in masks.items()}
R['LightGBM, + external signals'] = {k: mae(pr, v) for pr in [lgbm(full)] for k, v in masks.items()}
num = [c for c in full if c != 'area_code']; numb = [c for c in base if c != 'area_code']
def nn_nhs(cols, seeds=3):
    va_mask = tr.date >= '2025-10-01'; t2, va = tr[~va_mask], tr[va_mask]
    mu, sd = t2[cols].mean(), t2[cols].std().replace(0, 1); Z = lambda x: ((x[cols] - mu) / sd).fillna(0).values
    preds, models = [], []
    for sdn in range(seeds):
        m = train_net(Z(t2), t2.area_code, t2.rate * 100, t2.known, Z(va), va.area_code, va.rate * 100, va.known, d.area_code.max() + 1, 'reg', sdn)
        preds.append(predict(m, Z(te), te.area_code, 'reg') / 100); models.append(m)
    return np.mean(preds, 0), models
pr, _ = nn_nhs(numb); R['Neural net, internal only'] = {k: mae(pr, v) for k, v in masks.items()}
pr, models = nn_nhs(num); R['Neural net, + external signals'] = {k: mae(pr, v) for k, v in masks.items()}
R['Average of LightGBM + neural net'] = {k: mae((pr + lgbm(full)) / 2, v) for k, v in masks.items()}
print('\nNHS daily missed-visit rate, mean absolute error (percentage points), test Jan-Oct 2026')
print(pd.DataFrame(R).T.to_string())
# Do the learned area embeddings group similar areas? Check nearest neighbours share an NHS region more often than chance.
E = models[0].e.weight.detach().numpy(); E = E / np.linalg.norm(E, axis=1, keepdims=True)
reg = d.groupby('area_code').region_ons_code.first().reindex(range(len(E))).values
rate = d.groupby('area_code').rate.mean().reindex(range(len(E))).values
S = E @ E.T; np.fill_diagonal(S, -9); nn_idx = S.argmax(1); ok = pd.notna(reg)
same = np.mean(reg[ok] == reg[nn_idx][ok]); chance = np.mean([np.mean(reg[ok] == np.random.permutation(reg[ok])) for _ in range(200)])
rate_corr = np.corrcoef(rate[ok], rate[nn_idx][ok])[0, 1]
print(f'Embeddings: nearest-neighbour area in same region {same:.0%} vs chance {chance:.0%}; corr of avg miss rate with nearest neighbour {rate_corr:.2f}')
OUT['nhs'] = {'mae_pp': R, 'test_days': int(te.date.nunique()), 'areas': int(te.area_code.nunique()), 'rows_train': len(tr),
              'shock_day_counts': {k: int(v.sum()) for k, v in masks.items() if v is not None},
              'embedding_check': {'nn_same_region': round(float(same), 3), 'chance': round(float(chance), 3), 'nn_rate_corr': round(float(rate_corr), 3)}}

# ---------------- B) CHLA patient-level ----------------
k = pd.read_parquet(CHLA); k['clinic_code'] = k.CLINIC.astype('category').cat.codes
feats = ['lead', 'AGE', 'new', 'dow', 'hour', 'month', 'h_noshow', 'h_done', 'h_cancel', 'h_resched', 'h_rate', 'days_since_last']
k['days_since_last'] = k.days_since_last.fillna(999).clip(upper=999)
tr, te = k[k.d < '2023-01-01'], k[k.d >= '2023-01-01']
def ev(pr):
    y = te.y.values; o = np.argsort(-pr)[:len(pr) // 10]
    return dict(auc=round(roc_auc_score(y, pr), 3), brier=round(brier_score_loss(y, pr), 4), top10_rate=round(y[o].mean(), 3), top10_capture=round(y[o].sum() / y.sum(), 3))
C = {}
lr = LogisticRegression(max_iter=1000).fit(np.log1p(tr[['lead']]), tr.y); C['Baseline: lead time only (logistic)'] = ev(lr.predict_proba(np.log1p(te[['lead']]))[:, 1])
f2 = feats + ['clinic_code']
pl = np.mean([lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1, random_state=s, verbose=-1).fit(tr[f2], tr.y).predict_proba(te[f2])[:, 1] for s in range(5)], 0)
C['LightGBM'] = ev(pl)
logcols = ['lead', 'h_noshow', 'h_done', 'h_cancel', 'h_resched', 'days_since_last']
def Zc(x, mu=None, sd=None):
    z = x[feats].copy().astype(float); z[logcols] = np.log1p(z[logcols]); return z
z_tr = Zc(tr).fillna(0); mu, sd = z_tr.mean(), z_tr.std().replace(0, 1)
Z = lambda x: ((Zc(x) - mu) / sd).fillna(0).values
va_m = tr.d >= '2022-07-01'; t2, va = tr[~va_m], tr[va_m]
pn = np.mean([predict(train_net(Z(t2), t2.clinic_code, t2.y, np.ones(len(t2)), Z(va), va.clinic_code, va.y, np.ones(len(va)), k.clinic_code.max() + 1, 'clf', s, epochs=80, lr=1e-3), Z(te), te.clinic_code, 'clf') for s in range(5)], 0)
C['Neural net (clinic embedding)'] = ev(pn)
C['Average of LightGBM + neural net'] = ev((pl + pn) / 2)
print('\nCHLA patient-level, test Jan-Jun 2023 (%d visits, %.1f%% no-show)' % (len(te), te.y.mean() * 100))
print(pd.DataFrame(C).T.to_string())
OUT['chla'] = {'metrics': C, 'test_visits': len(te), 'test_rate': round(float(te.y.mean()), 3)}
json.dump(OUT, open('nn_compare_results.json', 'w'), indent=1)
