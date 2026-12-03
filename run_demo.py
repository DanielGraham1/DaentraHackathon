"""End-to-end demo: synthetic Colorado clinic -> train -> test -> 3-month incentive pilot with randomized holdout.
Then the same engine on real CHLA data."""
import json, numpy as np, pandas as pd, statsmodels.formula.api as smf
from showup import synth, model, pricing, priors as P
import os
CHLA = os.environ.get('CHLA_PARQUET', 'data/chla/analysis.parquet')
os.makedirs('out', exist_ok=True)
rng = np.random.default_rng(11)
a, ctx = synth.generate(); a = model.prep(a)
res = {'data': 'SYNTHETIC clinic, San Luis Valley CO (approx. town locations)', 'appointments': len(a), 'noshow_rate': round(a.noshow.mean(), 3)}

# 1) Model test: train 2024-01..2025-06, test 2025-07..09 (unseen)
tr, te = a[a.day < '2025-07-01'], a[(a.day >= '2025-07-01') & (a.day < '2025-10-01')]
res['model_test'] = model.compare(tr, te)
for k, v in res['model_test'].items(): print(f"{k:34s} AUC {v['auc']}  top10% rate {v['top10_rate']}  captures {v['top10_capture']}")

# 2) Recovery test: can we get back the effects we planted?
f = 'noshow ~ np.log1p(lead) + h_rate + new + miles + trip_cost + medicaid + ' + ' + '.join(model.SIG)
m = smf.logit(f, data=a).fit(disp=0)
rec = {s: dict(planted=P.SIGNALS[s][0], recovered=round(float(np.exp(m.params[s])), 3), lo=round(float(np.exp(m.conf_int().loc[s, 0])), 3), hi=round(float(np.exp(m.conf_int().loc[s, 1])), 3)) for s in model.SIG}
rec['trip_cost_per_$'] = dict(planted=P.TRIP_COST_OR_PER_DOLLAR, recovered=round(float(np.exp(m.params.trip_cost)), 3), lo=round(float(np.exp(m.conf_int().loc['trip_cost', 0])), 3), hi=round(float(np.exp(m.conf_int().loc['trip_cost', 1])), 3))
res['recovery'] = rec; print(pd.DataFrame(rec).T)

# 3) Pilot Oct-Dec 2025: retrain on everything before, plan offers daily, simulate outcomes
feats = model.CORE + model.LOCAL + model.SIG
mdl = model.fit(a[a.day < '2025-10-01'], feats)
pilot = a[a.day >= '2025-10-01'].copy(); pilot['p_hat'] = mdl.predict_proba(pilot[feats])[:, 1]
used, plans = {}, []
for d, g in pilot.groupby('day'):
    pl = pricing.plan_day(g, g.p_hat.values, used, rng)
    if pl.empty: continue
    pl['day'] = d; plans.append(pl)
    for _, r in pl[(pl.group == 'offer') & (pl.offer == 'gas_card')].iterrows(): used[r.patient_id] = used.get(r.patient_id, 0) + r.price
pl = pd.concat(plans).merge(pilot[['appt_id', 'noshow', 'p_true']], on='appt_id')
rescue = rng.random(len(pl)) < pl.offer.map(P.INCENTIVE_UPLIFT)
pl['outcome'] = np.where((pl.group == 'offer') & (pl.noshow == 1) & rescue, 0, pl.noshow)
pl['paid'] = np.where(pl.group == 'holdout', 0, np.where(pl.offer == 'reminder_call', pl.price, np.where(pl.outcome == 0, pl.price, 0)))
o, h = pl[pl.group == 'offer'], pl[pl.group == 'holdout']
saved = (h.outcome.mean() - o.outcome.mean()) * len(o)
bs = [(h.outcome.sample(frac=1, replace=True, random_state=i).mean() - o.outcome.sample(frac=1, replace=True, random_state=i).mean()) * len(o) for i in range(2000)]
lo_s, hi_s = np.percentile(bs, [5, 95])
res['pilot'] = dict(days=int(pl.day.nunique()), offers=len(o), holdout=len(h), mix=o.offer.value_counts().to_dict(),
    offered_noshow=round(o.outcome.mean(), 3), holdout_noshow=round(h.outcome.mean(), 3), spend=round(o.paid.sum(), 0),
    visits_saved_est=round(saved, 1), visits_saved_90ci=[round(lo_s, 1), round(hi_s, 1)], net_true=round((o.noshow - o.outcome).sum() * pricing.RULES['visit_value'] - o.paid.sum(), 0), net_est=round(saved * pricing.RULES['visit_value'] - o.paid.sum(), 0),
    true_visits_saved=int((o.noshow - o.outcome).sum()))
print(res['pilot'])
day = pl[pl.day == pl.day.max()].sort_values('exp_net', ascending=False)
day.to_csv('out/offer_list_example.csv', index=False)
print(day[['town', 'miles', 'payer', 'risk', 'offer', 'price', 'exp_net', 'group']].head(12).to_string(index=False))

# 4) Same engine, real US data (CHLA, observed). Needs the Mendeley file prepared by analysis/chla/chla.py.
if os.path.exists(CHLA):
    k = pd.read_parquet(CHLA).rename(columns={'MRN': 'patient_id', 'y': 'noshow', 'AGE': 'age'})
    k['day'] = k.d.dt.normalize(); k = model.prep(k)
    for c in model.SIG: k[c] = 0
    res['chla_real'] = {n: {kk: v[kk] for kk in ['auc', 'top10_rate', 'top10_capture', 'base_rate']} for n, v in model.compare(k[k.day < '2023-01-01'], k[k.day >= '2023-01-01']).items() if 'distance' not in n and 'signals' not in n}
    print('CHLA real:', res['chla_real'])
json.dump(res, open('out/demo_results.json', 'w'), indent=1, default=str)
