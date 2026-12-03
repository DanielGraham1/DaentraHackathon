"""SYNTHETIC rural clinic. Outcomes are generated from priors.py, so the model's job is to recover them.
This proves the machinery works end to end; it is not evidence that the effects are real."""
import numpy as np, pandas as pd, holidays
from scipy.special import logit, expit
from . import priors as P, geo

def daily_context(start, end, rng):
    d = pd.DataFrame({'day': pd.bdate_range(start, end)})
    us = holidays.US(years=range(d.day.dt.year.min()-1, d.day.dt.year.max()+2), subdiv='CO')
    closed = set(pd.Timestamp(h) for h in us)
    d = d[~d.day.isin(closed)].reset_index(drop=True)
    gap = d.day.diff().dt.days.fillna(1)
    d['post_holiday'] = ((gap > 3) | ((gap > 1) & (d.day.dt.dayofweek > 0))).astype(int)
    d['xmas_period'] = (((d.day.dt.month == 12) & (d.day.dt.day >= 20)) | ((d.day.dt.month == 1) & (d.day.dt.day <= 3))).astype(int)
    doy = d.day.dt.dayofyear
    d['tnorm'] = 15 - 13*np.cos(2*np.pi*(doy-15)/365)        # Alamosa-like seasonal max temp, C (synthetic)
    d['tmax'] = d.tnorm + rng.normal(0, 4, len(d))
    d['unusual_heat'] = (d.tmax - d.tnorm >= 6).astype(int)
    winter = d.day.dt.month.isin([11, 12, 1, 2, 3])
    d['snow_day'] = (winter & (rng.random(len(d)) < 0.10)).astype(int)
    d['heavy_rain'] = ((~winter) & (rng.random(len(d)) < 0.04)).astype(int)
    walk = np.cumsum(rng.normal(0, 0.02, len(d)))             # synthetic stand-in for EIA PADD 4 weekly price
    d['gas_price'] = (3.30 + walk - walk.mean()).round(2)
    return d

def patients(n, rng):
    z = list(geo.ZIPS); w = np.array([geo.ZIPS[k][3] for k in z]); w /= w.sum()
    p = pd.DataFrame({'patient_id': np.arange(1, n+1), 'zip': rng.choice(z, n, p=w)})
    p['town'] = p.zip.map(lambda k: geo.ZIPS[k][0])
    p['miles'] = p.zip.map(lambda k: geo.road_miles(*geo.ZIPS[k][1:3])).round(1) + rng.uniform(0, 6, n).round(1)
    p['age'] = rng.choice([4, 12, 30, 45, 60, 72, 82], n, p=[.08, .08, .17, .2, .17, .18, .12]) + rng.integers(-3, 4, n)
    p['payer'] = np.where(p.age >= 65, np.where(rng.random(n) < .85, 'Medicare', 'Commercial'),
                          rng.choice(['Medicaid', 'Commercial', 'Self-pay'], n, p=[.42, .48, .10]))
    p['risk'] = rng.normal(0, P.PATIENT_SD, n)
    return p

def lead_logodds(lead):
    i = np.searchsorted(P.LEAD_BINS, lead, side='right') - 1
    return logit(np.array(P.LEAD_RATE)[i])

def generate(start='2024-01-01', end='2025-12-31', n_patients=5000, per_day=45, target=0.11, seed=7):
    rng = np.random.default_rng(seed)
    ctx = daily_context(start, end, rng); pt = patients(n_patients, rng)
    w = np.exp(rng.normal(0, .8, n_patients)); w /= w.sum()   # some patients visit often
    rows = []
    for _, c in ctx.iterrows():
        k = rng.poisson(per_day)
        ids = rng.choice(pt.patient_id.values, k, p=w)
        lead = np.minimum(rng.choice([0, 3, 10, 21, 45, 75, 110], k, p=[.10, .22, .18, .18, .17, .09, .06]) + rng.integers(0, 6, k), 150)
        rows.append(pd.DataFrame({'day': c.day, 'patient_id': ids, 'lead': lead, 'hour': rng.integers(8, 17, k)}))
    a = pd.concat(rows, ignore_index=True).merge(pt, on='patient_id').merge(ctx, on='day')
    a = a.sort_values(['day', 'hour']).reset_index(drop=True)
    a['new'] = (~a.duplicated('patient_id')).astype(int)
    a['trip_cost'] = (2 * a.miles / P.MPG * a.gas_price).round(2)
    eta = lead_logodds(a.lead) + a.risk + np.log(P.NEW_PATIENT_OR) * a.new \
        + np.log(P.DIST_OR_PER_10MI) * a.miles / 10 + np.log(P.TRIP_COST_OR_PER_DOLLAR) * a.trip_cost \
        + np.where(a.payer == 'Medicaid', np.log(1.2), 0)
    for s, (orr, _, _) in P.SIGNALS.items():
        eta = eta + np.log(orr) * a[s]
    lo, hi = -5, 5
    for _ in range(40):                                        # solve intercept to hit target rate
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if expit(eta + mid).mean() < target else (lo, mid)
    a['p_true'] = expit(eta + mid)
    a['u'] = rng.random(len(a))                                # fixed random draw: same patient-day, same luck, with or without an offer
    a['noshow'] = (a.u < a.p_true).astype(int)
    a['appt_id'] = np.arange(1, len(a) + 1)
    a['data_label'] = 'synthetic'
    return a, ctx
