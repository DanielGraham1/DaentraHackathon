"""Simulated incentive pilot on the SYNTHETIC clinic: plan offers daily, apply the assumed uplift, measure with the holdout."""
import numpy as np, pandas as pd
from . import pricing, priors as P

def run(pilot, rules=None, seed=11):
    R = dict(pricing.RULES, **(rules or {})); rng = np.random.default_rng(seed)
    up = R.get('uplift') or P.INCENTIVE_UPLIFT
    used, plans = {}, []
    for d, g in pilot.groupby('day'):
        pl = pricing.plan_day(g, g.p_hat.values, used, rng, R)
        if pl.empty: continue
        pl['day'] = d; plans.append(pl)
        for _, r in pl[(pl.group == 'offer') & (pl.offer == 'gas_card')].iterrows(): used[r.patient_id] = used.get(r.patient_id, 0) + r.price
    if not plans: return None
    pl = pd.concat(plans).merge(pilot[['appt_id', 'noshow']], on='appt_id')
    rescue = rng.random(len(pl)) < pl.offer.map(up)
    pl['outcome'] = np.where((pl.group == 'offer') & (pl.noshow == 1) & rescue, 0, pl.noshow)
    pl['paid'] = np.where(pl.group == 'holdout', 0, np.where(pl.offer == 'reminder_call', pl.price, np.where(pl.outcome == 0, pl.price, 0)))   # free calls have price 0
    o, h = pl[pl.group == 'offer'], pl[pl.group == 'holdout']
    diff = h.outcome.mean() - o.outcome.mean()
    bs = [(h.outcome.sample(frac=1, replace=True, random_state=i).mean() - o.outcome.sample(frac=1, replace=True, random_state=i).mean()) for i in range(1000)]
    lo, hi = np.percentile(bs, [5, 95])
    true_saved = int((o.noshow - o.outcome).sum())
    summary = dict(days=int(pl.day.nunique()), offers=len(o), holdout=len(h), mix=o.offer.value_counts().to_dict(), free_calls=int(o.free_call.sum()),
                   offered_rate=o.outcome.mean(), holdout_rate=h.outcome.mean(), spend=float(o.paid.sum()),
                   measured_saved=diff * len(o), measured_lo=lo * len(o), measured_hi=hi * len(o),
                   true_saved=true_saved, true_net=true_saved * R['visit_value'] - float(o.paid.sum()),
                   expected_saved=float(o.exp_visits_saved.sum()))
    return summary, pl
