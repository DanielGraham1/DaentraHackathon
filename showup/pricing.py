"""Daily offer engine: who gets what, at what price, under compliance rules and a budget."""
import numpy as np, pandas as pd
from . import priors as P

RULES = dict(max_item=15.0, max_year=75.0, ride_max_miles=75, ride_cost_per_mile=0.90, ride_base=12.0, ride_min_miles=5, call_cost=2.0,
             daily_budget=300.0, holdout=0.15, visit_value=165.0)
# Compliance defaults agreed earlier: Medicare/Medicaid -> rides or calls only (no cash-equivalents);
# $15 per item / $75 per year nominal-value caps; rides within 75 miles (rural local-transport safe harbor).

def options(r, used_this_year, R=RULES):
    o = [('reminder_call', R['call_cost'], P.INCENTIVE_UPLIFT['reminder_call'], True)]
    if r.payer not in ('Medicare', 'Medicaid'):
        c = round(min(max(r.trip_cost, 5.0), R['max_item']), 2)      # gas card sized to the real trip, floor $5
        o.append(('gas_card', c, P.INCENTIVE_UPLIFT['gas_card'], used_this_year + c <= R['max_year']))
    if R['ride_min_miles'] <= r.miles <= R['ride_max_miles']:
        o.append(('ride', round(R['ride_base'] + 2 * r.miles * R['ride_cost_per_mile'], 2), P.INCENTIVE_UPLIFT['ride'], True))
    return o

def plan_day(day_appts, p, used, rng, R=RULES):
    """Return the offer list for one day. Cost is paid only if the patient comes (calls are always paid)."""
    rows = []
    for (_, r), pi in zip(day_appts.iterrows(), p):
        best = None
        for name, c, u, ok in options(r, used.get(r.patient_id, 0.0), R):
            if not ok: continue
            pay = 1.0 if name == 'reminder_call' else (1 - pi) + pi * u
            benefit, cost = pi * u * R['visit_value'], c * pay
            if benefit - cost > 0 and (best is None or benefit - cost > best[3]):
                best = (name, c, cost, benefit - cost, benefit)
        if best:
            rows.append(dict(appt_id=r.appt_id, patient_id=r.patient_id, town=r.town, miles=r.miles, payer=r.payer, risk=round(pi, 3),
                             offer=best[0], price=best[1], exp_cost=round(best[2], 2), exp_benefit=round(best[4], 2), exp_net=round(best[3], 2)))
    df = pd.DataFrame(rows)
    if df.empty: return df
    df = df.sort_values('exp_net', ascending=False)
    df = df[df.exp_cost.cumsum() <= R['daily_budget']].copy()
    df['group'] = np.where(rng.random(len(df)) < R['holdout'], 'holdout', 'offer')   # randomized: measures real lift
    return df
