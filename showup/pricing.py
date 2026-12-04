"""Daily offer engine: who gets what, at what price, under compliance rules, budget and ride capacity.
Rules follow DECISIONS.md (12-17)."""
import numpy as np, pandas as pd
from . import priors as P

RULES = dict(max_item=15.0, max_year=75.0, ride_max_miles=75, ride_min_miles=5, ride_base=12.0, ride_cost_per_mile=0.90,
             call_cost=2.0, free_calls=15, daily_budget=300.0, rides_per_day=4, holdout=0.15, visit_value=165.0,
             enabled=('reminder_call', 'gas_card', 'ride'), uplift=None)

def options(r, used_this_year, R=RULES):
    up = R.get('uplift') or P.INCENTIVE_UPLIFT; en = R['enabled']; o = []
    if 'reminder_call' in en:
        o.append(('reminder_call', R['call_cost'], up['reminder_call'], True))
    if 'gas_card' in en and r.payer not in ('Medicare', 'Medicaid'):          # no cash-equivalents for federal programs
        c = round(min(max(r.trip_cost, 5.0), R['max_item']), 2)               # sized to the real trip, floor $5, cap $15
        o.append(('gas_card', c, up['gas_card'], used_this_year + c <= R['max_year']))
    if 'ride' in en and R['ride_min_miles'] <= r.miles <= R['ride_max_miles']:
        o.append(('ride', round(R['ride_base'] + 2 * r.miles * R['ride_cost_per_mile'], 2), up['ride'], True))
    return o

def plan_day(day_appts, p, used, rng, R=RULES):
    """Offer list for one day.
    Calls: the first `free_calls` each day cost $0 (fits in time staff are already paid for); extra calls cost `call_cost`.
    Free calls go to the patients where a free call adds the most value over their next-best option.
    Gas cards and rides are paid only if the patient comes; calls are always 'paid' (staff time)."""
    up = R.get('uplift') or P.INCENTIVE_UPLIFT
    cand = []
    for (_, r), pi in zip(day_appts.iterrows(), p):
        opts = []
        for name, c, u, ok in options(r, used.get(r.patient_id, 0.0), R):
            if not ok: continue
            pay = 1.0 if name == 'reminder_call' else (1 - pi) + pi * u
            opts.append((name, c, c * pay, pi * u * R['visit_value'], pi * u))
        if opts: cand.append((r, float(pi), opts))
    # value of giving each patient a free call instead of their best paid option
    def best(opts, free):
        b = None
        for name, c, cost, ben, saved in opts:
            if name == 'reminder_call' and free: c, cost = 0.0, 0.0
            if ben - cost > 0 and (b is None or ben - cost > b[3]): b = (name, c, cost, ben - cost, ben, saved)
        return b
    gains = []
    for i, (r, pi, opts) in enumerate(cand):
        paid, free = best(opts, False), best(opts, True)
        if free and free[0] == 'reminder_call':
            gains.append((free[3] - (paid[3] if paid else 0.0), i))
    gains.sort(reverse=True)
    free_set = {i for _, i in gains[:int(R.get('free_calls', 0))]}
    rows = []
    for i, (r, pi, opts) in enumerate(cand):
        b = best(opts, i in free_set)
        if b:
            rows.append(dict(appt_id=r.appt_id, patient_id=r.patient_id, hour=r.hour, town=r.town, miles=r.miles, payer=r.payer,
                             risk=round(pi, 3), offer=b[0], price=b[1], free_call=(i in free_set and b[0] == 'reminder_call'),
                             exp_cost=round(b[2], 2), exp_visits_saved=round(b[5], 3), exp_benefit=round(b[4], 2), exp_net=round(b[3], 2)))
    df = pd.DataFrame(rows)
    if df.empty: return df
    df = df.sort_values('exp_net', ascending=False)
    df = df[~((df.offer == 'ride') & (df.offer.eq('ride').cumsum() > R['rides_per_day']))]   # ride capacity
    df = df[df.exp_cost.cumsum() <= R['daily_budget']].copy()                                 # budget (free calls cost $0)
    df['group'] = np.where(rng.random(len(df)) < R['holdout'], 'holdout', 'offer')        # randomized holdout
    return df
