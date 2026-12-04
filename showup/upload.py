"""Score a clinic's own appointment export. Past rows (noshow 0/1) train the model; future rows (noshow blank) get risk scores."""
import numpy as np, pandas as pd, holidays
from . import model, geo, priors as P

REQUIRED = ['day', 'patient_id', 'lead', 'age', 'payer', 'zip', 'hour', 'noshow']
TEMPLATE = pd.DataFrame({'day': ['2025-03-03', '2025-03-03', '2025-03-04'], 'patient_id': [1001, 1002, 1001], 'lead': [14, 2, 30],
                         'age': [67, 34, 67], 'payer': ['Medicare', 'Commercial', 'Medicare'], 'zip': ['81144', '81101', '81144'],
                         'hour': [9, 13, 10], 'noshow': [0, 1, '']})

def validate(df):
    missing = [c for c in REQUIRED if c not in df.columns]
    return missing

def prepare(df, gas_price=3.30, clinic=geo.CLINIC):
    """Distances use Census zip code points for any US zip (DECISIONS.md: no home addresses needed)."""
    a = df.copy(); a['day'] = pd.to_datetime(a.day); a['zip'] = a.zip.astype(str).str.strip().str[:5].str.zfill(5)
    a['noshow'] = pd.to_numeric(a.noshow, errors='coerce')
    def miles(z):
        pt = geo.zip_point(z)
        return geo.road_miles(*pt, c=clinic) if pt else np.nan
    a['miles'] = a.zip.map(miles); a['miles'] = a.miles.fillna(a.miles.median() if a.miles.notna().any() else 20)
    a['town'] = a.zip.map(lambda z: geo.ZIPS[z][0] if z in geo.ZIPS else z)
    a['trip_cost'] = (2 * a.miles / P.MPG * gas_price).round(2)
    us = holidays.US(years=range(a.day.dt.year.min() - 1, a.day.dt.year.max() + 2), subdiv='CO')
    days = pd.bdate_range(a.day.min() - pd.Timedelta(days=10), a.day.max()); days = days[~days.isin([pd.Timestamp(h) for h in us])]
    gap = pd.Series(days).diff().dt.days.fillna(1).values
    post = dict(zip(days, (gap > 3) | ((gap > 1) & (days.dayofweek > 0))))
    a['post_holiday'] = a.day.map(post).fillna(False).astype(int)
    a['xmas_period'] = (((a.day.dt.month == 12) & (a.day.dt.day >= 20)) | ((a.day.dt.month == 1) & (a.day.dt.day <= 3))).astype(int)
    for c in ['unusual_heat', 'snow_day', 'heavy_rain']: a[c] = 0      # filled by the weather connector when connected
    a['appt_id'] = np.arange(1, len(a) + 1)
    hist = a.assign(noshow=a.noshow.fillna(0))                          # future rows count as attended for history
    hist = model.prep(hist); hist['noshow'] = hist.appt_id.map(a.set_index('appt_id').noshow)
    return hist

def score(df, gas_price=3.30, clinic_zip=None):
    clinic = geo.CLINIC
    if clinic_zip and geo.zip_point(clinic_zip):
        lat, lon = geo.zip_point(clinic_zip); clinic = dict(name='Your clinic', zip=str(clinic_zip), lat=lat, lon=lon)
    a = prepare(df, gas_price, clinic); f = [c for c in model.CORE + model.LOCAL + model.SIG if c in a]
    past, future = a[a.noshow.notna()], a[a.noshow.isna()]
    if len(past) < 500 or past.noshow.nunique() < 2:
        raise ValueError(f'Need at least 500 past appointments with outcomes (found {len(past)}).')
    m = model.fit(past.assign(noshow=past.noshow.astype(int)), f)
    out = future.copy() if len(future) else past.tail(200).copy()
    out['p_hat'] = m.predict_proba(out[f])[:, 1]
    return out, len(past)
