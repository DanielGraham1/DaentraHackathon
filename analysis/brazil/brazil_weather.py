import pandas as pd, numpy as np, json, statsmodels.formula.api as smf
from scipy.stats import spearmanr
w=pd.DataFrame(json.load(open('/home/claude/brazil/weather_vitoria.json'))); w['day']=pd.to_datetime(w.time); w=w.set_index('day').drop(columns='time')
w['precip_prev']=w.precip.shift(1); w['precip_hours_prev']=w.precip_hours.shift(1)
d=pd.read_csv('/home/claude/brazil/daily_ratio.csv',parse_dates=['day']).set_index('day').join(w)
d['t']=(d.index-d.index.min()).days; d['rainy']=(d.precip>=1).astype(int); d['heavy']=(d.precip>=5).astype(int)
print(d[['n','ratio','precip','precip_hours','precip_prev','tmax','event']].round(3).to_string())
print('\nSpearman correlations with daily ratio (n=26 days):')
for c in ['precip','precip_hours','precip_prev','tmax','tmin','wind','t']:
    r,p=spearmanr(d[c],d.ratio); print(f'  {c:14s} rho={r:+.2f} p={p:.3f}')
print('\nrainy (>=1mm) vs dry: ratio', d.groupby('rainy').ratio.agg(['mean','count']).round(3).to_dict())
print('heavy (>=5mm) days:', d[d.heavy==1].ratio.round(3).to_dict())
# appointment level with weather, controlling for patient mix, day of week, linear time trend; SE clustered by day
df=pd.read_csv('/home/claude/brazil/noshow.csv')
df['sched']=pd.to_datetime(df.ScheduledDay).dt.tz_localize(None); df['day']=pd.to_datetime(df.AppointmentDay).dt.tz_localize(None).dt.normalize()
df['lead']=(df.day-df.sched.dt.normalize()).dt.days
df=df[(df.lead>=0)&(df.Age>=0)&(df.day.dt.dayofweek<5)].copy(); df['y']=(df['No-show']=='Yes').astype(int)
df['lead_bin']=pd.cut(df.lead,[-1,0,1,3,7,14,30,200]).astype(str); df['age_bin']=pd.cut(df.Age,[-1,12,19,29,44,59,200]).astype(str)
df=df.join(w,on='day'); df['t']=(df.day-df.day.min()).dt.days; df['dow']=df.day.dt.dayofweek
df['rain_mm']=df.precip; df['rainy']=(df.precip>=1).astype(int); df['heavy']=(df.precip>=5).astype(int)
base='y ~ C(lead_bin) + C(age_bin) + C(Gender) + Scholarship + Hipertension + Diabetes + Alcoholism + SMS_received + C(dow)'
out={}
for lab,term in [('rainy day (>=1mm)','rainy'),('heavy rain (>=5mm)','heavy'),('rain hours','precip_hours'),('rain previous day (mm)','precip_prev'),('max temp (per °C)','tmax')]:
    for trend in [False,True]:
        f=base+' + '+term+(' + t' if trend else '')
        r=smf.logit(f,data=df).fit(disp=0,cov_type='cluster',cov_kwds={'groups':df.day.dt.dayofyear})
        lo,hi=np.exp(r.conf_int().loc[term]); key=lab+(' | +trend' if trend else '')
        out[key]=f"OR {np.exp(r.params[term]):.3f} [{lo:.3f}, {hi:.3f}] p={r.pvalues[term]:.3f}"
        print(f'{key:38s} {out[key]}')
json.dump(out,open('/home/claude/brazil/weather_results.json','w'),indent=1)
