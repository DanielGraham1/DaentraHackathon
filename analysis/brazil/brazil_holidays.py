import pandas as pd, numpy as np, statsmodels.formula.api as smf
df=pd.read_csv('/home/claude/brazil/noshow.csv')
df['sched']=pd.to_datetime(df.ScheduledDay).dt.tz_localize(None); df['day']=pd.to_datetime(df.AppointmentDay).dt.tz_localize(None).dt.normalize()
df['lead']=(df.day-df.sched.dt.normalize()).dt.days
df=df[(df.lead>=0)&(df.Age>=0)].copy(); df['y']=(df['No-show']=='Yes').astype(int)
df=df[df.day.dt.dayofweek<5]   # drop the tiny Saturday
df['lead_bin']=pd.cut(df.lead,[-1,0,1,3,7,14,30,200]).astype(str)
df['age_bin']=pd.cut(df.Age,[-1,12,19,29,44,59,200]).astype(str)
# expected no-show for each appointment from a model WITHOUT any date info (lead, age, sex, conditions, SMS, neighbourhood)
m=smf.logit('y ~ C(lead_bin) + C(age_bin) + C(Gender) + Scholarship + Hipertension + Diabetes + Alcoholism + SMS_received',data=df).fit(disp=0)
df['exp']=m.predict(df)
d=df.groupby('day').agg(n=('y','size'),obs=('y','mean'),exp=('exp','mean'))
d['ratio']=d.obs/d.exp; d['dow']=d.index.day_name().str[:3]
events={'2016-05-02':'Mon after Labor Day (Sun May 1)','2016-05-12':'Morning after Senate impeachment vote (overnight May 11–12)',
        '2016-05-25':'Day before Corpus Christi holiday (Thu May 26)','2016-05-30':'First day back after Corpus Christi long weekend (Thu–Sun)'}
d['event']=[events.get(str(x.date()),'') for x in d.index]
d['rank_high']=d.ratio.rank(ascending=False).astype(int)
sd=d.ratio.std(); d['z']=((d.ratio-d.ratio.mean())/sd).round(2)
print(d.round(3).to_string())
print('\nnormal days ratio mean',round(d[d.event==''].ratio.mean(),3),'sd',round(d[d.event==''].ratio.std(),3))
# appointment-level test: each event day vs all other days, adjusted for patient mix, SEs clustered by day
for k,v in events.items():
    df['ev']=(df.day==k).astype(int)
    r=smf.logit('y ~ ev + C(lead_bin) + C(age_bin) + C(Gender) + Scholarship + Hipertension + Diabetes + Alcoholism + SMS_received + C(day.dt.dayofweek)',data=df).fit(disp=0,cov_type='cluster',cov_kwds={'groups':df.day.dt.dayofyear})
    lo,hi=np.exp(r.conf_int().loc['ev']); print(f"{k} {v[:45]:45s} OR={np.exp(r.params['ev']):.2f} [{lo:.2f},{hi:.2f}] p={r.pvalues['ev']:.3f}")
# lead-in: appointments BOOKED right before the holiday vs others? and long-weekend effect on appointments whose wait spanned the holiday
df['spans_holiday']=((df.sched.dt.normalize()<'2016-05-26')&(df.day>'2016-05-29')).astype(int)
sub=df[df.day>'2016-05-29']
r=smf.logit('y ~ spans_holiday + C(lead_bin) + C(age_bin) + C(Gender) + Scholarship + SMS_received',data=sub).fit(disp=0,cov_type='cluster',cov_kwds={'groups':sub.day.dt.dayofyear})
print('booked before / held after the long weekend (appts May30–Jun8): OR',round(np.exp(r.params['spans_holiday']),2),np.exp(r.conf_int().loc['spans_holiday']).round(2).tolist(),'p',round(r.pvalues['spans_holiday'],3))
d.to_csv('/home/claude/brazil/daily_ratio.csv')
