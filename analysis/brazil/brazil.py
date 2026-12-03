import pandas as pd, numpy as np, lightgbm as lgb, json
from sklearn.metrics import roc_auc_score, brier_score_loss
df=pd.read_csv('/home/claude/brazil/noshow.csv')
df['sched']=pd.to_datetime(df.ScheduledDay).dt.tz_localize(None); df['day']=pd.to_datetime(df.AppointmentDay).dt.tz_localize(None).dt.normalize()
df['lead']=(df.day-df.sched.dt.normalize()).dt.days
n0=len(df); df=df[(df.lead>=0)&(df.Age>=0)].copy()
df['y']=(df['No-show']=='Yes').astype(int)
print('rows',n0,'kept',len(df),'rate',round(df.y.mean(),4),'days',df.day.min().date(),df.day.max().date(),'appt days',df.day.nunique())
print(df.groupby(df.day.dt.date).y.agg(['count','mean']).round(3).to_string())
# patient history from strictly earlier appointment days
df=df.sort_values(['PatientId','day','sched'])
g=df.groupby('PatientId')
df['prior_n']=g.cumcount()
df['prior_ns']=g.y.cumsum()-df.y
# remove same-day contamination: history only from earlier days
same=df.groupby(['PatientId','day']).cumcount()
sameday_ns=df.groupby(['PatientId','day']).y.cumsum()-df.y
df['prior_n']=df.prior_n-same; df['prior_ns']=df.prior_ns-sameday_ns
df['prior_rate']=np.where(df.prior_n>0,df.prior_ns/df.prior_n.clip(lower=1),np.nan)
df['dow']=df.day.dt.dayofweek; df['male']=(df.Gender=='M').astype(int)
df['lead_bin']=pd.cut(df.lead,[-1,0,1,7,14,30,200],labels=['same','1','2-7','8-14','15-30','30+'])
# calendar signals (pre-specified): Corpus Christi Thu 26 May 2016 is a holiday; Fri 27 May 'ponte' (bridge day)
df['bridge_day']=(df.day=='2016-05-27').astype(int)
df['pre_holiday']=(df.day=='2016-05-25').astype(int)
df['post_holiday_week']=(df.day=='2016-05-30').astype(int)
# SMS confounding
print('\nSMS raw:',df.groupby('SMS_received').y.mean().round(3).to_dict())
t=df[df.lead>=3].groupby(['lead_bin','SMS_received'],observed=True).y.agg(['count','mean']).round(3); print(t)
# splits
tr=df[df.day<'2016-05-25']; te=df[df.day>='2016-05-25']
nb=tr.groupby('Neighbourhood').y.agg(['sum','count']); prior=tr.y.mean()
enc=((nb['sum']+20*prior)/(nb['count']+20))
for d in (tr,te): d['nbhd_rate']=d.Neighbourhood.map(enc).fillna(prior)
base=['lead','dow','Age','male','Scholarship','Hipertension','Diabetes','Alcoholism','Handcap','SMS_received','nbhd_rate']
hist=base+['prior_n','prior_rate']
full=hist+['bridge_day','pre_holiday','post_holiday_week']
res={}
for name,f in [('appointment_and_patient',base),('+ patient_history',hist),('+ calendar_signals',full)]:
    m=lgb.LGBMClassifier(n_estimators=400,learning_rate=0.03,num_leaves=31,min_child_samples=50,subsample=0.8,subsample_freq=1,random_state=0,verbose=-1)
    m.fit(tr[f],tr.y); p=m.predict_proba(te[f])[:,1]
    k=int(len(te)*0.1); top=np.argsort(-p)[:k]
    res[name]={'auc':round(roc_auc_score(te.y,p),4),'brier':round(brier_score_loss(te.y,p),4),'top10pct_noshow_rate':round(te.y.values[top].mean(),3),'top10pct_capture':round(te.y.values[top].sum()/te.y.sum(),3)}
    te=te.assign(**{'p_'+name:p})
# simple baseline: lead time only
from sklearn.linear_model import LogisticRegression
lr=LogisticRegression(max_iter=1000).fit(np.log1p(tr[['lead']]),tr.y); pl=lr.predict_proba(np.log1p(te[['lead']]))[:,1]
res['lead_time_only_logistic']={'auc':round(roc_auc_score(te.y,pl),4),'brier':round(brier_score_loss(te.y,pl),4)}
print(json.dumps(res,indent=1))
# calibration of best
pb=te['p_+ calendar_signals']; cb=pd.qcut(pb,10,labels=False,duplicates='drop')
cal=te.assign(b=cb).groupby('b').agg(pred=('p_+ calendar_signals','mean'),actual=('y','mean'),n=('y','size')).round(3); print(cal)
# calendar effect raw: day-level rates around holiday
print(df[df.day.between('2016-05-23','2016-06-03')].groupby(df.day.dt.date).y.agg(['count','mean']).round(3))
json.dump({'results':res,'calibration':cal.to_dict(orient='records'),'base_rate':round(df.y.mean(),4),'rows':int(len(df)),'test_rows':int(len(te))},open('/home/claude/brazil/results.json','w'),indent=1)
