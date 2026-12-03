import pandas as pd, numpy as np, lightgbm as lgb, holidays, json, statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score, brier_score_loss
r=pd.read_csv('/home/claude/chla/raw.csv',dtype={'ZIPCODE':str})
r['d']=pd.to_datetime(r.APPT_DATE); r['book']=pd.to_datetime(r.BOOK_DATE); r['day']=r.d.dt.normalize()
r=r.drop_duplicates(['MRN','APPT_DATE','CLINIC']); r=r[r.LEAD_TIME>=0]
r=r.sort_values(['MRN','d']).reset_index(drop=True)
# proper history: only appointments on earlier days
for s,col in [('NOSHOW','h_noshow'),('CHECKED OUT','h_done'),('CANCELED','h_cancel'),('RESCHEDULED','h_resched')]:
    r['_x']=(r.APPT_STATUS==s).astype(int)
    cum=r.groupby('MRN')._x.cumsum()-r._x
    same=r.groupby(['MRN','day'])._x.cumsum()-r._x
    r[col]=cum-same
r['h_n']=r.h_noshow+r.h_done; r['h_rate']=np.where(r.h_n>0,r.h_noshow/r.h_n.clip(lower=1),np.nan)
r['prev_day']=r.groupby('MRN').day.shift(1); r['days_since_last']=(r.day-r.prev_day).dt.days
# outcome among kept-or-missed
k=r[r.APPT_STATUS.isin(['CHECKED OUT','CHECKED IN','NOSHOW'])].copy(); k['y']=(k.APPT_STATUS=='NOSHOW').astype(int)
print('analysis rows',len(k),'rate',round(k.y.mean(),4)); print(k.groupby(k.d.dt.year).y.agg(['count','mean']).round(3))
us=holidays.US(years=range(2017,2025))
hd=set(pd.to_datetime(list(us.keys())))
bd=pd.bdate_range('2018-01-01','2024-12-31'); bd=[x for x in bd if x not in hd]
prev={bd[i]:bd[i-1] for i in range(1,len(bd))}
k['post_long_weekend']=k.day.map(lambda x: int(x in prev and (x-prev[x]).days>3))
k['holiday_week']=k.day.map(lambda x: int(any(abs((x-h).days)<=3 for h in hd if h.month in (11,12) and h.day in (25,) or (h.month==11 and h.dayofweek==3))))
k['covid_2020']=((k.day>='2020-03-15')&(k.day<='2020-12-31')).astype(int)
k['dow']=k.d.dt.dayofweek; k['hour']=k.d.dt.hour; k['month']=k.d.dt.month
k['clinic']=k.CLINIC.astype('category').cat.codes; k['new']=(k.APPT_TYPE_STANDARDIZE=='New').astype(int)
k['lead']=k.LEAD_TIME
# effects (adjusted logistic, clustered by day)
k['lead_bin']=pd.cut(k.lead,[-1,0,7,14,30,60,90,1000]).astype(str); k['age_bin']=pd.cut(k.AGE,[-1,2,5,11,17,25,100]).astype(str)
for term in ['post_long_weekend']:
    m=smf.logit(f'y ~ {term} + C(lead_bin) + C(age_bin) + C(CLINIC) + new + C(dow) + ' + ('C(month)' if term=='covid_2020' else 'C(k.d.dt.year)'),data=k).fit(disp=0,cov_type='cluster',cov_kwds={'groups':k.day.rank(method="dense")})
    lo,hi=np.exp(m.conf_int().loc[term]); print(f'{term}: OR {np.exp(m.params[term]):.2f} [{lo:.2f},{hi:.2f}] p={m.pvalues[term]:.3f}  n_days={k[k[term]==1].day.nunique()}')
print('covid 2020 vs rest:',k.groupby('covid_2020').y.agg(['count','mean']).round(3).to_dict()); print('lead time:',k.groupby('lead_bin').y.agg(['count','mean']).round(3).to_dict())
# prediction: train <=2022, test 2023+
tr=k[k.d<'2023-01-01']; te=k[k.d>='2023-01-01']
base=['lead','AGE','clinic','new','dow','hour','month']
hist=base+['h_noshow','h_done','h_cancel','h_resched','h_rate','days_since_last']
leaky=base+['TOTAL_NUMBER_OF_NOSHOW','TOTAL_NUMBER_OF_SUCCESS_APPOINTMENT','TOTAL_NUMBER_OF_CANCELLATIONS','TOTAL_NUMBER_OF_RESCHEDULED','APPT_NUM']
res={}
for name,f in [('lead_time_only',['lead']),('appointment+patient',base),('+ proper history (earlier visits only)',hist),('LEAKY: lifetime totals as given',leaky)]:
    m=lgb.LGBMClassifier(n_estimators=300,learning_rate=0.03,num_leaves=15,min_child_samples=40,subsample=0.8,subsample_freq=1,random_state=0,verbose=-1).fit(tr[f],tr.y)
    p=m.predict_proba(te[f])[:,1]; top=np.argsort(-p)[:max(1,len(te)//10)]
    res[name]={'auc':round(roc_auc_score(te.y,p),3),'brier':round(brier_score_loss(te.y,p),4),'top10_rate':round(te.y.values[top].mean(),3),'top10_capture':round(te.y.values[top].sum()/te.y.sum(),3)}
print('test rows',len(te),'test rate',round(te.y.mean(),3)); print(pd.DataFrame(res).T)
json.dump(res,open('/home/claude/chla/results.json','w'),indent=1)
k.to_parquet('/home/claude/chla/analysis.parquet')
