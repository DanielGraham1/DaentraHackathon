import pandas as pd, numpy as np, json, statsmodels.formula.api as smf, lightgbm as lgb
from sklearn.metrics import roc_auc_score
t=open('/home/claude/chla/weather/raw.txt').read(); d=json.loads(t[t.find('['):t.rfind(']')+1])
clin=['ARCADIA CARE CENTER','SANTA MONICA CLINIC','VALENCIA CARE CENTER','SOUTH BAY CARE CENTER','BAKERSFIELD CARE CLINIC','ENCINO CARE CENTER']
print(len(d),[len(x['daily']['time']) for x in d])
W=[]
for c,x in zip(clin,d):
    w=pd.DataFrame(x['daily']); w['CLINIC']=c; W.append(w)
w=pd.concat(W); w['day']=pd.to_datetime(w.time)
w=w.rename(columns={'temperature_2m_max':'tmax','temperature_2m_min':'tmin','precipitation_sum':'rain','precipitation_hours':'rain_hours'})
w['doy']=w.day.dt.dayofyear
clim=w.groupby(['CLINIC','doy']).tmax.mean().rename('n').reset_index()
clim['tnorm']=clim.groupby('CLINIC').n.transform(lambda s: pd.concat([s.iloc[-15:],s,s.iloc[:15]]).rolling(31,center=True).mean().iloc[15:-15].values)
w=w.merge(clim[['CLINIC','doy','tnorm']],on=['CLINIC','doy']); w['tanom']=w.tmax-w.tnorm
w=w.sort_values(['CLINIC','day']); w['rain_prev']=w.groupby('CLINIC').rain.shift(1)
k=pd.read_parquet('/home/claude/chla/analysis.parquet').merge(w[['CLINIC','day','tmax','tanom','rain','rain_hours','rain_prev']],on=['CLINIC','day'],how='left')
print('unmatched',k.tmax.isna().sum())
k['rainy']=(k.rain>=1).astype(int); k['heavy']=(k.rain>=10).astype(int); k['rain_before']=((k.rain_prev>=1)&(k.rain<1)).astype(int)
k['hot_anom']=(k.tanom>=6).astype(int); k['hot_abs']=(k.tmax>=35).astype(int); k['year']=k.d.dt.year
print('appts on rainy days',k.rainy.sum(),'heavy',k.heavy.sum(),'hot_anom',k.hot_anom.sum(),'hot_abs',k.hot_abs.sum())
print(k.groupby('rainy').y.agg(['count','mean']).round(3)); print(k.groupby('hot_anom').y.agg(['count','mean']).round(3))
base='y ~ C(lead_bin) + C(age_bin) + C(CLINIC, Treatment("ARCADIA CARE CENTER")) + new + C(dow) + C(year) + C(month)'
kk=k[k.CLINIC.isin(clin[:4])]   # drop tiny clinics (no no-shows) to keep model estimable
out={}
for lab,term in [('Rainy day (>=1 mm)','rainy'),('Heavy rain (>=10 mm)','heavy'),('Rain hours (per hour)','rain_hours'),('Rained day before, dry today','rain_before'),('Unusually hot (>=6C above normal)','hot_anom'),('Very hot (>=35C)','hot_abs'),('Max temp (per C)','tmax')]:
    m=smf.logit(base+' + '+term,data=kk).fit(disp=0,cov_type='cluster',cov_kwds={'groups':kk.day.rank(method='dense')})
    lo,hi=np.exp(m.conf_int().loc[term]); out[lab]={'OR':round(float(np.exp(m.params[term])),2),'lo':round(float(lo),2),'hi':round(float(hi),2),'p':round(float(m.pvalues[term]),3),'appts':int(kk[term].astype(bool).sum()) if kk[term].nunique()<=2 else None}
    print(f'{lab:36s} OR {np.exp(m.params[term]):.2f} [{lo:.2f},{hi:.2f}] p={m.pvalues[term]:.3f}')
json.dump(out,open('/home/claude/chla/weather/effects.json','w'),indent=1)
# prediction lift
tr=k[k.d<'2023-01-01']; te=k[k.d>='2023-01-01']
hist=['lead','AGE','clinic','new','dow','hour','month','h_noshow','h_done','h_cancel','h_resched','h_rate','days_since_last']
for name,f in [('history model',hist),('+ weather',hist+['tmax','tanom','rain','rain_hours','rain_prev'])]:
    aucs=[]
    for seed in range(5):
        m=lgb.LGBMClassifier(n_estimators=300,learning_rate=0.03,num_leaves=15,min_child_samples=40,subsample=0.8,subsample_freq=1,random_state=seed,verbose=-1).fit(tr[f],tr.y)
        aucs.append(roc_auc_score(te.y,m.predict_proba(te[f])[:,1]))
    print(name,'AUC',round(np.mean(aucs),3),'+/-',round(np.std(aucs),3))
print('test-period rainy appts',te.rainy.sum())
