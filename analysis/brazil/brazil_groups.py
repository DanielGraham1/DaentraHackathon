import pandas as pd, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
exec(open('/home/claude/scripts/brazil.py').read().split('# splits')[0].replace('print(','(lambda *a,**k:None)('))
tr=df[df.day<'2016-05-25']; te=df[df.day>='2016-05-25'].copy()
nb=tr.groupby('Neighbourhood').y.agg(['sum','count']); prior=tr.y.mean(); enc=((nb['sum']+20*prior)/(nb['count']+20))
for d in (tr,te): d['nbhd_rate']=d.Neighbourhood.map(enc).fillna(prior)
f=['lead','dow','Age','male','Scholarship','Hipertension','Diabetes','Alcoholism','Handcap','SMS_received','nbhd_rate','prior_n','prior_rate']
m=lgb.LGBMClassifier(n_estimators=400,learning_rate=0.03,num_leaves=31,min_child_samples=50,subsample=0.8,subsample_freq=1,random_state=0,verbose=-1).fit(tr[f],tr.y)
te['p']=m.predict_proba(te[f])[:,1]; thr=np.quantile(te.p,0.9)
te['age_grp']=pd.cut(te.Age,[-1,17,39,59,200],labels=['0-17','18-39','40-59','60+'])
for col in ['age_grp','Scholarship','Gender']:
    print(te.groupby(col,observed=True).apply(lambda x: pd.Series({'n':len(x),'auc':roc_auc_score(x.y,x.p),'pred':x.p.mean(),'actual':x.y.mean(),'flagged_share':(x.p>=thr).mean()})).round(3))
