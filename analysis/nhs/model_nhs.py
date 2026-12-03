import pandas as pd, numpy as np, lightgbm as lgb, statsmodels.formula.api as smf, json
p=pd.read_parquet('/home/claude/nhs/cells.parquet'); p['known']=p.attended+p.dna
cell=p.groupby(['time_between_book_and_appt','appt_mode'])[['dna','known']].sum(); cell['r']=cell.dna/cell.known
p=p.join(cell.r,on=['time_between_book_and_appt','appt_mode']); p['exp']=p.r*p.known
p['same_day']=np.where(p.time_between_book_and_appt=='Same Day',p.known,0); p['f2f']=np.where(p.appt_mode=='Face-to-Face',p.known,0)
a=p.groupby(['sub_icb_location_code','region_ons_code','date'])[['dna','known','exp','same_day','f2f']].sum().reset_index()
s=pd.read_csv('/home/claude/nhs/out/shock_calendar.csv',parse_dates=['date'])
a=a.merge(s,on='date')
a=a[(a.date.dt.dayofweek<5)&(a.bank_holiday==0)&(a.known>=200)].copy()
a['rate']=a.dna/a.known; a['exp_rate']=a.exp/a.known; a['sd_share']=a.same_day/a.known; a['f2f_share']=a.f2f/a.known
a['dow']=a.date.dt.dayofweek; a['month']=a.date.dt.month; a['area']=a.sub_icb_location_code.astype('category')
a=a.sort_values(['area','date'])
g=a.groupby('area',observed=True)
a['lag7']=g.rate.shift(5)                         # same weekday one week earlier (5 working days)
a['roll_prior']=g.rate.transform(lambda x: x.shift(5).rolling(20,min_periods=10).mean())  # 4 weeks ending a week ago
outage=a[a.it_outage==1]; a=a[a.it_outage==0]
shock=['post_holiday','xmas_period','storm','heat_alert','england_match_day','england_next_day','school_holiday']
# ---- A. effect sizes at national day level (expected-mix adjusted) ----
n=a.groupby('date').agg(dna=('dna','sum'),exp=('exp','sum'),known=('known','sum')).join(s.set_index('date'))
n['lratio']=np.log(n.dna/n.exp); n['dow']=n.index.dayofweek; n['ym']=n.index.to_period('M').astype(str)
f='lratio ~ C(dow) + C(ym) + '+' + '.join(shock)
m=smf.wls(f,data=n,weights=n.known).fit(cov_type='HC1')
eff={k:{'pct':round((np.exp(m.params[k])-1)*100,1),'lo':round((np.exp(m.conf_int().loc[k,0])-1)*100,1),'hi':round((np.exp(m.conf_int().loc[k,1])-1)*100,1),'p':round(m.pvalues[k],4),'days':int(n[k].sum())} for k in shock}
print(pd.DataFrame(eff).T)
# ---- B. predictive lift, area-day, time split ----
d=a.dropna(subset=['lag7','roll_prior']).copy()
d['area_code']=d.area.cat.codes
base=['area_code','dow','month','exp_rate','sd_share','f2f_share','lag7','roll_prior']
full=base+shock
tr=d[d.date<'2026-01-01']; te=d[d.date>='2026-01-01']
res={}
for name,feats in [('baseline',base),('with_signals',full)]:
    mdl=lgb.LGBMRegressor(n_estimators=600,learning_rate=0.03,num_leaves=31,min_child_samples=40,subsample=0.8,subsample_freq=1,colsample_bytree=0.9,random_state=0,verbose=-1)
    mdl.fit(tr[feats],tr.rate,sample_weight=tr.known,categorical_feature=['area_code'])
    pr=mdl.predict(te[feats]); w=te.known
    mae=np.average(np.abs(pr-te.rate),weights=w); rmse=np.sqrt(np.average((pr-te.rate)**2,weights=w))
    ss=np.average((te.rate-np.average(te.rate,weights=w))**2,weights=w); r2=1-rmse**2/ss
    # shock days only
    sh=te[shock].sum(axis=1)>0; mae_s=np.average(np.abs(pr[sh]-te.rate[sh]),weights=w[sh])
    res[name]={'mae_pts':round(mae*100,3),'rmse_pts':round(rmse*100,3),'r2':round(r2,3),'mae_shock_days_pts':round(mae_s*100,3),'test_rows':int(len(te)),'shock_rows':int(sh.sum())}
    te=te.assign(**{'pred_'+name:pr})
    if name=='with_signals':
        imp=pd.Series(mdl.booster_.feature_importance('gain'),index=feats); imp=(imp/imp.sum()*100).round(1).sort_values(ascending=False)
print(json.dumps(res,indent=1)); print(imp)
# naive baseline: lag7
nv=np.average(np.abs(te.lag7-te.rate),weights=te.known); print('naive lag7 MAE pts',round(nv*100,3))
json.dump({'effects':eff,'prediction':res,'naive_lag7_mae_pts':round(nv*100,3),'importance':imp.to_dict(),
  'outage':{'date':'2024-07-19','national_rate':round(outage.dna.sum()/outage.known.sum()*100,1),'area_median':round(outage.rate.median()*100,1),'area_min':round(outage.rate.min()*100,1),'area_max':round(outage.rate.max()*100,1)},
  'overall_rate':round(a.dna.sum()/a.known.sum()*100,2),'rows':int(len(a)),'days':int(a.date.nunique())},open('/home/claude/nhs/out/results.json','w'),indent=1)
te[['date','sub_icb_location_code','rate','pred_baseline','pred_with_signals','known']+shock].to_csv('/home/claude/nhs/out/test_predictions.csv',index=False)
