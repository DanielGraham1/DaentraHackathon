import pandas as pd, numpy as np, lightgbm as lgb, json
p=pd.read_parquet('/home/claude/nhs/cells.parquet'); p['known']=p.attended+p.dna
cell=p.groupby(['time_between_book_and_appt','appt_mode'])[['dna','known']].sum(); cell['r']=cell.dna/cell.known
p=p.join(cell.r,on=['time_between_book_and_appt','appt_mode']); p['exp']=p.r*p.known
p['same_day']=np.where(p.time_between_book_and_appt=='Same Day',p.known,0); p['f2f']=np.where(p.appt_mode=='Face-to-Face',p.known,0)
a=p.groupby(['sub_icb_location_code','region_ons_code','date'])[['dna','known','exp','same_day','f2f']].sum().reset_index()
s=pd.read_csv('/home/claude/nhs/out/shock_calendar.csv',parse_dates=['date'])
w=pd.read_csv('/home/claude/nhs/weather/region_daily.csv',parse_dates=['date'])
a=a.merge(s,on='date').merge(w[['region_ons_code','date','tmax','tmin','tmax_anom','rain','rain_hours','snow_any','gust','frost','hot_anom','rain_prev']],on=['region_ons_code','date'])
a=a[(a.date.dt.dayofweek<5)&(a.bank_holiday==0)&(a.known>=200)&(a.it_outage==0)].copy()
a['rate']=a.dna/a.known; a['exp_rate']=a.exp/a.known; a['sd_share']=a.same_day/a.known; a['f2f_share']=a.f2f/a.known
a['dow']=a.date.dt.dayofweek; a['month']=a.date.dt.month; a['area_code']=a.sub_icb_location_code.astype('category').cat.codes
a=a.sort_values(['area_code','date']); g=a.groupby('area_code')
a['lag7']=g.rate.shift(5); a['roll_prior']=g.rate.transform(lambda x: x.shift(5).rolling(20,min_periods=10).mean())
d=a.dropna(subset=['lag7','roll_prior'])
base=['area_code','dow','month','exp_rate','sd_share','f2f_share','lag7','roll_prior']
calf=['post_holiday','xmas_period','storm','heat_alert','england_match_day','england_next_day','school_holiday']
wx=['tmax','tmin','tmax_anom','rain','rain_hours','snow_any','gust','frost','rain_prev']
tr=d[d.date<'2026-01-01']; te=d[d.date>='2026-01-01']
res={}; wts=te.known
def ev(pr,mask=None):
    m=np.ones(len(te),bool) if mask is None else mask.values
    return round(np.average(np.abs(pr[m]-te.rate.values[m]),weights=wts.values[m])*100,4)
masks={'all':None,'unusual_heat':te.hot_anom==1,'frost':te.frost==1,'snow':te.snow_any==1,'heavy_rain':te.rain>=10}
for name,f in [('baseline',base),('+calendar',base+calf),('+calendar+weather',base+calf+wx)]:
    m=lgb.LGBMRegressor(n_estimators=600,learning_rate=0.03,num_leaves=31,min_child_samples=40,subsample=0.8,subsample_freq=1,colsample_bytree=0.9,random_state=0,verbose=-1)
    m.fit(tr[f],tr.rate,sample_weight=tr.known,categorical_feature=['area_code']); pr=m.predict(te[f])
    res[name]={k:ev(pr,v) for k,v in masks.items()}
    te=te.assign(**{'p_'+name:pr})
print(pd.DataFrame(res)); te['ae_b']=(te['p_baseline']-te.rate).abs(); te['ae_f']=(te['p_+calendar+weather']-te.rate).abs()
mon=te.groupby(te.date.dt.to_period('M')).apply(lambda x: pd.Series({'base':np.average(x.ae_b,weights=x.known)*100,'full':np.average(x.ae_f,weights=x.known)*100})).round(3); print(mon)
reg=te.groupby('region_ons_code').apply(lambda x: pd.Series({'base':np.average(x.ae_b,weights=x.known)*100,'full':np.average(x.ae_f,weights=x.known)*100,'rate':np.average(x.rate,weights=x.known)*100})).round(3); print(reg)
mon.to_csv('/home/claude/nhs/weather/monthly_mae.csv'); reg.to_csv('/home/claude/nhs/weather/region_mae.csv'); print({k:int(v.sum()) for k,v in masks.items() if v is not None})
json.dump(res,open('/home/claude/nhs/weather/prediction.json','w'),indent=1)
