import pandas as pd, numpy as np, holidays, json, statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
k=pd.read_parquet('chla/analysis.parquet'); k['day']=k.d.dt.normalize(); k['year']=k.d.dt.year
print('clinic days',k.day.nunique())
D=lambda s: pd.Timestamp(s)
hol=holidays.US(years=range(2017,2025),subdiv='CA')
closed=set(pd.Timestamp(h) for h in hol)
bd=pd.bdate_range('2017-12-01','2023-12-31'); open_days=[x for x in bd if x not in closed]
prev={b:a for a,b in zip(open_days[:-1],open_days[1:])}; nxt={a:b for a,b in zip(open_days[:-1],open_days[1:])}
f=pd.DataFrame({'day':sorted(k.day.unique())})
f['after_long_weekend']=f.day.map(lambda x: int(x in prev and (x-prev[x]).days>3))
f['before_long_weekend']=f.day.map(lambda x: int(x in nxt and (nxt[x]-x).days>3))
f['thanksgiving_week']=f.day.map(lambda x: int(x.month==11 and any(pd.Timestamp(h).month==11 and pd.Timestamp(h).day>=22 and 0<(pd.Timestamp(h)-x).days<=3 for h in hol if pd.Timestamp(h).year==x.year)))
f['xmas_newyear']=f.day.map(lambda x: int((x.month==12 and x.day>=20) or (x.month==1 and x.day<=6)))
f['day_after_halloween']=f.day.map(lambda x: int(x.month==11 and x.day==1))
dst=[D(s) for s in ['2018-03-12','2018-11-05','2019-03-11','2019-11-04','2022-03-14','2022-11-07','2023-03-13']]
f['dst_monday']=f.day.isin(dst).astype(int)
summer=lambda x: (x.month==6 and x.day>=12) or x.month==7 or (x.month==8 and x.day<=12)
spring={2018:('2018-03-26','2018-03-30'),2019:('2019-04-15','2019-04-19'),2022:('2022-04-11','2022-04-15'),2023:('2023-04-03','2023-04-07')}
f['summer_break']=f.day.map(lambda x:int(summer(x)))
f['spring_break']=f.day.map(lambda x:int(x.year in spring and D(spring[x.year][0])<=x<=D(spring[x.year][1])))
sb=[D(s) for s in ['2018-02-05','2019-02-04','2020-02-03','2022-02-14','2023-02-13']]
f['super_bowl_monday']=f.day.isin(sb).astype(int)
f['rams_super_bowl_week']=f.day.map(lambda x:int(D('2019-02-04')<=x<=D('2019-02-08') or D('2022-02-14')<=x<=D('2022-02-18'))) # Mon after SB LIII (loss) and LVI (win, parade Wed Feb 16)
dod=[('2018-10-04','2018-10-29'),('2019-10-03','2019-10-10'),('2022-10-11','2022-10-17')]
f['dodgers_postseason']=f.day.map(lambda x:int(any(D(a)<=x<=D(b) for a,b in dod)))
f['dodgers_world_series']=f.day.map(lambda x:int(D('2018-10-23')<=x<=D('2018-10-29')))
f['lakers_playoffs_2023']=f.day.map(lambda x:int(D('2023-04-17')<=x<=D('2023-05-23')))
f['usmnt_world_cup_weekday']=f.day.isin([D('2022-11-21'),D('2022-11-29')]).astype(int) # 11am PT kickoffs (Nov 25 = Black Friday, after Thanksgiving)
k=k.merge(f,on='day',how='left')
base='y ~ C(lead_bin) + C(age_bin) + C(CLINIC) + new + C(dow) + C(year) + C(month)'
kk=k[k.CLINIC.isin(['ARCADIA CARE CENTER','SANTA MONICA CLINIC','VALENCIA CARE CENTER','SOUTH BAY CARE CENTER'])].copy()
out=[]
for t in [c for c in f.columns if c!='day']:
    n=int(kk[t].sum()); nd=int(kk.loc[kk[t]==1,'day'].nunique())
    form=base if t not in ('summer_break','xmas_newyear') else base.replace(' + C(month)','')  # month absorbs seasonal windows
    try:
        m=smf.logit(form+' + '+t,data=kk).fit(disp=0,cov_type='cluster',cov_kwds={'groups':kk.day.rank(method='dense')})
        lo,hi=np.exp(m.conf_int().loc[t]); out.append(dict(signal=t,appts=n,days=nd,raw_rate=round(kk.loc[kk[t]==1,'y'].mean(),3),OR=round(float(np.exp(m.params[t])),2),lo=round(float(lo),2),hi=round(float(hi),2),p=float(m.pvalues[t])))
    except Exception as e: out.append(dict(signal=t,appts=n,days=nd,err=str(e)[:60]))
r=pd.DataFrame(out); ok=r.p.notna()
r.loc[ok,'p_holm']=multipletests(r.loc[ok,'p'],method='holm')[1]
r['p']=r.p.round(3); r['p_holm']=r.p_holm.round(3)
print('overall rate',round(kk.y.mean(),3)); print(r.to_string(index=False))
r.to_csv('chla/calendar_effects.csv',index=False)
