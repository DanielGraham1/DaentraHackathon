import pandas as pd, numpy as np, json, statsmodels.formula.api as smf
t=open('/home/claude/nhs/weather/raw.txt').read(); d=json.loads(t[t.find('['):t.rfind(']')+1])
codes=['E40000003','E40000005','E40000006','E40000011','E40000013','E40000014','E40000012']
names=['London','South East','South West','Midlands','East of England','North West','North East & Yorks']
W=[]
for c,nm,x in zip(codes,names,d):
    w=pd.DataFrame(x['daily']); w['region_ons_code']=c; w['region']=nm; W.append(w)
w=pd.concat(W); w['date']=pd.to_datetime(w.time); w=w.drop(columns='time')
w=w.rename(columns={'temperature_2m_max':'tmax','temperature_2m_min':'tmin','precipitation_sum':'rain','precipitation_hours':'rain_hours','snowfall_sum':'snow','wind_gusts_10m_max':'gust'})
w=w.sort_values(['region','date'])
w['doy']=w.date.dt.dayofyear
# anomaly vs the region's own typical temperature for that time of year (31-day window across all years in data)
clim=[]
for r,g in w.groupby('region'):
    s=g.set_index('doy').tmax.groupby(level=0).mean().reindex(range(1,367)).interpolate()
    s=pd.concat([s.iloc[-15:],s,s.iloc[:15]]).rolling(31,center=True).mean().iloc[15:-15]
    clim.append(pd.DataFrame({'region':r,'doy':range(1,367),'tmax_norm':s.values}))
w=w.merge(pd.concat(clim),on=['region','doy'])
w['tmax_anom']=w.tmax-w.tmax_norm
w['rain_prev']=w.groupby('region').rain.shift(1); w['snow_prev']=w.groupby('region').snow.shift(1)
w['hot28']=(w.tmax>=28).astype(int); w['hot_anom']=(w.tmax_anom>=6).astype(int)
w['heavy_rain']=(w.rain>=10).astype(int); w['snow_any']=((w.snow>0.5)|(w.snow_prev>0.5)).astype(int)
w['gale']=(w.gust>=70).astype(int); w['frost']=(w.tmin<=0).astype(int)
w.to_csv('/home/claude/nhs/weather/region_daily.csv',index=False)
print(w.groupby('region')[['hot28','hot_anom','heavy_rain','snow_any','gale','frost']].sum())
# ---- region-day panel ----
p=pd.read_parquet('/home/claude/nhs/cells.parquet'); p['known']=p.attended+p.dna
cell=p.groupby(['time_between_book_and_appt','appt_mode'])[['dna','known']].sum(); cell['r']=cell.dna/cell.known
p=p.join(cell.r,on=['time_between_book_and_appt','appt_mode']); p['exp']=p.r*p.known
rd=p.groupby(['region_ons_code','date'])[['dna','exp','known']].sum().reset_index()
s=pd.read_csv('/home/claude/nhs/out/shock_calendar.csv',parse_dates=['date'])
rd=rd.merge(s,on='date').merge(w,on=['region_ons_code','date'])
rd=rd[(rd.date.dt.dayofweek<5)&(rd.bank_holiday==0)&(rd.it_outage==0)&(rd.known>50000)].copy()
rd['lratio']=np.log(rd.dna/rd.exp); rd['dow']=rd.date.dt.dayofweek; rd['ym']=rd.date.dt.to_period('M').astype(str)
rd.to_csv('/home/claude/nhs/weather/region_day_panel.csv',index=False)
cal='post_holiday + xmas_period + england_match_day + england_next_day + school_holiday'
def fit(data,terms,label):
    f=f'lratio ~ C(region) + C(region):C(ym) + C(dow) + {cal} + '+' + '.join(terms)
    m=smf.wls(f,data=data,weights=data.known).fit(cov_type='cluster',cov_kwds={'groups':data.date.dt.dayofyear+1000*data.date.dt.year})
    ci=m.conf_int(); rows={}
    for k in terms:
        rows[k]=f"{(np.exp(m.params[k])-1)*100:+.2f}% [{(np.exp(ci.loc[k,0])-1)*100:+.2f}, {(np.exp(ci.loc[k,1])-1)*100:+.2f}] p={m.pvalues[k]:.3f}"
    return pd.Series(rows,name=label)
specs={
 'A. alert dates only':['heat_alert','storm'],
 'B. actual weather (levels)':['tmax','rain_hours','snow_any','gust'],
 'C. actual weather (flags)':['hot28','hot_anom','heavy_rain','snow_any','gale','frost'],
}
out={}
for lab,terms in specs.items():
    r=fit(rd,terms,lab); print('\n',lab); print(r.to_string()); out[lab]=r.to_dict()
# replication of flag model
for lab,sub in [('2024-25',rd[rd.date<'2026-01-01']),('2026',rd[rd.date>='2026-01-01'])]:
    terms=[k for k in ['hot28','hot_anom','heavy_rain','snow_any','gale'] if sub[k].sum()>=3]
    r=fit(sub,terms,'flags '+lab); print('\n flags',lab); print(r.to_string()); out['flags '+lab]=r.to_dict()
print('\nflag day counts (region-days):',rd[['hot28','hot_anom','heavy_rain','snow_any','gale','frost','heat_alert']].sum().to_dict())
json.dump(out,open('/home/claude/nhs/weather/effects.json','w'),indent=1)
