import pandas as pd, numpy as np, statsmodels.formula.api as smf, json
p=pd.read_parquet('/home/claude/nhs/cells.parquet'); p['known']=p.attended+p.dna
cell=p.groupby(['time_between_book_and_appt','appt_mode'])[['dna','known']].sum(); cell['r']=cell.dna/cell.known
p=p.join(cell.r,on=['time_between_book_and_appt','appt_mode']); p['exp']=p.r*p.known
s=pd.read_csv('/home/claude/nhs/out/shock_calendar.csv',parse_dates=['date']).set_index('date')
n=p.groupby('date')[['dna','exp','known']].sum().join(s)
n=n[(n.index.dayofweek<5)&(n.bank_holiday==0)&(n.it_outage==0)&(n.known>500000)]
n['lratio']=np.log(n.dna/n.exp); n['dow']=n.index.dayofweek; n['ym']=n.index.to_period('M').astype(str)
shock=['post_holiday','xmas_period','storm','heat_alert','england_match_day','england_next_day','school_holiday']
out={}
for lab,sub in [('2024-25 (learned)',n[n.index<'2026-01-01']),('2026 (new data)',n[n.index>='2026-01-01'])]:
    use=[k for k in shock if sub[k].sum()>0]
    m=smf.wls('lratio ~ C(dow) + C(ym) + '+' + '.join(use),data=sub,weights=sub.known).fit(cov_type='HC1')
    ci=m.conf_int()
    out[lab]={k:f"{(np.exp(m.params[k])-1)*100:+.1f}% [{(np.exp(ci.loc[k,0])-1)*100:+.1f}, {(np.exp(ci.loc[k,1])-1)*100:+.1f}] n={int(sub[k].sum())}" for k in use}
print(pd.DataFrame(out).to_string())
json.dump(out,open('/home/claude/nhs/out/replication.json','w'),indent=1)
