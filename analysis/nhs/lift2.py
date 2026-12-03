import pandas as pd, numpy as np, statsmodels.formula.api as smf, json
te=pd.read_csv('/home/claude/nhs/out/test_predictions.csv',parse_dates=['date'])
p=pd.read_parquet('/home/claude/nhs/cells.parquet'); p['known']=p.attended+p.dna
cell=p.groupby(['time_between_book_and_appt','appt_mode'])[['dna','known']].sum(); cell['r']=cell.dna/cell.known
p=p.join(cell.r,on=['time_between_book_and_appt','appt_mode']); p['exp']=p.r*p.known
s=pd.read_csv('/home/claude/nhs/out/shock_calendar.csv',parse_dates=['date']).set_index('date')
n=p.groupby('date')[['dna','exp','known']].sum().join(s)
n=n[(n.index.dayofweek<5)&(n.bank_holiday==0)&(n.it_outage==0)&(n.known>500000)]
n['lratio']=np.log(n.dna/n.exp); n['dow']=n.index.dayofweek; n['ym']=n.index.to_period('M').astype(str)
shock=['post_holiday','xmas_period','storm','heat_alert','england_match_day','england_next_day','school_holiday']
trn=n[n.index<'2026-01-01']
use=[k for k in shock if trn[k].sum()>0]
m=smf.wls('lratio ~ C(dow) + C(ym) + '+' + '.join(use),data=trn,weights=trn.known).fit()
mult=np.exp(sum(m.params[k]*te[k] for k in use))
te['pred_adj']=te.pred_baseline*mult
out={}
for name,col in [('baseline','pred_baseline'),('lgbm_signals','pred_with_signals'),('baseline_x_shock_multipliers','pred_adj')]:
    w=te.known; sh=te[use].sum(axis=1)>0
    out[name]={'mae_all':round(np.average(np.abs(te[col]-te.rate),weights=w)*100,4),'mae_shock_days':round(np.average(np.abs(te[col][sh]-te.rate[sh]),weights=w[sh])*100,4)}
    for k in use:
        mk=te[k]==1
        if mk.sum(): out[name]['mae_'+k]=round(np.average(np.abs(te[col][mk]-te.rate[mk]),weights=w[mk])*100,4)
print(pd.DataFrame(out))
print('train-period multipliers',{k:round((np.exp(m.params[k])-1)*100,1) for k in use})
json.dump(out,open('/home/claude/nhs/out/lift_compare.json','w'),indent=1)
