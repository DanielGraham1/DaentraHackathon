import pandas as pd, numpy as np, holidays
p=pd.read_parquet('/home/claude/nhs/cells.parquet')
p['known']=p.attended+p.dna
# national rate per lead x mode cell (whole period) for standardization
cell=p.groupby(['time_between_book_and_appt','appt_mode'])[['dna','known']].sum(); cell['r']=cell.dna/cell.known
p=p.join(cell.r,on=['time_between_book_and_appt','appt_mode']); p['exp']=p.r*p.known
d=p.groupby('date')[['dna','known','exp']].sum()
d['rate']=d.dna/d.known; d['ratio']=d.dna/d.exp
d['dow']=d.index.dayofweek
uk=holidays.UK(subdiv='ENG',years=[2024,2025])
d['bh']=[x in uk for x in d.index.date]
w=d[(d.dow<5)&(~d.bh)&(d.known>500000)].copy()
print('weekday days',len(w),'mean rate',round(w.rate.mean(),4),'sd ratio',round(w.ratio.std(),4))
# remove DOW and month effects for anomaly
w['m']=w.index.to_period('M')
w['adj']=w.ratio/w.groupby('dow').ratio.transform('mean')
w['z']=(w.adj-w.adj.rolling(21,center=True,min_periods=10).median())/w.adj.std()
print(w.sort_values('z',ascending=False).head(25)[['rate','ratio','z']].round(3).to_string())
print(w.sort_values('z').head(10)[['rate','ratio','z']].round(3).to_string())
print(w.groupby('dow').ratio.mean().round(3))
w.to_csv('/home/claude/nhs/national_daily.csv')
