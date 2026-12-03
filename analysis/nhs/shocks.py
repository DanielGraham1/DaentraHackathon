import pandas as pd, holidays
D=lambda a,b=None: list(pd.date_range(a,b or a))
uk=holidays.UK(subdiv='ENG',years=[2024,2025,2026])
bh=[pd.Timestamp(d) for d in uk]
days=pd.date_range('2024-05-01','2026-10-31')
s=pd.DataFrame(index=days)
s['bank_holiday']=s.index.isin(bh)
# first working day after a bank-holiday weekend/day
wd=[d for d in days if d.dayofweek<5 and d not in bh]
prev={wd[i]:wd[i-1] for i in range(1,len(wd))}
s['post_holiday']=[ (d in prev and (d-prev[d]).days>3) for d in days]
s['xmas_period']=s.index.isin(D('2024-12-20','2025-01-03')+D('2025-12-19','2026-01-02'))
storms={'Ashley':D('2024-10-21'),'Bert':D('2024-11-22','2024-11-25'),'Conall':D('2024-11-27'),'Darragh':D('2024-12-06','2024-12-07'),
        'Eowyn':D('2025-01-24'),'Floris':D('2025-08-04','2025-08-05'),'Amy':D('2025-10-03','2025-10-04'),'Benjamin':D('2025-10-22','2025-10-23'),
        'Claudia':D('2025-11-14'),'Bram':D('2025-12-08','2025-12-10'),'Goretti':D('2026-01-08','2026-01-09'),'Ingrid':D('2026-01-23','2026-01-24'),'Chandra':D('2026-01-26','2026-01-27'),'Dave':D('2026-04-04','2026-04-05')}
s['storm']=s.index.isin([d for v in storms.values() for d in v])
heat=D('2025-06-19','2025-06-22')+D('2025-06-27','2025-07-02')+D('2025-07-09','2025-07-15')+D('2025-08-11','2025-08-14')+D('2026-05-22','2026-05-27')+D('2026-06-22','2026-06-29')+D('2026-07-09','2026-07-15')+D('2026-07-28','2026-07-30')+D('2026-08-03','2026-08-05')+D('2026-08-11','2026-08-14')
s['heat_alert']=s.index.isin(heat)
s['england_match_day']=s.index.isin(pd.to_datetime(['2024-06-20','2024-06-25','2024-07-10','2026-06-17','2026-06-23','2026-07-01','2026-07-15']))
s['england_next_day']=s.index.isin(pd.to_datetime(['2024-06-21','2024-06-26','2024-07-11','2024-07-15','2026-06-18','2026-06-24','2026-07-02','2026-07-06','2026-07-16']))
school=D('2024-05-27','2024-05-31')+D('2024-07-24','2024-09-03')+D('2024-10-28','2024-11-01')+D('2024-12-23','2025-01-03')+D('2025-02-17','2025-02-21')+D('2025-04-07','2025-04-21')+D('2025-05-26','2025-05-30')+D('2025-07-23','2025-09-02')+D('2025-10-27','2025-10-31')+D('2025-12-22','2026-01-02')+D('2026-02-16','2026-02-20')+D('2026-04-03','2026-04-17')+D('2026-05-25','2026-05-29')+D('2026-07-22','2026-09-02')+D('2026-10-26','2026-10-30')
s['school_holiday']=s.index.isin(school)
s['it_outage']=s.index.isin(pd.to_datetime(['2024-07-19']))
s.index.name='date'; s.astype(int).to_csv('/home/claude/nhs/out/shock_calendar.csv')
print(s.sum())
