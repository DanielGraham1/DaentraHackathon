import pandas as pd, glob, sys
out=[]
for f in sorted(glob.glob('/home/claude/nhs/raw/*.csv')):
    df=pd.read_csv(f,usecols=['SUB_ICB_LOCATION_CODE','SUB_ICB_LOCATION_NAME','ICB_ONS_CODE','REGION_ONS_CODE','Appointment_Date','APPT_STATUS','APPT_MODE','TIME_BETWEEN_BOOK_AND_APPT','COUNT_OF_APPOINTMENTS'])
    g=df.groupby(['SUB_ICB_LOCATION_CODE','SUB_ICB_LOCATION_NAME','ICB_ONS_CODE','REGION_ONS_CODE','Appointment_Date','TIME_BETWEEN_BOOK_AND_APPT','APPT_MODE','APPT_STATUS']).COUNT_OF_APPOINTMENTS.sum().unstack('APPT_STATUS',fill_value=0).reset_index()
    out.append(g); print(f.split('/')[-1],len(df),len(g),flush=True)
p=pd.concat(out)
for c in ['Attended','DNA','Unknown']:
    if c not in p: p[c]=0
p['date']=pd.to_datetime(p.Appointment_Date,format='%d%b%Y'); p=p.drop(columns='Appointment_Date')
p.columns=[c.lower() for c in p.columns]
p.to_parquet('/home/claude/nhs/cells.parquet',index=False)
print(p.shape, p.date.min(), p.date.max(), p.sub_icb_location_code.nunique())
