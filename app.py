"""Kept Health: no-show prediction and incentive planning for rural clinics (Streamlit app).
Rules: see DECISIONS.md. Demo clinic data is SYNTHETIC and labeled as such on every page."""
import json, urllib.request, datetime as dt
import numpy as np, pandas as pd, streamlit as st, holidays
from sklearn.metrics import roc_auc_score
from showup import synth, model, pricing, pilot, geo, upload, priors as P

st.set_page_config(page_title='Kept Health', page_icon='assets/kept_mark.svg', layout='wide')
st.logo('assets/kept_logo_dark.svg', size='large', icon_image='assets/kept_mark.svg')
TEAL, SAGE, NAVY, SLATE = '#177B84', '#6F9A80', '#0E2A47', '#8FA3B8'
st.html('<style>section[data-testid="stSidebar"] img[src^="data:image/svg"]{height:2.9rem !important;max-width:12.75rem !important}'
        'section[data-testid="stSidebar"] [data-testid="stSidebarHeader"]{height:auto;padding-top:1.5rem;margin-bottom:.5rem}</style>')

# ---------------------------------------------------------------- data + model (cached)
@st.cache_resource(show_spinner='Building the demo clinic and training the model…')
def build_demo(seed=7):
    a, ctx = synth.generate(seed=seed); a = model.prep(a)
    feats = model.CORE + model.LOCAL + model.SIG
    tr, te = a[a.day < '2025-07-01'], a[(a.day >= '2025-07-01') & (a.day < '2025-10-01')]
    layers = model.compare(tr, te)
    m_test = model.fit(tr, feats); te = te.assign(p=m_test.predict_proba(te[feats])[:, 1])
    mdl = model.fit(a[a.day < '2025-10-01'], feats)
    future = a[a.day >= '2025-10-01'].copy(); future['p_hat'] = mdl.predict_proba(future[feats])[:, 1]
    import statsmodels.formula.api as smf
    rec = smf.logit('noshow ~ np.log1p(lead) + h_rate + new + miles + trip_cost + medicaid + ' + ' + '.join(model.SIG), data=a).fit(disp=0)
    ci = np.exp(rec.conf_int()); est = np.exp(rec.params)
    local = {s: (est[s], ci.loc[s, 0], ci.loc[s, 1], int(ctx[s].sum())) for s in model.SIG}
    local['trip_cost'] = (est['trip_cost'], ci.loc['trip_cost', 0], ci.loc['trip_cost', 1], None)
    return dict(a=a, ctx=ctx, layers=layers, test=te, future=future, local=local)

D = build_demo()
if 'rules' not in st.session_state:
    st.session_state.rules = dict(pricing.RULES)
S = st.session_state.rules
days = sorted(D['future'].day.dt.date.unique())
if 'day' not in st.session_state:   # open on the first day with an outside signal, to show what they do
    sig = D['ctx'][(D['ctx'].day >= '2025-10-01') & (D['ctx'][['post_holiday', 'snow_day', 'xmas_period', 'unusual_heat']].sum(1) > 0)]
    st.session_state.day = sig.day.iloc[0].date() if len(sig) else days[0]

def synthetic_badge():
    st.caption(':orange-background[**Synthetic data**] Demo clinic: appointments are generated; patient zip code locations are real (U.S. Census).')

def pct(x): return f'{x * 100:.1f}%'
def band(p): return 'High' if p >= 0.25 else ('Medium' if p >= 0.12 else 'Low')

# ---------------------------------------------------------------- live connectors (fail safely, DECISIONS.md #19)
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_weather(lat, lon):
    url = (f'https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&daily=temperature_2m_max,temperature_2m_min,'
           'precipitation_sum,snowfall_sum&timezone=America%2FDenver&forecast_days=7')
    with urllib.request.urlopen(url, timeout=8) as r:
        d = json.load(r)['daily']
    df = pd.DataFrame(d).rename(columns={'time': 'Date', 'temperature_2m_max': 'High °C', 'temperature_2m_min': 'Low °C',
                                         'precipitation_sum': 'Rain mm', 'snowfall_sum': 'Snow cm'})
    df['Signal'] = np.where(df['Snow cm'] >= 2, 'Snow day', np.where(df['Rain mm'] >= 10, 'Heavy rain', ''))
    return df

@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fetch_gas(key):
    url = ('https://api.eia.gov/v2/petroleum/pri/gnd/data/?api_key=' + key + '&frequency=weekly&data[0]=value'
           '&facets[series][]=EMM_EPMR_PTE_R40_DPG&sort[0][column]=period&sort[0][direction]=desc&length=1')
    with urllib.request.urlopen(url, timeout=8) as r:
        row = json.load(r)['response']['data'][0]
    return float(row['value']), row['period']

def gas_price():
    try:
        key = st.secrets.get('EIA_API_KEY')
    except Exception:
        key = None
    if not key: return 3.30, None, 'missing'
    try:
        v, period = fetch_gas(key); return v, period, 'healthy'
    except Exception:
        return 3.30, None, 'stale'

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.selectbox('State', ['Colorado'], disabled=True)
    st.selectbox('Clinic', ['Valley Regional Clinic (demo) · Alamosa 81101'])
    st.session_state.day = st.selectbox('Appointments for', days, index=days.index(st.session_state.day),
                                        format_func=lambda d: d.strftime('%a %b %d, %Y'))
    st.caption('The list is built the evening before, so staff can call, offer help or book a backup.')
    if st.button('Reload demo clinic', use_container_width=True):
        st.cache_resource.clear(); st.rerun()
    st.divider()
    st.caption('Demo clinic data is synthetic. See the GitHub README for the real-data evidence.')

day = pd.Timestamp(st.session_state.day)
today = D['future'][D['future'].day == day].sort_values('hour')
ctx_today = D['ctx'][D['ctx'].day == day].iloc[0]
active = [n for s, n in [('post_holiday', 'First day after a long weekend'), ('xmas_period', 'Christmas period'),
                         ('snow_day', 'Snow'), ('unusual_heat', 'Unusually hot'), ('heavy_rain', 'Heavy rain')] if ctx_today[s] == 1]

# ---------------------------------------------------------------- pages
def page_appointments():
    st.title('Appointments')
    synthetic_badge()
    st.write(f"**{day:%A, %B %d, %Y}** · {'Outside signals today: ' + ', '.join(active) if active else 'No outside signals today'}")
    c = st.columns(4)
    c[0].metric('Appointments', len(today))
    c[1].metric('Expected no-shows', f'{today.p_hat.sum():.1f}')
    c[2].metric('High risk (25%+)', int((today.p_hat >= 0.25).sum()))
    c[3].metric('Average risk', pct(today.p_hat.mean()))
    f = st.segmented_control('Show', ['All', 'High', 'Medium', 'Low'], default='All')
    t = today.assign(Band=today.p_hat.map(band))
    if f and f != 'All': t = t[t.Band == f]
    view = pd.DataFrame({'Time': t.hour.map(lambda h: f'{h:02d}:00'), 'Patient': t.patient_id.map(lambda i: f'P-{i:05d}'),
                         'Age': t.age, 'Town': t.town, 'Miles': t.miles.round(0).astype(int), 'Insurance': t.payer,
                         'Booked days ahead': t.lead, 'Past missed / visits': t.h_noshow.astype(int).astype(str) + ' / ' + t.h_visits.astype(int).astype(str),
                         'Risk': t.p_hat, 'Band': t.Band})
    st.dataframe(view, hide_index=True, use_container_width=True, height=560,
                 column_config={'Risk': st.column_config.ProgressColumn('No-show risk', format='percent', min_value=0, max_value=0.6)})

def page_offers():
    st.title('Daily offer list')
    synthetic_badge()
    rng = np.random.default_rng(int(day.strftime('%Y%m%d')))
    pl = pricing.plan_day(today, today.p_hat.values, {}, rng, S)
    if pl.empty:
        st.info('No offer has positive expected value today with the current settings.'); return
    o = pl[pl.group == 'offer']
    c = st.columns(5)
    c[0].metric('Offers', len(o)); c[1].metric('Holdout (no offer)', int((pl.group == 'holdout').sum()))
    c[2].metric('Expected spend', f'${o.exp_cost.sum():,.0f}', help='Gas cards and rides are paid only if the patient comes.')
    c[3].metric('Expected visits saved', f'{o.exp_visits_saved.sum():.1f}')
    c[4].metric('Expected net', f'${o.exp_net.sum():,.0f}')
    names = {'reminder_call': 'Reminder call', 'gas_card': 'Gas card', 'ride': 'Ride'}
    offer_label = [('Reminder call (free)' if fc else names[o]) for o, fc in zip(pl.offer, pl.free_call)]
    view = pd.DataFrame({'Time': pl.hour.map(lambda h: f'{h:02d}:00'), 'Patient': pl.patient_id.map(lambda i: f'P-{i:05d}'), 'Town': pl.town,
                         'Miles': pl.miles.round(0).astype(int), 'Insurance': pl.payer, 'Risk': pl.risk, 'Offer': offer_label,
                         'Price': pl.price, 'Expected net': pl.exp_net,
                         'Group': pl.group.map({'offer': 'Offer', 'holdout': 'Holdout · no offer'})})
    st.dataframe(view, hide_index=True, use_container_width=True, height=min(520, 38 + 35 * len(view)),
                 column_config={'Risk': st.column_config.ProgressColumn('Risk', format='percent', min_value=0, max_value=0.6),
                                'Price': st.column_config.NumberColumn(format='$%.2f'), 'Expected net': st.column_config.NumberColumn(format='$%.2f')})
    st.download_button('Download list (CSV)', view.to_csv(index=False), f'offers_{day:%Y-%m-%d}.csv', 'text/csv')
    st.caption(f"The first {S['free_calls']} calls each day are free (time staff are already paid for); extra calls count as ${S['call_cost']:.0f} of staff time. "
               f"Gas cards are sized to each patient's round trip ({P.MPG:.0f} mpg × local gas price), capped at ${S['max_item']:.0f} per item and "
               f"${S['max_year']:.0f} per year. Medicare and Medicaid patients are offered rides or calls only. "
               f"A random {S['holdout'] * 100:.0f}% of chosen patients get no offer, so the real effect can be measured.")

def page_connections():
    st.title('Data connections')
    price, period, gstat = gas_price()
    try:
        wx = fetch_weather(geo.CLINIC['lat'], geo.CLINIC['lon']); wstat = 'healthy'
    except Exception:
        wx, wstat = None, 'stale'
    hol = holidays.US(years=[dt.date.today().year, dt.date.today().year + 1], subdiv='CO')
    nxt = sorted([(d, n) for d, n in hol.items() if d >= dt.date.today()])[:3]
    up = st.session_state.get('upload_status')
    sources = [
        ('Appointments (EMR export)', 'healthy', 'Demo clinic loaded (synthetic)' if not up else up, 'upload'),
        ('Weather forecast · Open-Meteo', wstat, 'Live 7-day forecast for Alamosa' if wstat == 'healthy' else 'Could not reach Open-Meteo; using last data', 'weather'),
        ('Gas prices · EIA Rocky Mountain', gstat, f'${price:.2f}/gal, week of {period}' if gstat == 'healthy' else
         ('Add EIA_API_KEY in Streamlit Secrets; using $3.30 placeholder' if gstat == 'missing' else 'EIA unreachable; using $3.30 placeholder'), 'gas'),
        ('Holidays · Colorado calendar', 'healthy', 'Next: ' + '; '.join(f'{n} ({d:%b %d})' for d, n in nxt), None),
        ('Patient zip code locations · Census 2026', 'healthy', f'{geo.ZCTA_COUNT:,} US zip codes (ZCTA internal points); distances are road-adjusted miles', None),
        ('School calendar (manual list)', 'healthy', 'Edit below', 'school'),
        ('Local events (manual list)', 'healthy', 'Edit below', 'events'),
        ('Illness waves · CDC wastewater', 'missing', 'Planned connector', None),
    ]
    ok = sum(s[1] == 'healthy' for s in sources)
    st.write(f'**{ok} of {len(sources)} sources healthy.** Each runs daily; if one fails, the model uses its fallback and keeps running.')
    chip = {'healthy': ':green-background[Healthy]', 'stale': ':orange-background[Needs attention]', 'missing': ':gray-background[Not connected]'}
    for name, stat, detail, key in sources:
        with st.container(border=True):
            c1, c2 = st.columns([3, 1])
            c1.markdown(f'**{name}**  \n{detail}'); c2.markdown(chip[stat])
            if key == 'upload':
                with st.expander('Upload your own appointment export'):
                    st.write('One row per appointment. Past rows need `noshow` = 0 or 1; leave it blank for upcoming appointments to score them.')
                    st.download_button('Download template', upload.TEMPLATE.to_csv(index=False), 'appointments_template.csv')
                    czip = st.text_input('Your clinic zip code', '81101', max_chars=5, help='Used to work out each patient\'s miles and gas cost.')
                    if czip and not geo.zip_point(czip): st.warning('Zip code not found in the Census file.')
                    fu = st.file_uploader('CSV file', type='csv')
                    if fu is not None:
                        df = pd.read_csv(fu); miss = upload.validate(df)
                        if miss:
                            st.error('Missing columns: ' + ', '.join(miss))
                        else:
                            try:
                                out, n = upload.score(df, price, czip)
                                st.session_state.upload_status = f'Your file: {n:,} past appointments used for training'
                                st.success(f'Trained on {n:,} past appointments. Scored {len(out):,} appointments.')
                                st.dataframe(out[['day', 'patient_id', 'town', 'lead', 'payer', 'p_hat']].rename(columns={'p_hat': 'risk'}).sort_values('risk', ascending=False).head(50), hide_index=True)
                            except Exception as e:
                                st.error(str(e))
            if key == 'weather' and wx is not None:
                with st.expander('Next 7 days'):
                    st.dataframe(wx, hide_index=True, use_container_width=True)
            if key == 'school':
                with st.expander('School breaks'):
                    st.session_state.school = st.data_editor(st.session_state.get('school', pd.DataFrame(
                        {'Break': ['Winter break (example)', 'Spring break (example)'], 'Start': ['2026-12-21', '2027-03-15'], 'End': ['2027-01-04', '2027-03-19']})),
                        num_rows='dynamic', use_container_width=True, key='school_ed')
            if key == 'events':
                with st.expander('Local events'):
                    st.session_state.events = st.data_editor(st.session_state.get('events', pd.DataFrame(
                        {'Event': ['County fair (example)'], 'Date': ['2027-07-24'], 'Note': ['Big local event']})),
                        num_rows='dynamic', use_container_width=True, key='events_ed')

def page_settings():
    st.title('Settings')
    st.write('These settings control the daily offer list and the results simulation.')
    with st.form('settings'):
        st.subheader('Incentives offered')
        c = st.columns(3)
        call = c[0].toggle('Reminder calls', 'reminder_call' in S['enabled']); gas = c[1].toggle('Gas cards', 'gas_card' in S['enabled'])
        ride = c[2].toggle('Rides', 'ride' in S['enabled'])
        c = st.columns(3)
        free_calls = c[0].number_input('Free calls per day (already-paid staff time)', 0, 200, int(S['free_calls']))
        call_cost = c[0].number_input('Cost per extra call ($)', 0.0, 20.0, float(S['call_cost']), 0.5)
        max_item = c[1].number_input('Max gas card ($, compliance cap 15)', 5.0, 15.0, float(S['max_item']), 1.0)
        rides_per_day = c[2].number_input('Rides available per day', 0, 50, int(S['rides_per_day']))
        c = st.columns(3)
        ride_base = c[0].number_input('Ride base fare ($)', 0.0, 100.0, float(S['ride_base']), 1.0)
        ride_mile = c[1].number_input('Ride cost per mile ($)', 0.0, 5.0, float(S['ride_cost_per_mile']), 0.1)
        max_year = c[2].number_input('Max per patient per year ($, compliance cap 75)', 15.0, 75.0, float(S['max_year']), 5.0)
        st.subheader('Budget and value')
        c = st.columns(3)
        budget = c[0].number_input('Daily incentive budget ($)', 0.0, 5000.0, float(S['daily_budget']), 25.0)
        value = c[1].number_input('Value of a kept visit ($)', 50.0, 1000.0, float(S['visit_value']), 5.0)
        hold = c[2].slider('Holdout share (no offer, for measurement)', 0.05, 0.5, float(S['holdout']), 0.05)
        if st.form_submit_button('Save settings', type='primary'):
            en = tuple(n for n, on in [('reminder_call', call), ('gas_card', gas), ('ride', ride)] if on)
            S.update(enabled=en, free_calls=free_calls, call_cost=call_cost, max_item=max_item, rides_per_day=rides_per_day, ride_base=ride_base,
                     ride_cost_per_mile=ride_mile, max_year=max_year, daily_budget=budget, visit_value=value, holdout=hold)
            st.success('Saved. The offer list and results now use these settings.')
    st.subheader('Compliance rules (always on)')
    st.markdown('- Medicare and Medicaid patients: rides or reminder calls only, no gas cards or cash equivalents\n'
                '- Gas cards capped at $15 per item and $75 per patient per year\n- Rides only within 75 miles, for established patients\n'
                '- Risk scores are used to offer help, never to reduce or delay care')

@st.cache_data(show_spinner='Running the 3-month pilot simulation…')
def run_pilot(settings_json):
    s = json.loads(settings_json); s['enabled'] = tuple(s['enabled'])
    out = pilot.run(D['future'], s)
    return out

def page_results():
    st.title('Results')
    synthetic_badge()
    st.write('Three-month pilot, Oct – Dec 2025, using the current settings. Offers were sent each day; a random holdout got none.')
    out = run_pilot(json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in S.items() if k != 'uplift'}))
    if out is None:
        st.info('No offers were made with these settings.'); return
    r, pl = out
    lo, hi = r['measured_lo'], r['measured_hi']
    verdict = 'Working' if lo > 0 else ('Not working' if hi < 0 else 'Too early')
    c = st.columns(4)
    c[0].metric('Offers made', f"{r['offers']:,}", help=f"Holdout: {r['holdout']:,} patients")
    c[1].metric('Incentive spend', f"${r['spend']:,.0f}")
    c[2].metric('Measured visits saved', f"{r['measured_saved']:.0f}", help=f'90% range {lo:.0f} to {hi:.0f}')
    c[3].metric('Verdict', verdict)
    c = st.columns(2)
    c[0].metric('No-show rate, offered', pct(r['offered_rate'])); c[1].metric('No-show rate, holdout', pct(r['holdout_rate']))
    pl = pl.assign(week=pl.day.dt.to_period('W').dt.start_time)
    wk = pl.groupby(['week', 'group']).outcome.mean().unstack().rename(columns={'offer': 'Offered', 'holdout': 'Holdout'})[['Offered', 'Holdout']]
    st.subheader('No-show rate by week')
    st.line_chart(wk, color=[TEAL, SLATE], y_label='No-show rate')
    if verdict == 'Too early':
        st.warning(f'The measured effect ranges from {lo:.0f} to {hi:.0f} visits, so one clinic over three months cannot tell yet. '
                   'Detecting it reliably takes about 4,400 offers: roughly a year at one clinic, or a few months pooled across 5–6 similar clinics.')
    with st.expander('Simulation check (only possible with synthetic data)'):
        st.write(f"Because this clinic is simulated, we know the truth: incentives actually saved **{r['true_saved']} visits**, "
                 f"for a net of **${r['true_net']:,.0f}** after spend. The engine expected {r['expected_saved']:.0f}. "
                 'With real clinics, only the holdout measurement exists, which is why the product pools clinics.')
        st.write('Offer mix: ' + ', '.join(f'{k.replace("_", " ")}: {v}' for k, v in r['mix'].items()) + f" (of which {r['free_calls']} free calls)")

def page_model():
    st.title('Model performance')
    synthetic_badge()
    L = D['layers']; full = L['+ calendar & weather signals']; base = L['baseline: lead time only (logistic)']
    te = D['test']
    c = st.columns(4)
    c[0].metric('Status', 'Healthy', help='Retrained weekly; last accuracy check passed')
    c[1].metric('Ranking accuracy (AUC)', f"{full['auc']:.2f}", f"{full['auc'] - base['auc']:+.2f} vs lead time alone")
    c[2].metric('Riskiest 10% missed', pct(full['top10_rate']), help=f"{full['top10_rate'] / full['base_rate']:.1f}× the clinic average")
    c[2].caption(f"{full['top10_rate'] / full['base_rate']:.1f}× the clinic average of {pct(full['base_rate'])}")
    c[3].metric('Outside signals', '3 on'); c[3].caption('2 watching · 1 off for this clinic')
    st.success(f"When the model flags its riskiest 10% of visits, about {full['top10_rate'] * 100:.0f} in 100 don't show, versus "
               f"{full['base_rate'] * 100:.0f} in 100 overall. Patient attendance history does most of the work; outside signals matter on the days they happen.")
    st.subheader('What each layer of data adds')
    names = {'baseline: lead time only (logistic)': 'Booking lead time only (baseline)', '+ patient history': '+ patient attendance history',
             '+ distance, trip cost, payer': '+ distance, trip cost, insurance', '+ calendar & weather signals': '+ calendar & weather signals'}
    st.dataframe(pd.DataFrame([{'Model': names[k], 'Accuracy (AUC)': v['auc'], 'Riskiest 10% missed': v['top10_rate'], 'Share of no-shows caught': v['top10_capture']} for k, v in L.items()]),
                 hide_index=True, use_container_width=True,
                 column_config={'Riskiest 10% missed': st.column_config.ProgressColumn(format='percent', min_value=0, max_value=0.4),
                                'Share of no-shows caught': st.column_config.NumberColumn(format='percent')})
    st.subheader('Outside signals for your clinic')
    st.caption('Change in the odds of a missed visit. Each signal starts from a shared estimate and moves toward your own data as it builds up.')
    meta = {'snow_day': ('Snow day', 'Assumption: rural roads', 'On', 'Confirmed by your own data.'),
            'post_holiday': ('First day after a long weekend', 'NHS England, re-tested 2026', 'On', 'Too few local days to judge; uses the shared estimate for now.'),
            'xmas_period': ('Christmas period', 'NHS England', 'On', 'Local data agrees in direction.'),
            'trip_cost': ('Gas cost of the trip (per $1)', 'Assumption, to be learned', 'Watching', 'Not yet certain. Always used to price gas offers.'),
            'unusual_heat': ('Unusually hot day', 'NHS England, re-tested 2026', 'Watching', 'Paused until local data settles.'),
            'heavy_rain': ('Heavy rain', 'Brazil public clinics', 'Off', 'Rare here, no clear effect.')}
    start = {'snow_day': P.SIGNALS['snow_day'][0], 'post_holiday': P.SIGNALS['post_holiday'][0], 'xmas_period': P.SIGNALS['xmas_period'][0],
             'trip_cost': P.TRIP_COST_OR_PER_DOLLAR, 'unusual_heat': P.SIGNALS['unusual_heat'][0], 'heavy_rain': 0.88}
    rows = []
    for k, (n, src, stat, why) in meta.items():
        e, lo, hi, nd = D['local'][k]
        f = lambda x: f'{(x - 1) * 100:+.1f}%' if abs(x - 1) < 0.1 else f'{(x - 1) * 100:+.0f}%'
        rows.append({'Signal': n, 'Starting estimate': f(start[k]), 'Source': src, 'Your clinic so far': f(e),
                     'Range': f'{f(lo)} to {f(hi)}' + (f' · {nd} days' if nd else ''), 'Status': stat, 'What it means': why})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                 column_config={'What it means': st.column_config.TextColumn(width='large')})
    with st.expander('Technical details: calibration and fairness'):
        c1, c2 = st.columns(2)
        dec = pd.qcut(te.p, 10, labels=False)
        cal = te.groupby(dec).agg(Predicted=('p', 'mean'), Actual=('noshow', 'mean')); cal.index = [f'G{i + 1}' for i in cal.index]
        c1.markdown('**Calibration: does 30% mean 30%?**'); c1.bar_chart(cal, color=[SAGE, NAVY], stack=False)
        thr = te.p.quantile(0.9); te2 = te.assign(flag=te.p >= thr,
                                                  Age=pd.cut(te.age, [0, 17, 64, 200], labels=['Under 18', '18–64', '65+']),
                                                  Distance=pd.cut(te.miles, [-1, 10, 40, 999], labels=['Under 10 mi', '10–40 mi', '40+ mi']))
        rows = []
        for g in ['payer', 'Age', 'Distance']:
            for k, d in te2.groupby(g, observed=True):
                rows.append({'Group': str(k), 'AUC': round(roc_auc_score(d.noshow, d.p), 2) if d.noshow.nunique() > 1 else None,
                             'Actual miss rate': pct(d.noshow.mean()), 'In riskiest 10%': pct(d.flag.mean())})
        c2.markdown('**Fairness check**'); c2.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        c2.caption('Race and ethnicity are not model inputs. Patients far away are flagged more because distance is a real barrier; they are offered rides or gas help, never fewer slots.')
        st.caption('Starting estimates come from public evidence: NHS England (890M GP appointments, 2024–2026), Children\'s Hospital Los Angeles '
                   '(10.5K US visits, CC BY 4.0) and Brazil public clinics (110K visits). Full evidence is in the project README.')

pg = st.navigation([st.Page(page_appointments, title='Appointments', icon=':material/calendar_month:', default=True),
                    st.Page(page_offers, title='Daily offer list', icon=':material/volunteer_activism:'),
                    st.Page(page_connections, title='Data connections', icon=':material/hub:'),
                    st.Page(page_settings, title='Settings', icon=':material/tune:'),
                    st.Page(page_results, title='Results', icon=':material/monitoring:'),
                    st.Page(page_model, title='Model performance', icon=':material/insights:')])
pg.run()
