"""Model assumptions. Every number says where it came from.
observed = measured in real data in this project; literature = published studies; assumption = placeholder to be learned per clinic."""
# Odds multipliers by days booked ahead. Observed: CHLA (US pediatric specialty), same shape in NHS England and Brazil.
LEAD_BINS  = [0, 1, 8, 15, 31, 61, 91]           # lower edges in days
LEAD_RATE  = [0.008, 0.036, 0.058, 0.080, 0.121, 0.161, 0.136]   # observed CHLA no-show rate per bin
SIGNALS = {  # odds multiplier, source, status
    'post_holiday':  (1.12, 'observed NHS England, replicated 2026', 'on'),
    'xmas_period':   (1.04, 'observed NHS England; CHLA +40% (n.s.)', 'on'),
    'unusual_heat':  (1.025,'observed NHS England, replicated 2026', 'on'),
    'snow_day':      (1.15, 'assumption (NHS frost +2.6%, rural roads worse)', 'watch'),
    'heavy_rain':    (0.95, 'observed Brazil OR 0.88; CHLA n.s.', 'off'),
}
PATIENT_SD = 1.0          # spread of patient-level risk (logit). Tuned so history-based AUC ~0.69 as in CHLA.
NEW_PATIENT_OR = 1.25     # assumption; CHLA/Brazil new vs returning direction
DIST_OR_PER_10MI = 1.08   # assumption: literature reports more no-shows with distance; to be learned per clinic
TRIP_COST_OR_PER_DOLLAR = 1.03  # assumption (the gas-price hypothesis). Not proven in any data we have.
INCENTIVE_UPLIFT = {'gas_card': 0.30, 'ride': 0.35, 'reminder_call': 0.10}  # assumption: share of would-be no-shows rescued; literature range ~10-40%
MPG = 25.0
