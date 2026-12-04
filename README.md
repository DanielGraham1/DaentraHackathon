# Kept Health: no-show prediction and incentives for rural clinics

**Live app:** https://kept-health.streamlit.app · **Loom walkthrough:** https://www.loom.com/share/f8fe6f3cb19548d581dfb0a982bdbfe5

Daentra Hackathon 2026 submission.

Kept Health predicts which appointments are likely to be missed and recommends the cheapest way to recover each visit: a reminder call, a gas card sized to the patient's real trip, or a ride, within each clinic's budget and compliance rules.

**The idea:** internal records (EMR) tell you *who* is likely to miss. Outside data (holidays, weather, gas prices, local events) tells you *when*. Each clinic starts from a shared base model and keeps only the outside signals its own data supports.

## What's in this repo

| Folder | What it is |
|---|---|
| `showup/` | The engine: model assumptions with sources (`priors.py`), clinic locations (`geo.py`), synthetic clinic generator (`synth.py`), prediction model (`model.py`), incentive pricing (`pricing.py`) |
| `run_demo.py` | End to end: synthetic Colorado clinic → train → test on unseen months → 3-month incentive pilot with randomized holdout |
| `analysis/` | Research scripts for the three real datasets, plus `analysis/models/nn_compare.py` (baseline vs LightGBM vs neural network) |
| `results/` | Aggregated results only (no patient-level data) |

Run it:
```
pip install -r requirements.txt
streamlit run app.py      # the clinic app (6 pages)
python run_demo.py        # the end-to-end demo in the terminal
```
`analysis/models/nn_compare.py` also needs `torch` (not required for the app).

## The app
| Page | What it shows |
|---|---|
| Appointments | Tomorrow's visits with no-show risk, and any outside signals for that day |
| Daily offer list | Who gets a reminder call, gas card or ride, at what price, with a randomized holdout |
| Data connections | Status of each data source (weather, gas prices, holidays, EMR upload, manual lists) with safe fallbacks |
| Settings | Incentives offered, prices, budget, ride capacity, holdout share; compliance caps enforced |
| Results | 3-month pilot: offered vs holdout no-show rates and whether the effect is measurable yet |
| Model performance | Accuracy vs baseline, each outside signal's status for the clinic, calibration and fairness |

Optional: add `EIA_API_KEY` in Streamlit Secrets for live Rocky Mountain gas prices.

## Reproducing the analysis
Raw data is not in this repo (see DECISIONS.md). To rerun `analysis/`:
1. NHS: download the monthly *Appointments in General Practice* sub-ICB CSVs (May 2024 – Oct 2026) and run `analysis/nhs/build_panel.py`.
2. CHLA: download the Mendeley dataset above and run `analysis/chla/chla.py`.
3. Brazil: download the Kaggle CSV and run `analysis/brazil/brazil.py`.
4. Weather: Open-Meteo archive API for the points listed in each weather script.

Scripts were written for a single workspace, so edit the file paths at the top of each one.

## How we worked
Product and compliance rules live in [DECISIONS.md](DECISIONS.md). Every change went through a pull request reviewed by Prelint against those rules.

## Data (labeled as the rubric requires)

| Dataset | Label | Size | Used for |
|---|---|---|---|
| [NHS England, Appointments in General Practice](https://digital.nhs.uk/data-and-information/publications/statistical/appointments-in-general-practice), May 2024 – Oct 2026 | Observed | 890M appointments, 106 areas | Effects of holidays, heat, frost and match days; tested on 2026 data the model never saw |
| Children's Hospital Los Angeles specialty clinics (Brahma & Dosher 2025, Mendeley Data, [doi:10.17632/mcwpryrs4k.1](https://doi.org/10.17632/mcwpryrs4k.1), CC BY 4.0) | Observed | 10.5K visits | US check: lead time, patient history, holiday/weather/sports tests |
| [Brazil medical appointment no-shows](https://www.kaggle.com/datasets/joniarroba/noshowappointments) (Vitória, 2016) | Observed | 110K appointments | Patient-level model, rain effect, fairness check |
| Open-Meteo historical weather | Observed | daily | Weather joins for all three |
| [U.S. Census Bureau 2026 Gazetteer, ZIP Code Tabulation Areas](https://www.census.gov/geographies/reference-files/time-series/geo/gazetteer-files.html) | Observed | 33,791 zip codes | Patient distance and gas cost from zip code (no home addresses) |
| Valley Regional Clinic (San Luis Valley, CO) | **Synthetic** | 22.5K visits | Product demo; patient zip code locations real (Census) |

The raw CHLA file is not included because it contains record numbers and exact dates. Download it from the source above.

## Key results

**Real data (observed)**
- **Booking lead time** predicts no-shows in all three countries (CHLA: 0.8% same-day → 16% at 61–90 days).
- **Patient history** is the strongest signal. History is built from earlier visits only.
- **Leakage caught:** CHLA's lifetime-total columns give a fake AUC of 0.99.
- **Outside signals help on specific days.** NHS England, tested on Jan–Oct 2026 (never seen in training), daily forecast error in percentage points:

| Model | All days | Day after long weekend | Morning after England match | Unusually hot |
|---|---|---|---|---|
| Naive: last 4 weeks | 0.278 | 0.435 | 0.320 | 0.344 |
| LightGBM, internal only | 0.280 | 0.351 | 0.333 | 0.321 |
| LightGBM + outside signals | **0.272** | 0.291 | 0.283 | 0.278 |
| Neural net + outside signals | 0.289 | 0.289 | 0.295 | 0.285 |
| Average of both | 0.275 | **0.277** | **0.283** | **0.276** |

- **Patient level, CHLA 2023 test (1,648 visits):** baseline (lead time) AUC 0.67, LightGBM 0.68, neural net 0.66. LightGBM's riskiest 10% missed 23% of visits vs 16% for the baseline.
- **Not every signal travels:** in Los Angeles, weather and holidays showed no effect, and adding weather made the model worse. Signals must be validated per clinic, so each clinic gets its own on/watching/off status.

**Synthetic demo clinic (45 visits/day, 10.6% no-show)**
- AUC 0.64 (lead time only) → 0.72 with history, distance, trip cost and insurance.
- Across 20 synthetic clinics the model recovers the effects we planted; any single small clinic's estimate is noisy, which is why the product pools similar clinics.
- 3-month incentive pilot (first 15 calls a day free, gas cards sized to each trip, 15% random holdout): ~1,000 offers, $1,367 spend, 28 visits actually saved, about $3,250 net. The holdout's estimate ranged from 4 to 108 visits, so measurement at one small clinic is wide.

## Compliance defaults
Medicare/Medicaid patients: rides or calls only (no cash-equivalents). $15 per item / $75 per year caps. Rides within 75 miles (rural local-transport safe harbor). No individual tracking or purchase data. Race and ethnicity are not model inputs.
