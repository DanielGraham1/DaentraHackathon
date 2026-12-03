# Product and architecture decisions

Prelint and reviewers: check every pull request against these rules. Each rule says why it exists.

## Data handling
1. **No patient-level real data in the repo.** Raw CHLA, NHS and Brazil files stay out (`data/` is gitignored). Only aggregated results go in `results/`. *Why: CHLA contains record numbers and exact dates; NHS files are too large; licenses ask us to link to the source.*
2. **Every dataset is labeled observed, estimated or synthetic**, in the README, in results files and on every app page that shows numbers. *Why: hackathon rubric and honesty with users.*
3. **Credit CHLA data as CC BY 4.0:** Brahma, A. & Dosher, M. (2025), Mendeley Data, doi:10.17632/mcwpryrs4k.1.
4. **No API keys or secrets in code or commits.** Keys live in Streamlit Secrets or environment variables. *Why: the repo is public.*
5. **No individual tracking, shopping or purchased consumer data.** Inputs are appointment records plus community-level outside data (weather, gas prices, holidays, events). *Why: privacy and patient trust.*

## Model
6. **Race and ethnicity are never model inputs.** A fairness check by payer, age and distance runs on every model version. *Why: avoid discriminatory targeting.*
7. **No leakage.** Patient history features use earlier days only. Lifetime-total columns (e.g. CHLA `TOTAL_NUMBER_OF_*`) are never used. *Why: they gave a fake AUC of 0.99.*
8. **Every model change is scored on a held-out later time period against a baseline** (lead time only). *Why: rubric, and to catch overfitting.*
9. **Outside signals are on only if validated.** Each signal has a status (on, watching, off) for each clinic. A signal stays off if it does not improve that clinic's held-out results. *Why: LA weather made predictions worse.*
10. **Each clinic starts from a shared base model and adapts with its own data** (partial pooling). Small clinics stay close to the shared estimates.
11. **Predictions are produced the day before** (afternoon/evening), so clinics can call, offer help or book backups. *Why: rural slots are hard to fill on the same day.*

## Incentives and compliance
12. **Medicare and Medicaid patients get rides or reminder calls only. No gas cards, cash or cash equivalents.**
13. **Caps: $15 per incentive item, $75 per patient per year** (nominal value).
14. **Rides only within 75 miles** (rural local-transport safe harbor). Established patients only. Rides are never used to market services.
15. **Every offer must have positive expected net value** (expected benefit minus expected cost), within the clinic's daily budget and ride capacity.
16. **A randomized holdout (default 15%) is always kept** so the real effect of incentives can be measured.
17. **Risk scores are used to offer help, never to deny, delay or downgrade care** (e.g., no fewer slots for high-risk patients).

## App
18. **The app is Streamlit, deployed from `main` on Streamlit Community Cloud.**
19. **Live connectors must fail safely:** if a source is down or a key is missing, the app shows the source as stale or missing on the Data Connections page and uses the fallback. It never crashes.
20. **Clinic-facing pages don't show foreign validation data.** NHS, Brazil and CHLA evidence lives in the README, memo and `results/`. The app may cite them as the source of starting estimates.
