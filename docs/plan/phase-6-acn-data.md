# Phase 6 — Stretch: Data-Driven Departure Model (ACN-Data)

**Goal:** replace the made-up early-departure distribution with one estimated from real data.

**Status:** ✅ Done (Yeshas, 2026-12-02): data, analysis, `ACNDepartureModel` ([ADR-0009](../decisions/ADR-0009-acn-departure-model.md)) and the 40-run comparison on real departures (TAMU HPRC; [`reports/p6-acn/`](../../reports/p6-acn/README.md), [`reports/p6-acn-results/`](../../reports/p6-acn-results/)). Started before the Deliverable 1 gate by agreement with Leopold.

## Branch
`<name>/feat/p6-acn-data`

## Tasks
- [x] Get a free ACN-Data API token (https://ev.caltech.edu/dataset); store it in `.env` (never committed)
- [x] `scripts/download_acn.py` → raw data in `data/acn/` (gitignored); document in `data/README.md` (66,745 sessions, fetched month by month: deep pages time out on the server)
- [x] Clean sessions with user-requested departure; compute `ΔT = T_requested − T_actual` (`src/smartev2g/data/acn.py`; 45,480 weekday sessions)
- [x] Estimate: overall early-departure probability, distribution of Δ, `p_early(t)` by hour of day, day-to-day variation of the early-departure rate (`scripts/analyze_acn.py`: p_early 0.33, median cut 0.36, 22–28 % morning vs 49–56 % afternoon arrivals)
- [x] `ACNDepartureModel` in `departure_models.py` (same interface as synthetic; `env.departures: {model: acn}`)
- [x] Map ACN time scale to EV2Gym timesteps; document in an ADR (ADR-0009)
- [x] Re-run key Phase 4 comparison (PPO-Trusting vs PPO-RiskAware vs Oracle) with the empirical model (40 runs on HPRC, `configs/sweeps/p6_acn.yaml`; RiskAware-ACN +12.9/day over synthetic-trained RiskAware on real departures, 10/10 seeds)
- [x] Figures: empirical ΔT histogram, p_early(t) curve (`reports/p6-acn/departures.png`, `by_hour.png`)
- [x] Safety layer (Phase 5) on real departures, Deliverable 1 models, test time only (Leopold, [`reports/p5-safety-layer/`](../../reports/p5-safety-layer/README.md) Section 4): needs a deadline at ~0.1 of the stay; then beats AFAP-target on every seed by 1–2 points/day
- [x] Money-vs-protection curve on real departures (Leopold, [`reports/p6-acn-tradeoff/`](../../reports/p6-acn-tradeoff/README.md); RiskAware-ACN trained at λ 1000 / 2000, `configs/sweeps/p6_acn_tradeoff.yaml`): training on the real risk buys the most protection per euro (RiskAware-ACN λ 500 better on both than Trusting λ 2000 and RiskAware p0.2 λ 1000), but without the safety layer no PPO point reaches AFAP-target's 4.9 %
- [x] Plug-in time in the observation (Leopold, `configs/sweeps/p6_acn_arrival.yaml`, observation `V2G_profit_max_laxity_dayahead_arrival`): negative, −5.8 ± 2.9 score/day on ACN 1× (0/10 seeds), same protection, 5 €/day more expensive; cause not investigated

## Exit criteria
- Empirical model integrated and tested; key comparison reproduced.
