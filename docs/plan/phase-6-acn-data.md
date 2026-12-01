# Phase 6 — Stretch: Data-Driven Departure Model (ACN-Data)

**Goal:** replace the made-up early-departure distribution with one estimated from real data.

**Status:** 🟡 In progress (Yeshas, 2026-11-30): data, analysis and `ACNDepartureModel` done ([ADR-0009](../decisions/ADR-0009-acn-departure-model.md), [`reports/p6-acn/`](../../reports/p6-acn/)); the re-run on the training server is next. Started before the Deliverable 1 gate by agreement with Leopold.

## Branch
`<name>/feat/p6-acn-data`

## Tasks
- [x] Get a free ACN-Data API token (https://ev.caltech.edu/dataset); store it in `.env` (never committed)
- [x] `scripts/download_acn.py` → raw data in `data/acn/` (gitignored); document in `data/README.md` (66,745 sessions, fetched month by month: deep pages time out on the server)
- [x] Clean sessions with user-requested departure; compute `ΔT = T_requested − T_actual` (`src/smartev2g/data/acn.py`; 45,480 weekday sessions)
- [x] Estimate: overall early-departure probability, distribution of Δ, `p_early(t)` by hour of day, day-to-day variation of the early-departure rate (`scripts/analyze_acn.py`: p_early 0.33, median cut 0.36, 22–28 % morning vs 49–56 % afternoon arrivals)
- [x] `ACNDepartureModel` in `departure_models.py` (same interface as synthetic; `env.departures: {model: acn}`)
- [x] Map ACN time scale to EV2Gym timesteps; document in an ADR (ADR-0009)
- [ ] Re-run key Phase 4 comparison (PPO-Trusting vs PPO-RiskAware vs Oracle) with the empirical model
- [x] Figures: empirical ΔT histogram, p_early(t) curve (`reports/p6-acn/departures.png`, `by_hour.png`)

## Exit criteria
- Empirical model integrated and tested; key comparison reproduced.
