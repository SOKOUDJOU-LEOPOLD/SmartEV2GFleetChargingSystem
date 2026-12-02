# Phase 6: early departures from real drivers (ACN-Data)

> **Status: DRAFT (Yeshas).** Sections 1–3 are final (data analysis and model). Section 4 is filled from `scripts/make_p6_report.py` once the `p6_acn` sweep has run.

## 1. Question
Deliverable 1 used a made-up early-departure rule: each car leaves early with probability p_early (0–20 %) and then cuts a uniform 10–50 % of its announced stay. Two questions follow:
1. **How do real drivers behave?** Is the synthetic rule close to reality?
2. **Does the Deliverable 1 result hold with real behaviour?** Does training with hidden early departures still protect drivers, and does training on *real* departures do better than training on the synthetic rule?

## 2. Data: what real drivers do (`summary.csv`, `by_hour.csv`, `by_day.csv`, `cut_fraction.csv`)
Caltech's public ACN-Data [R2]: every charging session at three sites (Caltech, JPL, an office) from April 2018 to September 2021, **66,745 sessions** (`scripts/download_acn.py`). Drivers who used the mobile app typed when they planned to leave; the data also records when they really unplugged. We keep the **45,480 weekday sessions** with a valid request (the simulator only plays weekdays) and count a driver as early if they unplugged at least **15 minutes** (one simulator step) before their stated time (`scripts/analyze_acn.py`).

| | Real drivers (ACN-Data) | Synthetic rule (Deliverable 1) |
|---|---|---|
| Share leaving early | **32.9 %** | 0–20 % (the hardest test world) |
| Of early leavers, share of the announced stay cut: median | **36 %** | 30 % (middle of 10–50 %) |
| 10th / 90th percentile of that cut | **8.5 % / 83 %** | 14 % / 46 % |
| Early leavers cutting more than half of their stay | **≈ 35 %** | 0 % |
| Early rate by plug-in hour | **22–28 %** (05:00–09:00) vs **49–56 %** (14:00–18:00) | the same at every hour |
| Day-to-day variation of the early rate (days with ≥ 30 sessions) | std **0.116** vs 0.067 expected from chance alone | none |

Also: 54 % of drivers stay **longer** than announced and only 13 % leave within ±15 min of their stated time; Caltech drivers cut more (median 51 %) than JPL drivers (31 %).

**So the synthetic rule underestimated the risk** in three ways: early departures are more common, the worst cuts are much deeper (a third of early leavers leave before half their announced stay is over), and the risk depends on the time of day. `departures.png` (left: how early or late drivers leave; right: the real cut distribution vs the uniform 10–50 % rule) and `by_hour.png` show this.

## 3. Model: `ACNDepartureModel` (ADR-0009)
A drop-in replacement for the synthetic rule (`env.departures: {model: acn}`), fitted by `scripts/analyze_acn.py` and stored in `configs/departures/acn_fitted.yaml`:
- **who leaves early:** the real early rate for the car's plug-in hour (or one overall rate, `by_hour: false`);
- **how much they cut:** drawn from the real distribution of cuts (inverse transform sampling over 101 stored quantiles), so both small and very large cuts happen;
- **risk level:** `p_scale` multiplies the early rate (e.g. 0.5 = half as many early leavers), keeping the real cut sizes;
- same random draws as the synthetic rule (two per car), so early leavers stay nested across risk levels and both models run on identical days.

Tests (`tests/test_acn_departure_model.py`) check that the simulated early rates (overall and by hour) and cut quantiles match the data, that every early departure lies inside the stay, and that early leavers are nested across `p_scale`.

## 4. Experiment: the four agents on real departures (`configs/sweeps/p6_acn.yaml`)
Real-charging-need setup (ADR-0008), λ_dep 500, 10 seeds per agent, 6M steps, PPO with imitation warm start (frozen setup, ADR-0007), trained on TAMU HPRC:

| Agent | Trained with |
|---|---|
| PPO-Trusting | no early departures (control) |
| PPO-RiskAware p0.2 | the synthetic rule, 20 % early (the Deliverable 1 agent) |
| PPO-RiskAware-ACN | real ACN departures (by plug-in hour) |
| PPO-Oracle-ACN | real ACN departures, and sees real departure times (upper bound) |

Every agent is tested on the same 50 held-out days in the synthetic worlds (0 / 5 / 10 / 20 % early) and in ACN worlds at half and full real frequency.

⟨TODO after the sweep: `python scripts/make_p6_report.py …` (command in its header) → `reports/p6-acn-results/`. Fill in:
- results table (score, money, early leavers below 70 %) in the ACN 1× world;
- RiskAware p0.2 − Trusting and RiskAware-ACN − Trusting on real departures (paired, wins / 10, Holm p);
- does training on real departures beat training on the synthetic rule (RiskAware-ACN vs RiskAware p0.2)?
- gap closed vs Oracle-ACN.⟩

## 5. Caveats
- ACN sites are campus and workplace chargers, not a fleet depot; drivers' requested times are what they typed into an app.
- 27 % of sessions have no requested departure and are excluded.
- Drivers who stay longer than announced (54 %) are ignored: staying longer only adds charging time.
- The 15-minute threshold for "early" is our choice (one simulator step).
- Cut fractions (share of the stay), not minutes, are transferred to the simulator, because ACN announced stays (median 6.0 h) are shorter than EV2Gym stays (mean 7.3 h).
- Caltech and JPL are pooled; their cut sizes differ (median 51 % vs 31 %).
- The Phase 6 agents are retrained on a different machine (HPRC) than the Deliverable 1 agents; same code version, configuration and seeds.

## Files
| File | Content |
|---|---|
| `summary.csv` | early / on-time / late shares and cut quantiles, all sites and per site |
| `by_hour.csv`, `by_hour.png` | early rate by local plug-in hour |
| `by_day.csv` | early rate per site and day (days with ≥ 5 app sessions) |
| `cut_fraction.csv` | quantiles of the cut fraction of early leavers |
| `departures.png` | how early or late drivers leave; real cut distribution vs the synthetic rule |
| `run_info.json` | code version and settings of the analysis |
