# Phase 6: early departures from real drivers (ACN-Data)

> **Status: complete (Yeshas), reviewed by Leopold in PR #22.** Data analysis, model and the 40-run experiment on real departures (Section 4, from `scripts/make_p6_report.py`).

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

40 runs, all finished (TAMU HPRC Grace, 2026-12-02, 1 h 17 min – 1 h 49 min each, code at 2ff2dc7). Tables and figure: `reports/p6-acn-results/` (`scripts/make_p6_report.py`, command in its header). Below: mean ± 95 % CI over 10 seeds; paired differences use the same seed (same test days), with a Holm correction over all 24 comparisons in `paired.csv`.

### 4.1 Sanity check: the Deliverable 1 result reproduces
Trusting and RiskAware p0.2 were retrained from scratch here, so their synthetic-world scores can be compared with the Deliverable 1 runs (`reports/p4-arrival/lam500/`):

| Synthetic world | Deliverable 1 (Leopold's server) | Phase 6 (HPRC) |
|---|---|---|
| Trusting, 0 % early | −43.3 | −42.9 ± 1.1 |
| Trusting, 20 % early: score / early leavers below 70 % | −60.5 / 25.7 % | −60.5 ± 2.9 / 26.0 % |
| RiskAware p0.2, 20 % early | −50.3 / 11.8 % | −50.0 ± 1.0 / 11.9 % |
| RiskAware p0.2 − Trusting, 20 % early | +10.3 (10/10 seeds) | +10.5 ± 2.7 (10/10) |

The main Deliverable 1 result holds on new training runs and different hardware.

### 4.2 On real departures (ACN world at full real frequency, `results.md`)

| Agent | Score per day | Money (€/day) | V2G discharged (kWh/day) | Early leavers below 70 % |
|---|---|---|---|---|
| PPO-Trusting | −103.1 ± 5.8 | −30.5 ± 0.6 | 190 ± 5 | 36.0 ± 2.6 % |
| PPO-RiskAware p0.2 (synthetic training) | −73.6 ± 2.9 | −33.3 ± 0.5 | 159 ± 4 | 23.1 ± 1.3 % |
| **PPO-RiskAware-ACN (real training)** | **−60.7 ± 1.3** | −37.3 ± 0.8 | 136 ± 3 | **14.8 ± 0.9 %** |
| PPO-Oracle-ACN (sees real departures) | −47.7 ± 1.1 | −35.0 ± 1.1 | 180 ± 6 | 7.3 ± 1.0 % |

1. **Real departures are much harsher than the synthetic rule.** Trusting falls from −60.5 in the hardest synthetic world to −103.1, and 36 % of its early leavers drive off below 70 %.
2. **The Deliverable 1 agent transfers to real behaviour.** RiskAware p0.2, never trained on real data, scores **+29.6 ± 4.8** above Trusting (10/10 seeds, Holm p < 0.001) and cuts stranded early leavers from 36.0 % to 23.1 %. It closes 53 % of the score gap and 45 % of the stranded-driver gap to Oracle-ACN.
3. **Training on real behaviour protects drivers better still.** RiskAware-ACN scores **+12.9 ± 3.2 above RiskAware p0.2** (10/10 seeds, Holm p < 0.001; +42.4 ± 6.7 above Trusting) and strands **14.8 %** of early leavers instead of 23.1 % (fewer on all 10 seeds). It closes **77 %** of the score gap and **74 %** of the stranded-driver gap to Oracle-ACN. At half the real early-departure rate the ordering is the same (+2.9 ± 1.2 over RiskAware p0.2, 10/10, Holm p = 0.005; 14.1 % vs 22.4 % stranded).
4. **The protection costs money and grid flexibility.** RiskAware-ACN pays 6.8 €/day more than Trusting (4.0 more than RiskAware p0.2) and sells 54 kWh/day less to the grid. Trusting's "best" money comes from leaving cars short. When nobody leaves early (synthetic 0 %), RiskAware-ACN scores 4.4 below Trusting (0/10 seeds, Holm p < 0.001) and 2.0 below RiskAware p0.2 (not significant after Holm, p = 0.08): its insurance is pricier because it was trained for a riskier world.
5. **In the synthetic 20 % world** RiskAware-ACN and RiskAware p0.2 score the same (−0.5 ± 1.7, not significant), but RiskAware-ACN strands fewer early leavers (6.7 % vs 11.9 %) for 3.6 €/day more: it is the more conservative agent.
6. **Room left:** Oracle-ACN strands only 7.3 % and pays 2.3 €/day less than RiskAware-ACN (−35.0 vs −37.3). Knowing the real departure times is still worth about 13 points per day over RiskAware-ACN.

**Answer:** yes, among the learning agents. Training with hidden early departures still protects drivers when departures follow real behaviour, even if the agent was trained on the synthetic rule, and training on real behaviour protects them clearly better (+12.9 points per day, 23 % → 15 % stranded early leavers), at the price of about 4 € per day and less V2G. **But the simple charge-to-target rule scores better than every PPO agent that cannot see real departures** (Section 4.3).

`comparison.png` shows score and stranded early leavers for every agent in every test world.

### 4.3 Against the simple rule and the perfect plans (`references.csv`, `results.md`)
Non-learning references on the same 50 test days (`scripts/evaluate_optimum.py --acn-scale 0.5 1`, one deterministic run each): AFAP-target (charge every car to 80 % at once, never sell), Optimum-announced (perfect plan with all prices, trusting announced departures) and Optimum-real (perfect plan that also knows the real departures). In the synthetic worlds they match Deliverable 1 (AFAP-target −48.4 and Optimum-real −25.8 at 20 % early).

| Real departures (full rate) | Score per day | Money (€/day) | Early leavers below 70 % |
|---|---|---|---|
| AFAP-target (rule) | **−52.1** | −47.1 | **4.9 %** |
| PPO-RiskAware-ACN | −60.7 ± 1.3 | **−37.3** | 14.8 % |
| PPO-Oracle-ACN | −47.7 ± 1.1 | −35.0 | 7.3 % |
| Optimum-announced (perfect prices, trusts departures) | −106.0 | −23.2 | 32.4 % |
| Optimum-real (perfect prices and departures) | −31.1 | −24.1 | 4.9 % |

- **The simple rule scores better than RiskAware-ACN on real departures** (−52.1 vs −60.7), as in Deliverable 1 at high protection levels. RiskAware-ACN is about **10 € per day cheaper**, but strands three times as many early leavers (14.8 % vs 4.9 %); at λ_dep 500 the reward values that protection more than the money. An operator who mostly wants cheap charging would still prefer RiskAware-ACN; one who wants almost nobody stranded should charge cars at once.
- **4.9 % is a physical floor:** even the perfect plan that knows every departure strands 4.9 %, because some real drivers leave too soon after plugging in to reach 70 % at full power. The rule reaches that floor.
- **Knowing departures matters more than knowing prices.** The perfect plan that trusts announced departures does as badly as PPO-Trusting (−106.0 vs −103.1, 32 % stranded), and PPO-Oracle-ACN, which sees real departures, is the only learning agent that beats the rule (−47.7).
- **PPO is still far from the best possible:** Optimum-real is both cheaper (−24.1 €/day) and safer (4.9 %) than every agent, so the remaining gap is in the learning, not in what the information allows (Deliverable 1 reached the same conclusion).

### 4.4 How it hedges on real departures (`hedging/`, `scripts/analyze_p6_hedging.py`)
Same analysis as Deliverable 1 (`eval/hedging.py`): every car is put on one clock (0 = plug-in, 1 = announced departure) and we follow its battery level above the 80 % target. In the real-departure world, 80 % of early leavers drive off between 0.17 and 0.92 of their announced stay (10th–90th percentile of the real cuts), much earlier than the synthetic rule's 0.5–0.9.

| Real departures (full rate) | Seeds that bring the average car to its target | …at this share of the stay | Peak buffer above target |
|---|---|---|---|
| PPO-Trusting | 2 / 10 | (late, ≈ 0.7) | −0.5 points |
| PPO-RiskAware p0.2 | 10 / 10 | 0.57 | +4.7 points (at 0.71) |
| **PPO-RiskAware-ACN** | **10 / 10** | **0.39** | **+8.5 points** (at 0.66) |
| PPO-Oracle-ACN | 1 / 10 | (late, ≈ 0.75) | −0.9 points |

- **RiskAware-ACN hedges earlier and harder.** It fills cars about 0.2 of a stay sooner than the synthetic-trained agent and keeps almost twice the buffer. It also sells much less at the start of the stay (0.32 kWh per car-step in the first tenth, vs 0.77 for RiskAware p0.2 and 1.30 for Trusting) and more near the end, once the risk has passed (`hedging_acn1.png`).
- **This matches the data:** real early leavers can leave very early (a third before half the announced stay), so the risk starts sooner than under the synthetic rule.
- **The Oracle keeps no buffer**, like Trusting: it knows who leaves early. As in Deliverable 1, this shows the buffer is a response to hidden risk, not a generally better charging habit.
- The profiles are the same in the synthetic and the real test world (`hedging_synthetic_p0.2.png`): the agents cannot see which world they are in, so the buffer is a learned habit, not a reaction.

**Time of day (`by_arrival_paired.csv`): not learned.** Real afternoon arrivals leave early about twice as often as morning arrivals, and the model reproduces that, so a time-aware agent should keep a bigger buffer for afternoon cars. It does not. In the middle of the stay (0.3–0.7), RiskAware-ACN keeps +19.4 points more than Trusting for morning arrivals but only +8.0 for afternoon arrivals (afternoon − morning: −11.4 ± 1.8, 0/10 seeds). RiskAware p0.2, which never saw time-of-day risk, shows the same direction (−7.2 ± 2.0), so the difference comes from the afternoon cars themselves (other stays and prices), not from learned time-of-day risk. Afternoon arrivals are also uncommon in the simulator (13 % of the test cars, vs 65 % arriving 05:00–09:59), so there was less to learn from. Using the clock to hedge where the risk really is remains open (Phase 7, condition A).

## 5. Caveats
- **Warm start:** like every non-Oracle agent (ADR-0007, `configs/experiments/p4_arrival.yaml`), RiskAware-ACN first imitates Optimum-announced, a perfect plan that trusts announced departures. On real departures that teacher scores −106.0, worse than PPO-Trusting; Oracle-ACN imitates Optimum-real instead. This is the Deliverable 1 setup, not a mistake, but it may be part of why RiskAware-ACN stays behind AFAP-target. A follow-up run with a different teacher (e.g. AFAP-target) or without the warm start would tell.
- ACN sites are campus and workplace chargers, not a fleet depot; drivers' requested times are what they typed into an app.
- 27 % of sessions have no requested departure and are excluded.
- Drivers who stay longer than announced (54 %) are ignored: staying longer only adds charging time.
- The 15-minute threshold for "early" is our choice (one simulator step).
- Cut fractions (share of the stay), not minutes, are transferred to the simulator, because ACN announced stays (median 6.0 h) are shorter than EV2Gym stays (mean 7.3 h).
- Caltech and JPL are pooled; their cut sizes differ (median 51 % vs 31 %).
- The Phase 6 agents are retrained on a different machine (HPRC) than the Deliverable 1 agents; same configuration and seeds, and their synthetic-world results match Deliverable 1 (Section 4.1).
- Agents are trained at the full real frequency only (`p_scale` 1); the ACN 0.5× world tests them at half the real rate.
- Gap-closed ratios are point estimates from seed means; they are not reported for the 0 % world, where the Oracle has no advantage and the gap is about zero.
- The runs record `git dirty: true` at 2ff2dc7: installing the package on HPRC rewrites the tracked `src/smartev2g.egg-info/` metadata (the same happens on every install); no code differs from the commit.

## Files
| File | Content |
|---|---|
| `summary.csv` | early / on-time / late shares and cut quantiles, all sites and per site |
| `by_hour.csv`, `by_hour.png` | early rate by local plug-in hour |
| `by_day.csv` | early rate per site and day (days with ≥ 5 app sessions) |
| `cut_fraction.csv` | quantiles of the cut fraction of early leavers |
| `departures.png` | how early or late drivers leave; real cut distribution vs the synthetic rule |
| `run_info.json` | code version and settings of the analysis |
| `../p6-acn-results/` | the experiment (Section 4): `results.md`, `summary.csv`, `paired.csv`, `gap_to_oracle.csv`, `per_run.csv`, `comparison.png`, `references.csv` (AFAP-target and perfect plans) |
| `../p6-acn-results/hedging/` | hedging on real departures (Section 4.4): `profile_*.csv`, `hedging_*.png`, `at_target.csv`, `by_arrival.csv`, `by_arrival_paired.csv` |
