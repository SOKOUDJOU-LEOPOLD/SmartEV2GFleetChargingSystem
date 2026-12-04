# Deliverable 1: does PPO learn to hedge against hidden early departures?

> **Status: reviewed by Yeshas and Leopold (PR #21).** Sections 3.1–3.3 come from `scripts/make_deliverable1.py`; 3.4–3.5 summarise the committed Phase 4/5 reports.

## 1. Question and hypothesis

**Research question (proposal):** can a model-free RL agent schedule a V2G charging site under partial observability, implicitly managing the risk of drivers who leave earlier than they announced, and what does that robustness cost in money and grid flexibility?

**Hypothesis:** PPO-RiskAware (trained with hidden early departures) keeps a larger energy reserve and leaves fewer cars short at unexpected departures than PPO-Trusting (trained assuming announced times are right), at the cost of some profit or V2G flexibility.

**Answer in one line:** yes. Trained with hidden early departures, PPO keeps a charge buffer in the risky part of each stay and roughly halves the share of early leavers who drive off below 70 % (real charging need, 20 % early: 25.7 % → 11.8 % at λ 500), for 1.8 € per day at λ 500 (up to 5.7 € at λ 2000) and a small score cost when nobody leaves early (not significant after correction at λ ≤ 1000; significant at λ 2000). Without help, it does not beat the simple charge-to-target rule when almost no driver may be left short (Section 4).

## 2. Setup

| | |
|---|---|
| Simulator | EV2Gym 2.0.0, one site, 20 V2G chargers, one transformer limit, day-ahead electricity prices (config `configs/env/v2g_profitmax_20port.yaml`) |
| Agent | Stable-Baselines3 PPO, one policy for the whole site, laxity observation (ADR-0005), imitation warm start from the announced-departure optimum, 6M steps (frozen in ADR-0007) |
| Reward | R = money − λ_over · overload² − λ_dep · Σ max(0, 0.8 − SoC at departure)² (ADR-0006) |
| Hidden early departures | each car leaves early with probability p_early, cutting 10–50 % of its announced stay; the agent only ever sees the announced time |
| Agents | PPO-Trusting (train p 0), PPO-RiskAware (train p 0.05 / 0.1 / 0.2), PPO-Oracle (sees real departures, λ 500 only), AFAP-target rule, perfect-knowledge optimum (LP) |
| Seeds | 10 per agent and λ; same 50 held-out test days for every agent |
| Two arrival settings | **light charging need** (EV2Gym default, cars arrive at 74.7 %, ADR-0007 grid) and **real charging need** (cars arrive at 80 % − the driver's energy, 54.7 % on average, ADR-0008) |

## 3. Results

### 3.1 Train/test grid (`train_test_heatmaps.png`, `train_test_grid.csv`)
Light-charging-need setup, the only one where every training p_early was run. Here cars arrive only about 5 points below the 80 % target (74.7 % on average), so scores and differences are smaller than in the real-charging-need setup (Sections 3.2–3.3) and should not be compared with them directly.

Each cell is the difference to PPO-Trusting in the same test world (blue = better); the top row shows PPO-Trusting's own value. Mean over 10 seeds.

- **The gain grows with all three knobs:** training risk, test risk and λ_dep. At 20 % early, the score gain for training p 0.05 / 0.1 / 0.2 is +2.7 / +3.2 / +5.5 at λ 500 and +4.0 / +5.7 / +8.7 at λ 1000.
- **Insurance cost:** when nobody leaves early, every RiskAware agent scores 0.8–2.6 points below Trusting and earns up to 2.8 €/day less. Money is lower in all but one cell (+0.1), so the protection is paid for, not free.
- **Protection appears even when the score does not move:** at λ 200 the score gain is at most +0.7 (undercharging is cheap), yet RiskAware still cuts the share of early leavers below 70 % by 2.4–6.3 points. At λ 500 / 1000 the cut is 2.7–10.6 points, largest for training p 0.2.
- Training at p 0.2 gives the most protection in every test world, including the mildest one (5 % early), so training on a higher risk than expected costs little.

### 3.2 Gap closed vs PPO-Oracle (`gap_to_oracle.csv`)
Share of the PPO-Trusting → PPO-Oracle distance that PPO-RiskAware covers, λ 500 (the only λ with an Oracle). 0 % = no better than Trusting, 100 % = as good as an agent that sees real departure times.

| Setup | RiskAware | Test 10 % early: score | Test 10 %: below 70 % | Test 20 % early: score | Test 20 %: below 70 % |
|---|---|---|---|---|---|
| Light charging need | p0.1 | 32 % | 39 % | 33 % | 38 % |
| Light charging need | p0.2 | 53 % | 63 % | 61 % | 57 % |
| Real charging need | p0.2 | 49 % | 63 % | **59 %** | **61 %** |

Without seeing real departure times, RiskAware p0.2 recovers about 60 % of what knowing them is worth. These are point estimates from seed means (see Limitations). At 5 % early the gap itself is small (2–5 points), so those ratios are noisy and left out here; they are in the CSV.

### 3.3 Main results table, real charging need (`results_table.md`)
Proposal §11 metrics, mean ± 95 % CI over 10 seeds, 50 held-out test days.

**Test world: 0 % of drivers leave early**

| λ_dep | Agent | Score per day | Money (€/day) | V2G discharged (kWh/day) | All cars at 80 % (%) |
|---|---|---|---|---|---|
| 200 | PPO-Trusting | −36.9 ± 1.0 | −24.8 ± 1.4 | 230 ± 7 | 19.6 ± 1.4 |
| 200 | RiskAware p0.2 | −36.8 ± 0.6 | −25.7 ± 0.7 | 213 ± 4 | 18.6 ± 1.2 |
| 500 | PPO-Trusting | −43.3 ± 1.1 | −34.9 ± 0.9 | 203 ± 5 | 46.9 ± 2.6 |
| 500 | RiskAware p0.2 | −45.6 ± 1.8 | −34.8 ± 0.6 | 186 ± 6 | 43.3 ± 1.8 |
| 500 | PPO-Oracle p0.2 | −42.3 ± 1.3 | −34.0 ± 1.5 | 206 ± 5 | 40.6 ± 3.1 |
| 1000 | PPO-Trusting | −50.1 ± 4.4 | −40.1 ± 0.7 | 185 ± 5 | 65.7 ± 1.6 |
| 1000 | RiskAware p0.2 | −51.2 ± 1.8 | −41.6 ± 1.1 | 159 ± 5 | 64.1 ± 1.8 |
| 2000 | PPO-Trusting | −54.8 ± 1.7 | −46.9 ± 1.1 | 167 ± 8 | 79.6 ± 2.3 |
| 2000 | RiskAware p0.2 | −59.0 ± 1.8 | −49.9 ± 1.1 | 130 ± 6 | 81.3 ± 1.3 |

**Test world: 20 % of drivers leave early**

| λ_dep | Agent | Score per day | Money (€/day) | V2G discharged (kWh/day) | Early leavers at target (%) | Mean shortfall, early leavers (SoC) | Early leavers below 70 % (%) |
|---|---|---|---|---|---|---|---|
| 200 | PPO-Trusting | −44.5 ± 1.6 | −24.2 ± 1.1 | 216 ± 7 | 38.3 ± 3.9 | 0.080 ± 0.006 | 32.4 ± 2.9 |
| 200 | RiskAware p0.2 | −40.0 ± 0.8 | −26.5 ± 0.5 | 195 ± 4 | 42.8 ± 3.7 | 0.052 ± 0.004 | 19.3 ± 1.6 |
| 500 | PPO-Trusting | −60.5 ± 3.1 | −33.5 ± 0.6 | 192 ± 5 | 42.1 ± 4.0 | 0.064 ± 0.007 | 25.7 ± 2.1 |
| 500 | RiskAware p0.2 | −50.3 ± 2.1 | −35.3 ± 0.4 | 168 ± 5 | 52.6 ± 4.5 | 0.033 ± 0.002 | 11.8 ± 1.0 |
| 500 | PPO-Oracle p0.2 | −43.1 ± 1.2 | −34.2 ± 1.4 | 192 ± 4 | 43.4 ± 6.1 | 0.022 ± 0.002 | 2.7 ± 0.6 |
| 1000 | PPO-Trusting | −74.2 ± 3.2 | −38.3 ± 0.6 | 174 ± 4 | 46.6 ± 5.2 | 0.053 ± 0.005 | 20.6 ± 2.0 |
| 1000 | RiskAware p0.2 | −57.4 ± 2.2 | −42.1 ± 1.1 | 143 ± 5 | 64.2 ± 2.8 | 0.023 ± 0.003 | 7.7 ± 1.3 |
| 2000 | PPO-Trusting | −103.4 ± 15.5 | −44.8 ± 1.5 | 156 ± 8 | 52.0 ± 6.8 | 0.046 ± 0.010 | 17.9 ± 3.7 |
| 2000 | RiskAware p0.2 | −66.4 ± 2.4 | −50.5 ± 1.1 | 116 ± 5 | 79.6 ± 2.4 | 0.012 ± 0.002 | 4.8 ± 0.9 |

- **The trade-off the proposal asked about (20 % early world):** RiskAware discharges 21–40 kWh/day less to the grid (less V2G flexibility) and pays 1.8–5.7 €/day more, and in exchange cuts the share of early leavers stranded below 70 % by 40–73 % (e.g. 25.7 % → 11.8 % at λ 500).
- Mean shortfall of early leavers falls by 35–74 % across λ.
- "All cars at 80 %" is low for everyone at low λ: with a squared penalty a car 1–2 points short costs almost nothing, so even the perfect planner stops just below target (`reports/p4-main-grid/`). This is a property of the reward, not a learning failure.
- **Transformer overload is small for every agent** (proposal §11 metric; computed by Leopold from the run files, not in the committed summaries). As the reward's overload penalty (0.1 × (kW above the limit)², summed over the day), 20 % early, real charging need, 10 seeds: AFAP-target 0.3, PPO-Trusting 1.2 (λ 500) / 1.7 (λ 1000), RiskAware p0.2 2.0 (λ 500) / 1.1 (λ 1000) points per day, small next to 35–48 €/day of money, so not a deciding factor. (EV2Gym's own `total_transformer_overload` overstates overload while cars are selling; see `rewards/shortfall_reward.py`.)

### 3.4 Money vs driver protection (from `reports/p5-tradeoff/`)
Across λ_dep 200–2000, every PPO-Trusting point except its cheapest (λ 200) is beaten on **both** money and protection by some PPO-RiskAware point (Welch t-test, Holm over 32 tests). Example: RiskAware at λ 500 vs Trusting at λ 1000: +3.1 €/day and 8.8 points fewer early leavers below 70 %. Raising the penalty is not a substitute for training with early departures.

### 3.5 How it hedges (from `reports/p4-arrival/` hedging figures)
RiskAware sells less early in the stay and fills each car sooner, holding about +4 points (λ 500) to +7.5 points (λ 1000) above target in the window where early leavers drive off, while Trusting sits at or below target. PPO-Oracle keeps no buffer: it knows who leaves early, so the buffer is a response to hidden information, not a generally better charging habit.

### 3.6 A safety layer on top of PPO (from `reports/p5-safety-layer/`)
A rule that corrects PPO's action for each car at test time only (no retraining), using only the **announced** departure (`src/smartev2g/agents/safety.py`, "action shielding" from safe RL): every car must be at 80 % by a share `d` of its announced stay (charging is forced if needed), after that it may only sell energy above 80 %, and it is never charged more than 3 points above 80 %.

| 20 % early, real charging need (synthetic rule) | Score | Money (€/day) | Early leavers below 70 % |
|---|---|---|---|
| AFAP-target | −48.4 | −47.9 | 0.6 % |
| RiskAware p0.2, λ 500 | −50.3 ± 2.1 | −35.3 | 11.8 % |
| **RiskAware p0.2 + layer (d 0.5), λ 500** | **−44.8 ± 1.8** | −40.9 | **0.6 %** |
| **RiskAware p0.2 + layer (d 0.5), λ 1000** | **−44.3 ± 0.9** | −42.2 | **0.6 %** |
| PPO-Trusting + layer (d 0.5), λ 500 | −53.6 ± 3.4 | −40.1 | 0.6 % |

- **With the synthetic rule, RiskAware + layer improves cost and score at AFAP-target's driver protection:** 6–7 € per day cheaper, better score (10/10 seeds at λ 1000, 9/10 at λ 500), but higher overload penalties (3.7 / 1.7 vs 0.3 per day at λ 500 / 1000, still small next to the money). The learned hedge matters: Trusting + layer overloads the transformer more (penalty 13.3 vs RiskAware's 3.7 per day at λ 500), because the forced charging of its late-planned cars piles up, and scores worse than AFAP-target (−53.6 vs −48.4).
- **On real ACN departures (Phase 6) the half-stay deadline fails** (13.5 % below 70 %): real early leavers often leave before mid-stay. Only a deadline at about 0.1 of the stay protects them; then PPO + layer reaches the physical floor (4.9 %, the same as AFAP-target and the perfect planner) and **beats AFAP-target on 10/10 seeds, but only by 1–2 points per day** (λ 500: −50.3 vs −52.1), and Trusting + layer does as well as RiskAware + layer. A looser cap or a deadline per plug-in hour does not help (`reports/p5-safety-layer/` Section 4).
- So the layer turns PPO's soft protection into a hard guarantee; how much money is left for the learned policy depends on how early real drivers leave.

### 3.7 Training is healthy (`training_curves.png`, `training_curves.csv`)
Training reward and PPO's own diagnostics for the λ 500 agents of the real-charging-need world (10 seeds each, `scripts/make_training_curves.py`):
- **Training reward** rises for about 2M steps, then flattens for every agent. RiskAware's is lower only because its own training world has early leavers (compare agents on the test worlds, not here).
- **Value loss** falls to almost zero and **explained variance** reaches about 0.97: the critic predicts the day's outcome well.
- **Approx. KL** stays around 0.02 (small, stable policy updates) and the **entropy** decreases slowly (less exploration as training goes on): no sign of instability or collapse, for any agent or seed.

## 4. Limitations (must appear in the final report)
- **Without help, PPO does not beat the charge-to-target rule when almost no driver may be left short** (Section 3.6 shows a safety layer that does). In score, PPO is about level with AFAP-target at λ 500 (20 % early, real charging need: RiskAware −50.3 ± 2.1 vs −48.4) and loses at λ ≥ 1000; at λ 2000 AFAP-target is both cheaper and safer than RiskAware.
- **PPO is far from the perfect planner:** about 19–20 points per day below Optimum-real at 0 % early; doubling training to 12M steps gains at most ~1.5 points, so training length is not the bottleneck.
- Synthetic early-departure rule and one 80 % target for every driver (Phase 6 replaces the rule with ACN-Data).
- Scores at different λ use different rewards: compare across λ only through money and battery levels.
- The gap-closed ratios are point estimates from seed means; no CI (per-seed values are only on the training server).
- Some runs record `git dirty = true`; the uncommitted changes were backward-compatible or sweep settings only (EXPERIMENT_LOG).

## 5. Reproduce
```bash
python scripts/make_deliverable1.py --config configs/reports/deliverable1.yaml
```
Reads only committed CSVs under `reports/`; no training results are needed.
