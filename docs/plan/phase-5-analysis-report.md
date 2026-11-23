# Phase 5 — Analysis & Deliverable 1 Report

**Goal:** a clear, seed-robust answer to the main hypothesis.

**Status:** 🟡 In progress (2026-11-23: money-vs-safety curve and long-training check done, [`reports/p5-tradeoff/`](../../reports/p5-tradeoff/README.md); safety layer quick test done, [`reports/p5-safety-layer/`](../../reports/p5-safety-layer/README.md)) · **Milestone tag:** `v1.0-deliverable1`

## Branch
`<name>/docs/p5-results-analysis`

## Tasks
- [ ] Aggregate all runs: mean ± 95% CI over seeds (bootstrap; consider IQM — Agarwal et al. 2021)
- [x] **Profit vs. shortfall trade-off curves** (Pareto front) per agent across λ values (λ 200 / 500 / 1000 / 2000, real charging need; `scripts/make_tradeoff.py`)
- [x] Longer-training check (λ 1000, 12M vs 6M steps, 3 seeds): ≤ 1.5 points, training length is not the bottleneck
- [x] Safety layer quick test (test time only, 320 evaluations, [`reports/p5-safety-layer/`](../../reports/p5-safety-layer/README.md)): RiskAware + layer (deadline ½ stay, cap +3 points) protects like AFAP-target, 6–7 €/day cheaper, better score at λ ≥ 500
- [ ] Decide: train with the safety layer? choose the deadline from ACN-Data (Phase 6)?
- [x] **Train/test heatmaps**: rows = training p_early, columns = test p_early, value = shortfall / profit (score, money, early leavers below 70 % vs PPO-Trusting; light-charging-need grid, the only one with every training p_early; `scripts/make_deliverable1.py`, [`reports/deliverable1/`](../../reports/deliverable1/README.md))
- [ ] **Hedging plots**: average SoC margin and V2G discharge vs. time-to-announced-departure, PPO-RiskAware vs PPO-Trusting
- [x] **Gap closed vs. oracle**: how much of the PPO-Trusting → PPO-Oracle gap PPO-RiskAware closes (λ 500, 20 % early: 59 % real need, 61 % light; `gap_to_oracle.csv`)
- [ ] Learning & loss curves for representative runs
- [x] Results tables (proposal §11 metrics) — `results_table.md` / `.csv` (transformer overload not in the committed summaries: to add)
- [ ] Write-up in `reports/deliverable1/` (figures + summary CSV committed) — draft by Yeshas, waiting for Leopold's review

## GATE to the stretch goal
- [ ] Hypothesis answered clearly (positive or negative), robust across seeds and λ
- [ ] Both teammates agree results are solid

If not: iterate (Δ distribution, λ range, training length, hyperparameters) and re-run Phase 4.
