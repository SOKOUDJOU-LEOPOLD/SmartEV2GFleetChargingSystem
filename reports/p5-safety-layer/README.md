# Phase 5 quick test: a safety layer on top of PPO (can we beat AFAP-target?)

**What:** 320 test-time evaluations (2026-11-23), **no new training**. The 80 trained models of the real-charging-need world (ADR-0008; PPO-Trusting and RiskAware p0.2, λ_dep 200 / 500 / 1000 / 2000, 10 seeds each) were played again on the same 50 test days (0 % and 20 % early leavers), this time behind a **safety layer** (`src/smartev2g/agents/safety.py`, `scripts/evaluate_model.py --safety-deadline … --safety-cap …`).

**Why:** in `reports/p5-tradeoff/`, AFAP-target (charge every car straight to 80 %) beat PPO when undercharging is expensive: its protection is a hard rule, PPO's is a learned habit, so a few drivers still slip through, and PPO overcharged cars (89 % at λ 2000) with energy nobody pays for.

**The layer** corrects PPO's action for each car, using only the **announced** departure:
1. **Deadline:** every car must be at target by a share `d` of its announced stay; if full-power charging from now on would only just make it, charging is forced.
2. After the deadline, the agent may only sell energy **above** the target.
3. **Cap:** no charging above target + 3 points (no energy bought for nothing).

Scenario: a car arrives 9:00 and announces 17:00; with `d = 0.5` it is at 80 % by 13:00 whatever PPO does. Before 13:00 PPO chooses when to buy; after 13:00 it may trade the part above target. A driver who leaves at 14:00 without warning still leaves at 80 %.

Settings tested: `d0.5-cap0.03` (main), `d0.5` (no cap), `d0.75-cap0.03`, `d1-cap0.03` (only "reach target by the announced departure").

## Files
| File | Content |
|---|---|
| `tradeoff.csv`, `tradeoff.png`, `dominance.csv` | money-vs-safety curve (20 % early) incl. RiskAware + layer (d 0.5 and d 0.75), references |
| `lam500/`, `lam1000/` | summary / paired / drivers / grid for Trusting, RiskAware, Trusting + layer, RiskAware + layer (d 0.5, cap 0.03) |

The per-run results are in `results/<run>/eval_safety-<setting>/`. Commands:
```bash
python scripts/evaluate_model.py --run results/<run> --p-early 0 0.2 --safety-deadline 0.5 --safety-cap 0.03
P='results/*_p4-arrival-lam{lam}'
python scripts/make_tradeoff.py --agent "PPO-Trusting=$P-trusting_s?" --agent "RiskAware p0.2=$P-riskaware-p0.2_s?" \
  --agent "RiskAware + layer=$P-riskaware-p0.2_s?/eval_safety-d0.5-cap0.03" \
  --agent "RiskAware + layer (d0.75)=$P-riskaware-p0.2_s?/eval_safety-d0.75-cap0.03" \
  --lambdas 200 500 1000 2000 --optimum "results/*_optimum-test-lamdep{lam}-arrivaltarget" --out reports/p5-safety-layer
G() { echo "$1=results/*_p4-arrival-lam1000-$2"; }   # λ 500 the same
python scripts/make_figures.py --group "$(G PPO-Trusting trusting_s?)" --group "$(G 'RiskAware p0.2' riskaware-p0.2_s?)" \
  --group "$(G 'Trusting + layer' 'trusting_s?/eval_safety-d0.5-cap0.03')" \
  --group "$(G 'RiskAware + layer' 'riskaware-p0.2_s?/eval_safety-d0.5-cap0.03')" \
  --optimum "results/*_optimum-test-lamdep1000-arrivaltarget" --out reports/p5-safety-layer/lam1000
```

## Results

### 1. RiskAware + layer beats AFAP-target on every measure (λ ≥ 500)
Test world 20 % early (0 % early in brackets); mean ± 95 % CI over 10 seeds.

| Agent | λ | Score | Money €/day | Early leavers below 70 % | Overload penalty / day |
|---|---|---|---|---|---|
| AFAP-target | — | −48.4 (−48.2) | −47.9 | 0.6 % | 0.3 |
| RiskAware p0.2 | 500 | −50.3 ± 2.1 (−45.6) | −35.3 | 11.8 % | 2.0 |
| **RiskAware + layer** | 500 | **−44.8 ± 1.8** (−44.3) | −40.9 | **0.6 %** | 3.7 |
| Trusting + layer | 500 | −53.6 ± 3.4 (−53.1) | −40.1 | 0.6 % | 13.3 |
| RiskAware p0.2 | 1000 | −57.4 ± 2.2 (−51.2) | −42.1 | 7.7 % | 1.1 |
| **RiskAware + layer** | 1000 | **−44.3 ± 0.9** (−43.6) | −42.2 | **0.6 %** | 1.7 |
| Trusting + layer | 1000 | −50.7 ± 2.8 (−50.1) | −40.9 | 0.6 % | 9.4 |
| Optimum-real (knows real departures) | 500 / 1000 | −25.8 / −27.0 | −23.6 / −25.7 | 0.6 % | — |

- **Same protection as AFAP-target, 6–7 € per day cheaper, better score.** Every early leaver who can physically reach 80 % in time does (the remaining 0.6 % cannot, for any policy). At λ 1000 all 10 seeds score better than AFAP-target (worst seed −46.8 vs −48.5); at λ 500, 9 of 10.
- **At λ 1000 the layer is free:** RiskAware + layer pays the same as RiskAware alone (−42.2 vs −42.1 €/day) but early leavers below 70 % drop from 7.7 % to 0.6 %. The score improves by +13.1 at 20 % early and +7.6 at 0 % early.
- The score is now almost the same whether drivers leave early or not (−44.3 vs −43.6): early departures no longer hurt.

### 2. The layer needs a RiskAware agent underneath
Trusting + layer reaches the same protection and similar money, but **overloads the transformer** (penalty 13.3 vs 3.7 per day at λ 500): Trusting plans to charge late, so the forced charging of many cars piles up at the same time. RiskAware already fills cars early (its learned hedge), so the layer rarely has to step in at awkward moments. RiskAware + layer − Trusting + layer: +8.8 (λ 500) and +6.4 (λ 1000) score per day at 20 % early. **Training with early departures still matters with a safety layer.**

### 3. Other settings (`tradeoff.csv`, test world 20 % early, RiskAware)
| Setting | λ 500: money, below 70 % | λ 1000: money, below 70 % | What it shows |
|---|---|---|---|
| d 0.5 + cap | −40.9, 0.6 % | −42.2, 0.6 % | main setting |
| d 0.5, no cap | −41.8, 0.6 % | −45.8, 0.6 % | the cap saves 1–4 €/day (no energy bought above target) |
| d 0.75 + cap | −39.8, 5.3 % | −41.4, 4.0 % | a later deadline: a little cheaper, some drivers slip through |
| d 1 + cap | −40.1, 11.8 % | −41.9, 8.3 % | only "reach target by the announced time": no help for early leavers |

- The layer works best on agents trained with λ ≥ 500; on λ 200 models it is forced to step in more and scores −49.3 (overload).
- The layer halves V2G selling (168 → 85 kWh per day at λ 500): the price of hard protection is less trading in the first half of each stay.

## Caveats (important for the paper)
- **The deadline 0.5 matches our synthetic departure model** (early leavers cut at most 50 % of their stay). With a different real distribution, d 0.5 can let drivers through, as d 0.75 shows here (2–7 % below 70 %). The deadline must be chosen from data: ACN-Data (Phase 6).
- **Test-time only:** the agents never trained with the layer. Training with it (PPO learns what the layer will do) may help further, especially for Trusting (overload).
- AFAP-target uses no knowledge of early departures at all; the layer uses the maximum cut. Fair comparison: report both, and the d 0.75 / d 1 rows.
- Still ~17–19 points below the perfect planner that knows real departures.
- One training risk (p0.2); λ 200–2000; 10 seeds per point; synthetic early departures; one 80 % target.
