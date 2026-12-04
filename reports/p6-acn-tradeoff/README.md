# Phase 6: money vs driver protection on REAL departures (ACN-Data)

**Runs:** 20 new trainings, all finished, none failed: RiskAware-ACN at λ_dep 1000 and 2000, 10 seeds each (sweep `p6-acn-tradeoff`, 2026-12-03 12:26–15:16, about 55 min per run, AMD EPYC 9554, CPU). They are combined with:
- RiskAware-ACN at λ 500: the 10 control runs of sweep `p6-acn-arrival` (same config as sweep `p6-acn` of `reports/p6-acn-results/`, trained on this machine);
- PPO-Trusting and RiskAware p0.2 at λ 500 / 1000 / 2000 (Phase 4/5 models, already tested on the ACN worlds).

**References:** AFAP-target, Optimum-announced and Optimum-real at each λ on the same 50 ACN test days (`scripts/evaluate_optimum.py --acn-scale 0.5 1`). λ 500 reproduces `reports/p6-acn-results/references.csv` exactly.

**Setup:** real charging need (ADR-0008, `configs/experiments/p4_arrival.yaml`). Test worlds:
- ACN 1×: real early departures by plug-in hour (ADR-0009), at the real rate (≈ 33 % of drivers leave early);
- ACN 0.5×: half that rate.

**Question:** the Phase 5 curve (`reports/p5-tradeoff/`) asked this on the synthetic rule. Here: on real departures, does training with early departures buy more driver protection per euro than raising the penalty λ? And does training on the *real* risk (RiskAware-ACN) beat training on the synthetic rule (RiskAware p0.2)?

No safety layer here: these are the trained policies alone (the layer is `reports/p5-safety-layer/` Section 4).

## Files
| File | Content |
|---|---|
| `acn1/tradeoff.csv`, `acn0.5/tradeoff.csv` | per agent and λ: money per day and % of early leavers below 70 % (mean, 95 % CI over 10 seeds), plus the 3 references at each λ |
| `acn1/dominance.csv`, `acn0.5/dominance.csv` | every agent against every agent listed before it, every pair of λ points (27 tests per world). Each row: difference in money and in % below 70 %, Welch t-test p values, Holm-corrected over the whole table, and `better_on_both` |
| `acn1/tradeoff.png`, `acn0.5/tradeoff.png` | the curves |

```bash
# references (one deterministic run per λ, ~1.5 min each)
for l in 500 1000 2000; do
  python scripts/evaluate_optimum.py --config configs/experiments/p4_arrival.yaml \
    --p-early --acn-scale 0.5 1 --set env.reward_kwargs.lambda_dep=$l
done
for s in 1 0.5; do
  python scripts/make_tradeoff.py \
    --agent "PPO-Trusting=results/*_p4-arrival-lam{lam}-trusting_s?" \
    --agent "RiskAware p0.2=results/*_p4-arrival-lam{lam}-riskaware-p0.2_s?" \
    --agent "RiskAware-ACN=results/*_p4-arrival-lam{lam}-riskaware-acn_s?" \
    --lambdas 500 1000 2000 --optimum "results/*_optimum-test-lamdep{lam}-arrivaltarget-acn" \
    --acn-scale $s --out reports/p6-acn-tradeoff/acn$s
done
```

## Results (ACN 1×, mean ± 95 % CI over 10 seeds)

| Agent | λ | Money (€/day) | Early leavers below 70 % |
|---|---|---|---|
| PPO-Trusting | 500 | −30.5 ± 0.5 | 35.5 ± 2.0 % |
| PPO-Trusting | 1000 | −35.3 ± 0.6 | 30.7 ± 1.8 % |
| PPO-Trusting | 2000 | −41.0 ± 1.4 | 29.1 ± 3.7 % |
| RiskAware p0.2 | 500 | −33.3 ± 0.5 | 23.0 ± 1.5 % |
| RiskAware p0.2 | 1000 | −39.6 ± 1.1 | 18.2 ± 1.2 % |
| RiskAware p0.2 | 2000 | −47.5 ± 1.2 | 14.8 ± 1.3 % |
| **RiskAware-ACN** | 500 | **−37.6 ± 0.4** | **14.6 ± 1.2 %** |
| **RiskAware-ACN** | 1000 | **−46.2 ± 1.4** | **10.9 ± 0.7 %** |
| **RiskAware-ACN** | 2000 | **−55.0 ± 1.5** | **8.8 ± 0.6 %** |
| AFAP-target (rule) | any | −47.1 | 4.9 % |
| Optimum-real (knows real departures) | 500 / 1000 / 2000 | −24.1 / −26.2 / −27.2 | 4.9 % |
| Optimum-announced (trusts announcements) | 500 / 1000 / 2000 | −23.2 / −25.0 / −25.9 | 32.4 / 31.1 / 31.1 % |

4.9 % is the physical floor: these drivers leave too soon to reach 70 % even at full power, so even the perfect planner strands them.

## Conclusions
- **Raising λ alone barely protects drivers when the agent does not expect early departures.** PPO-Trusting pays 10.5 € per day more from λ 500 to λ 2000 and still strands 29 % of early leavers (from 35 %). Its curve flattens: a higher penalty cannot teach it a risk it never sees in training.
- **Training with early departures moves the whole curve, and training on the real risk moves it further.** Holm-corrected Welch tests (`acn1/dominance.csv`) find these points better on both money and protection:
  - RiskAware-ACN at λ 500 vs Trusting at λ 2000: 3.4 € per day cheaper and 14.5 points fewer stranded early leavers;
  - RiskAware-ACN at λ 500 vs RiskAware p0.2 at λ 1000: 2.1 € cheaper and 3.6 points fewer;
  - RiskAware p0.2 at λ 500 vs Trusting at λ 1000 and at λ 2000.
  - The ACN 0.5× world gives the same picture, plus 2 more such wins (`acn0.5/dominance.csv`).
- **Without a safety layer, no PPO variant reaches the simple rule's protection.** The safest one, RiskAware-ACN at λ 2000, still strands 8.8 % (AFAP-target 4.9 %) and costs 7.9 € per day more than AFAP-target. At λ 1000 it costs about the same as AFAP-target (−46.2 vs −47.1) with twice the stranded drivers. So on real departures, AFAP-target is better than every PPO point whose protection is close to its own.
- **The cheap route to full protection is the test-time safety layer, not a bigger λ.** RiskAware p0.2 (λ 500) plus the layer (deadline at 0.1 of the stay) reaches the 4.9 % floor at −45.2 € per day (`reports/p5-safety-layer/` Section 4). That is cheaper than RiskAware-ACN at λ 1000 (−46.2), which strands 10.9 %.
- **The perfect planner shows how much is left:** Optimum-real protects as well as AFAP-target at −24 to −27 € per day, about 20 € per day better than any protected PPO point. Knowing the real departures would be worth about that much. The remaining gap is a forecasting problem (who leaves early), not a charging problem.

**Answer:** on real departures, training with early departures buys much more protection per euro than raising λ, and training on the real risk buys the most. But the trained policy alone does not reach the rule's protection; the safety layer does, at a small saving over the rule.
