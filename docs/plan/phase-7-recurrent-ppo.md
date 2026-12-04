# Phase 7 — Stretch: Does Memory Help? (PPO vs RecurrentPPO)

**Goal:** test whether a policy with memory (LSTM) can infer hidden departure risk from history.

**Status:** ⚪ Blocked by the Deliverable 1 gate · **Milestone tag:** `v2.0-stretch`

## Branches
| Branch | Content |
|---|---|
| `<name>/feat/p7-risk-conditions` | Time-of-day and hidden-daily-risk departure models |
| `<name>/feat/p7-recurrent-ppo` | RecurrentPPO training/eval support |
| `<name>/exp/p7-memory-grid` | Experiments |

## Tasks
- [ ] **Condition A — time-of-day risk** `p_early(t)` (from ACN-Data): clock is in the observation ⇒ memory should *not* help (control)
- [ ] **Condition B — hidden daily risk level**: each day secretly "low" or "high" early-departure rate; inferable from cars that disappeared early ⇒ memory *should* help
- [ ] sb3-contrib `RecurrentPPO("MlpLstmPolicy")`; evaluation must pass `lstm_states` and `episode_start` to `predict()`
- [ ] Cheap-memory control: PPO with frame stacking (last k observations)
- [ ] Tune LSTM size and sequence length (Ni et al. 2022: history length matters)
- [ ] Re-run CPU vs GPU timing test (LSTM is larger; GPU may win)
- [ ] Same seeds, metrics and logging as Deliverable 1
- [ ] Write-up section in `reports/stretch/`

## Exit criteria
- Clear answer on whether memory helps in Condition B but not in A.

## Optional later extensions
- Constrained RL (Lagrangian PPO) instead of a fixed λ (Chen & Shi 2022)
- Battery degradation in the reward

## Follow-ups from Phases 5–6
Open questions the Deliverable 1 and ACN results left (Phase 5 "decide next steps", [`reports/p6-acn-tradeoff/`](../../reports/p6-acn-tradeoff/README.md)):
- [ ] **Why did the plug-in time observation hurt?** (−5.8 ± 2.9 score/day on ACN 1×, 0/10 seeds, same protection, 5 €/day more expensive; sweep `p6-acn-arrival`). Check before adding more inputs (e.g. memory): input scale after normalisation, the warm start never using the new input, slower learning with a larger observation
- [ ] **Cautious warm-start teacher**: imitate a cautious rule instead of Optimum-announced, so PPO starts from AFAP-like protection (aim: reach AFAP-target's 4.9 % without the test-time layer)
- [ ] **Train with the safety layer on** (the layer is test-time only so far, [`reports/p5-safety-layer/`](../../reports/p5-safety-layer/README.md)): does PPO learn to trade better when the layer guards the drivers?
