**ACN 1×, λ 500** (AFAP-target: score -52.1, money -47.1 €/day, early leavers below 70 % 4.9 %)

| Agent | Layer | Score | Money (€/day) | Early leavers below 70 % | Overload penalty | Seeds beating AFAP-target |
|---|---|---|---|---|---|---|
| PPO-Trusting | none | -100.0 ± 4.8 | -30.5 | 35.5 | 0.6 | 0/10 |
| PPO-Trusting | d0.5-cap0.03 | -71.9 ± 3.2 | -37.5 | 16.7 | 7.5 | 0/10 |
| PPO-Trusting | d0.3-cap0.03 | -58.7 ± 1.6 | -42.1 | 9.9 | 7.0 | 0/10 |
| PPO-Trusting | d0.2-cap0.03 | -52.6 ± 0.5 | -44.2 | 7.0 | 2.2 | 3/10 |
| PPO-Trusting | d0.1-cap0.03 | -50.4 ± 0.1 | -45.3 | 4.9 | 0.1 | 10/10 |
| PPO-Trusting | d0.1-cap0.1 | -50.8 ± 0.3 | -45.4 | 4.9 | 0.4 | 10/10 |
| PPO-Trusting | d0.1-cap0.2 | -51.9 ± 0.5 | -45.9 | 4.9 | 1.0 | 7/10 |
| PPO-Trusting | d0.1 | -51.9 ± 0.5 | -45.9 | 4.9 | 1.0 | 7/10 |
| PPO-Trusting | risk0.05-cap0.03 | -58.4 ± 1.9 | -42.2 | 9.1 | 7.1 | 0/10 |
| PPO-Trusting | risk0.03-cap0.03 | -51.7 ± 0.3 | -44.6 | 6.2 | 1.5 | 7/10 |
| PPO-Trusting | risk0.02-cap0.03 | -50.3 ± 0.1 | -45.2 | 5.0 | 0.0 | 10/10 |
| RiskAware p0.2 | none | -72.7 ± 3.1 | -33.3 | 23.0 | 0.8 | 0/10 |
| RiskAware p0.2 | d0.5-cap0.03 | -60.1 ± 1.7 | -38.8 | 13.5 | 1.5 | 0/10 |
| RiskAware p0.2 | d0.3-cap0.03 | -55.6 ± 1.7 | -42.3 | 8.9 | 4.6 | 0/10 |
| RiskAware p0.2 | d0.2-cap0.03 | -52.3 ± 0.4 | -44.2 | 6.6 | 2.1 | 4/10 |
| RiskAware p0.2 | d0.1-cap0.03 | -50.3 ± 0.1 | -45.2 | 4.9 | 0.1 | 10/10 |
| RiskAware p0.2 | d0.1-cap0.1 | -50.7 ± 0.1 | -45.3 | 4.9 | 0.4 | 10/10 |
| RiskAware p0.2 | d0.1-cap0.2 | -51.8 ± 0.4 | -45.9 | 4.9 | 0.8 | 7/10 |
| RiskAware p0.2 | d0.1 | -51.8 ± 0.4 | -45.9 | 4.9 | 0.8 | 7/10 |
| RiskAware p0.2 | risk0.05-cap0.03 | -56.0 ± 1.9 | -42.4 | 8.4 | 5.3 | 0/10 |
| RiskAware p0.2 | risk0.03-cap0.03 | -51.4 ± 0.2 | -44.5 | 6.1 | 1.3 | 10/10 |
| RiskAware p0.2 | risk0.02-cap0.03 | -50.2 ± 0.1 | -45.1 | 5.0 | 0.0 | 10/10 |

**ACN 1×, λ 1000** (AFAP-target: score -57.1, money -47.1 €/day, early leavers below 70 % 4.9 %)

| Agent | Layer | Score | Money (€/day) | Early leavers below 70 % | Overload penalty | Seeds beating AFAP-target |
|---|---|---|---|---|---|---|
| PPO-Trusting | none | -150.5 ± 7.5 | -35.2 | 30.7 | 1.0 | 0/10 |
| PPO-Trusting | d0.5-cap0.03 | -94.7 ± 1.4 | -38.4 | 16.3 | 4.3 | 0/10 |
| PPO-Trusting | d0.3-cap0.03 | -68.7 ± 1.1 | -42.7 | 9.8 | 6.4 | 0/10 |
| PPO-Trusting | d0.2-cap0.03 | -59.5 ± 0.6 | -44.8 | 6.8 | 2.3 | 0/10 |
| PPO-Trusting | d0.1-cap0.03 | -56.0 ± 0.2 | -45.8 | 4.9 | 0.1 | 10/10 |
| PPO-Trusting | d0.1-cap0.1 | -57.3 ± 0.5 | -46.7 | 4.9 | 0.5 | 5/10 |
| PPO-Trusting | d0.1-cap0.2 | -59.9 ± 1.7 | -48.3 | 4.9 | 1.5 | 0/10 |
| PPO-Trusting | d0.1 | -59.9 ± 1.7 | -48.3 | 4.9 | 1.5 | 0/10 |
| PPO-Trusting | risk0.05-cap0.03 | -68.1 ± 0.9 | -42.8 | 9.3 | 7.1 | 0/10 |
| PPO-Trusting | risk0.03-cap0.03 | -57.8 ± 0.4 | -45.1 | 6.1 | 1.5 | 1/10 |
| PPO-Trusting | risk0.02-cap0.03 | -56.0 ± 0.1 | -45.8 | 5.0 | 0.0 | 10/10 |
| RiskAware p0.2 | none | -95.2 ± 4.3 | -39.6 | 18.2 | 0.3 | 0/10 |
| RiskAware p0.2 | d0.5-cap0.03 | -75.7 ± 2.4 | -40.2 | 12.7 | 0.9 | 0/10 |
| RiskAware p0.2 | d0.3-cap0.03 | -62.6 ± 1.7 | -43.2 | 8.6 | 3.1 | 0/10 |
| RiskAware p0.2 | d0.2-cap0.03 | -58.7 ± 0.5 | -44.9 | 6.5 | 2.0 | 0/10 |
| RiskAware p0.2 | d0.1-cap0.03 | -56.0 ± 0.2 | -45.8 | 4.9 | 0.1 | 10/10 |
| RiskAware p0.2 | d0.1-cap0.1 | -57.6 ± 0.5 | -47.1 | 4.9 | 0.5 | 2/10 |
| RiskAware p0.2 | d0.1-cap0.2 | -60.4 ± 0.9 | -49.1 | 4.9 | 1.2 | 0/10 |
| RiskAware p0.2 | d0.1 | -60.4 ± 0.9 | -49.1 | 4.9 | 1.2 | 0/10 |
| RiskAware p0.2 | risk0.05-cap0.03 | -61.8 ± 1.7 | -43.3 | 8.2 | 3.2 | 0/10 |
| RiskAware p0.2 | risk0.03-cap0.03 | -57.4 ± 0.4 | -45.2 | 5.9 | 1.3 | 2/10 |
| RiskAware p0.2 | risk0.02-cap0.03 | -56.0 ± 0.1 | -45.8 | 5.0 | 0.0 | 10/10 |

**ACN 0.5×, λ 500** (AFAP-target: score -49.9, money -47.6 €/day, early leavers below 70 % 4.5 %)

| Agent | Layer | Score | Money (€/day) | Early leavers below 70 % | Overload penalty | Seeds beating AFAP-target |
|---|---|---|---|---|---|---|
| PPO-Trusting | none | -69.0 ± 2.8 | -32.9 | 35.7 | 1.0 | 0/10 |
| PPO-Trusting | d0.5-cap0.03 | -61.2 ± 3.5 | -38.9 | 16.7 | 10.9 | 0/10 |
| PPO-Trusting | d0.3-cap0.03 | -55.0 ± 1.8 | -42.6 | 10.9 | 7.2 | 0/10 |
| PPO-Trusting | d0.2-cap0.03 | -50.1 ± 0.6 | -44.5 | 8.1 | 2.5 | 3/10 |
| PPO-Trusting | d0.1-cap0.03 | -48.0 ± 0.2 | -45.5 | 4.5 | 0.4 | 10/10 |
| PPO-Trusting | d0.1-cap0.1 | -48.2 ± 0.4 | -45.3 | 4.5 | 0.7 | 10/10 |
| PPO-Trusting | d0.1-cap0.2 | -49.0 ± 0.6 | -45.6 | 4.5 | 1.3 | 9/10 |
| PPO-Trusting | d0.1 | -49.0 ± 0.6 | -45.6 | 4.5 | 1.3 | 9/10 |
| PPO-Trusting | risk0.05-cap0.03 | -54.8 ± 1.9 | -42.7 | 10.2 | 7.2 | 0/10 |
| PPO-Trusting | risk0.03-cap0.03 | -49.0 ± 0.3 | -44.8 | 6.8 | 1.6 | 10/10 |
| PPO-Trusting | risk0.02-cap0.03 | -47.9 ± 0.2 | -45.5 | 4.7 | 0.4 | 10/10 |
| RiskAware p0.2 | none | -55.9 ± 2.0 | -34.4 | 22.8 | 1.9 | 0/10 |
| RiskAware p0.2 | d0.5-cap0.03 | -51.1 ± 2.1 | -40.0 | 12.7 | 3.5 | 3/10 |
| RiskAware p0.2 | d0.3-cap0.03 | -52.0 ± 1.7 | -42.8 | 9.6 | 4.7 | 1/10 |
| RiskAware p0.2 | d0.2-cap0.03 | -49.6 ± 0.4 | -44.5 | 7.4 | 2.2 | 8/10 |
| RiskAware p0.2 | d0.1-cap0.03 | -47.9 ± 0.1 | -45.4 | 4.5 | 0.4 | 10/10 |
| RiskAware p0.2 | d0.1-cap0.1 | -48.0 ± 0.2 | -45.2 | 4.5 | 0.7 | 10/10 |
| RiskAware p0.2 | d0.1-cap0.2 | -48.8 ± 0.5 | -45.5 | 4.5 | 1.2 | 9/10 |
| RiskAware p0.2 | d0.1 | -48.8 ± 0.5 | -45.5 | 4.5 | 1.2 | 9/10 |
| RiskAware p0.2 | risk0.05-cap0.03 | -52.6 ± 1.9 | -42.8 | 8.9 | 5.5 | 1/10 |
| RiskAware p0.2 | risk0.03-cap0.03 | -48.6 ± 0.3 | -44.8 | 6.5 | 1.4 | 10/10 |
| RiskAware p0.2 | risk0.02-cap0.03 | -47.8 ± 0.1 | -45.4 | 4.7 | 0.4 | 10/10 |

**ACN 0.5×, λ 1000** (AFAP-target: score -52.0, money -47.6 €/day, early leavers below 70 % 4.5 %)

| Agent | Layer | Score | Money (€/day) | Early leavers below 70 % | Overload penalty | Seeds beating AFAP-target |
|---|---|---|---|---|---|---|
| PPO-Trusting | none | -95.0 ± 3.1 | -37.8 | 30.4 | 1.3 | 0/10 |
| PPO-Trusting | d0.5-cap0.03 | -68.7 ± 1.0 | -39.8 | 16.2 | 6.9 | 0/10 |
| PPO-Trusting | d0.3-cap0.03 | -60.4 ± 1.1 | -43.3 | 10.7 | 6.6 | 0/10 |
| PPO-Trusting | d0.2-cap0.03 | -53.9 ± 0.7 | -45.1 | 7.7 | 2.5 | 0/10 |
| PPO-Trusting | d0.1-cap0.03 | -50.7 ± 0.1 | -46.2 | 4.5 | 0.4 | 10/10 |
| PPO-Trusting | d0.1-cap0.1 | -51.8 ± 0.5 | -46.8 | 4.5 | 0.9 | 6/10 |
| PPO-Trusting | d0.1-cap0.2 | -54.3 ± 1.7 | -48.3 | 4.5 | 1.8 | 2/10 |
| PPO-Trusting | d0.1 | -54.3 ± 1.7 | -48.3 | 4.5 | 1.8 | 2/10 |
| PPO-Trusting | risk0.05-cap0.03 | -60.4 ± 0.9 | -43.4 | 10.2 | 7.2 | 0/10 |
| PPO-Trusting | risk0.03-cap0.03 | -52.1 ± 0.4 | -45.5 | 6.5 | 1.5 | 4/10 |
| PPO-Trusting | risk0.02-cap0.03 | -50.7 ± 0.1 | -46.1 | 4.7 | 0.4 | 10/10 |
| RiskAware p0.2 | none | -67.3 ± 3.1 | -41.1 | 17.7 | 1.1 | 0/10 |
| RiskAware p0.2 | d0.5-cap0.03 | -55.2 ± 1.6 | -41.4 | 11.4 | 1.6 | 1/10 |
| RiskAware p0.2 | d0.3-cap0.03 | -54.9 ± 1.6 | -43.7 | 9.1 | 3.1 | 2/10 |
| RiskAware p0.2 | d0.2-cap0.03 | -53.2 ± 0.5 | -45.2 | 7.1 | 2.2 | 0/10 |
| RiskAware p0.2 | d0.1-cap0.03 | -50.7 ± 0.2 | -46.1 | 4.5 | 0.4 | 10/10 |
| RiskAware p0.2 | d0.1-cap0.1 | -52.2 ± 0.6 | -47.2 | 4.5 | 0.9 | 6/10 |
| RiskAware p0.2 | d0.1-cap0.2 | -54.8 ± 1.0 | -49.0 | 4.5 | 1.6 | 0/10 |
| RiskAware p0.2 | d0.1 | -54.8 ± 1.0 | -49.0 | 4.5 | 1.6 | 0/10 |
| RiskAware p0.2 | risk0.05-cap0.03 | -54.5 ± 1.5 | -43.8 | 8.6 | 3.3 | 2/10 |
| RiskAware p0.2 | risk0.03-cap0.03 | -51.8 ± 0.3 | -45.5 | 6.2 | 1.3 | 6/10 |
| RiskAware p0.2 | risk0.02-cap0.03 | -50.7 ± 0.2 | -46.1 | 4.7 | 0.4 | 10/10 |

**synthetic 20%, λ 500** (AFAP-target: score -48.4, money -47.9 €/day, early leavers below 70 % 0.6 %)

| Agent | Layer | Score | Money (€/day) | Early leavers below 70 % | Overload penalty | Seeds beating AFAP-target |
|---|---|---|---|---|---|---|
| PPO-Trusting | none | -60.5 ± 3.1 | -33.5 | 25.7 | 1.2 | 0/10 |
| PPO-Trusting | d0.5-cap0.03 | -53.6 ± 3.4 | -40.1 | 0.6 | 13.3 | 2/10 |
| PPO-Trusting | d0.3-cap0.03 | -52.3 ± 2.2 | -43.3 | 0.6 | 8.8 | 1/10 |
| PPO-Trusting | d0.2-cap0.03 | -48.4 ± 0.7 | -45.1 | 0.6 | 3.2 | 4/10 |
| PPO-Trusting | d0.1-cap0.03 | -46.5 ± 0.2 | -45.9 | 0.6 | 0.4 | 10/10 |
| PPO-Trusting | d0.1-cap0.1 | -47.1 ± 0.4 | -46.0 | 0.6 | 0.9 | 10/10 |
| PPO-Trusting | d0.1-cap0.2 | -48.5 ± 0.5 | -46.7 | 0.6 | 1.6 | 4/10 |
| PPO-Trusting | d0.1 | -48.5 ± 0.5 | -46.7 | 0.6 | 1.6 | 4/10 |
| PPO-Trusting | risk0.05-cap0.03 | -52.5 ± 2.4 | -43.4 | 0.6 | 8.9 | 1/10 |
| PPO-Trusting | risk0.03-cap0.03 | -47.6 ± 0.5 | -45.3 | 0.6 | 2.2 | 8/10 |
| PPO-Trusting | risk0.02-cap0.03 | -46.4 ± 0.1 | -45.8 | 0.6 | 0.4 | 10/10 |
| RiskAware p0.2 | none | -50.3 ± 2.1 | -35.3 | 11.8 | 2.0 | 3/10 |
| RiskAware p0.2 | d0.5-cap0.03 | -44.8 ± 1.8 | -40.9 | 0.6 | 3.7 | 9/10 |
| RiskAware p0.2 | d0.3-cap0.03 | -49.8 ± 2.1 | -43.4 | 0.6 | 6.1 | 5/10 |
| RiskAware p0.2 | d0.2-cap0.03 | -47.9 ± 0.4 | -45.0 | 0.6 | 2.8 | 8/10 |
| RiskAware p0.2 | d0.1-cap0.03 | -46.3 ± 0.1 | -45.8 | 0.6 | 0.4 | 10/10 |
| RiskAware p0.2 | d0.1-cap0.1 | -46.9 ± 0.3 | -45.9 | 0.6 | 0.9 | 10/10 |
| RiskAware p0.2 | d0.1-cap0.2 | -48.1 ± 0.5 | -46.5 | 0.6 | 1.4 | 7/10 |
| RiskAware p0.2 | d0.1 | -48.1 ± 0.5 | -46.5 | 0.6 | 1.4 | 7/10 |
| RiskAware p0.2 | risk0.05-cap0.03 | -50.6 ± 2.3 | -43.5 | 0.6 | 6.9 | 2/10 |
| RiskAware p0.2 | risk0.03-cap0.03 | -47.2 ± 0.4 | -45.2 | 0.6 | 1.8 | 10/10 |
| RiskAware p0.2 | risk0.02-cap0.03 | -46.3 ± 0.1 | -45.7 | 0.6 | 0.4 | 10/10 |

**synthetic 20%, λ 1000** (AFAP-target: score -48.5, money -47.9 €/day, early leavers below 70 % 0.6 %)

| Agent | Layer | Score | Money (€/day) | Early leavers below 70 % | Overload penalty | Seeds beating AFAP-target |
|---|---|---|---|---|---|---|
| PPO-Trusting | none | -74.2 ± 3.2 | -38.3 | 20.6 | 1.7 | 0/10 |
| PPO-Trusting | d0.5-cap0.03 | -50.7 ± 2.8 | -40.9 | 0.6 | 9.4 | 2/10 |
| PPO-Trusting | d0.3-cap0.03 | -52.0 ± 0.7 | -44.0 | 0.6 | 7.6 | 0/10 |
| PPO-Trusting | d0.2-cap0.03 | -49.1 ± 0.6 | -45.7 | 0.6 | 3.1 | 2/10 |
| PPO-Trusting | d0.1-cap0.03 | -47.2 ± 0.2 | -46.5 | 0.6 | 0.4 | 10/10 |
| PPO-Trusting | d0.1-cap0.1 | -48.8 ± 0.6 | -47.4 | 0.6 | 1.0 | 5/10 |
| PPO-Trusting | d0.1-cap0.2 | -51.7 ± 1.9 | -49.3 | 0.6 | 2.0 | 0/10 |
| PPO-Trusting | d0.1 | -51.7 ± 1.9 | -49.3 | 0.6 | 2.0 | 0/10 |
| PPO-Trusting | risk0.05-cap0.03 | -53.0 ± 0.8 | -44.0 | 0.6 | 8.6 | 0/10 |
| PPO-Trusting | risk0.03-cap0.03 | -48.3 ± 0.6 | -45.9 | 0.6 | 2.1 | 6/10 |
| PPO-Trusting | risk0.02-cap0.03 | -47.2 ± 0.2 | -46.4 | 0.6 | 0.5 | 10/10 |
| RiskAware p0.2 | none | -57.4 ± 2.2 | -42.1 | 7.7 | 1.1 | 0/10 |
| RiskAware p0.2 | d0.5-cap0.03 | -44.3 ± 0.9 | -42.2 | 0.6 | 1.7 | 10/10 |
| RiskAware p0.2 | d0.3-cap0.03 | -48.3 ± 1.1 | -44.3 | 0.6 | 3.6 | 5/10 |
| RiskAware p0.2 | d0.2-cap0.03 | -49.0 ± 0.5 | -45.7 | 0.6 | 2.9 | 2/10 |
| RiskAware p0.2 | d0.1-cap0.03 | -47.3 ± 0.2 | -46.5 | 0.6 | 0.4 | 10/10 |
| RiskAware p0.2 | d0.1-cap0.1 | -49.1 ± 0.6 | -47.8 | 0.6 | 0.9 | 2/10 |
| RiskAware p0.2 | d0.1-cap0.2 | -52.3 ± 1.1 | -50.2 | 0.6 | 1.7 | 0/10 |
| RiskAware p0.2 | d0.1 | -52.3 ± 1.1 | -50.2 | 0.6 | 1.7 | 0/10 |
| RiskAware p0.2 | risk0.05-cap0.03 | -48.5 ± 1.1 | -44.4 | 0.6 | 3.8 | 6/10 |
| RiskAware p0.2 | risk0.03-cap0.03 | -48.1 ± 0.5 | -45.9 | 0.6 | 1.8 | 8/10 |
| RiskAware p0.2 | risk0.02-cap0.03 | -47.2 ± 0.2 | -46.4 | 0.6 | 0.5 | 10/10 |

**synthetic 0%, λ 500** (AFAP-target: score -48.2, money -47.9 €/day, early leavers below 70 % nan %)

| Agent | Layer | Score | Money (€/day) | Early leavers below 70 % | Overload penalty | Seeds beating AFAP-target |
|---|---|---|---|---|---|---|
| PPO-Trusting | none | -43.3 ± 1.1 | -34.9 | — | 1.4 | 10/10 |
| PPO-Trusting | d0.5-cap0.03 | -53.1 ± 3.4 | -39.8 | — | 13.3 | 3/10 |
| PPO-Trusting | d0.3-cap0.03 | -51.8 ± 2.2 | -43.0 | — | 8.8 | 1/10 |
| PPO-Trusting | d0.2-cap0.03 | -47.9 ± 0.8 | -44.8 | — | 3.2 | 6/10 |
| PPO-Trusting | d0.1-cap0.03 | -46.0 ± 0.2 | -45.6 | — | 0.4 | 10/10 |
| PPO-Trusting | d0.1-cap0.1 | -46.0 ± 0.5 | -45.1 | — | 0.9 | 10/10 |
| PPO-Trusting | d0.1-cap0.2 | -46.7 ± 0.7 | -45.2 | — | 1.6 | 9/10 |
| PPO-Trusting | d0.1 | -46.7 ± 0.7 | -45.2 | — | 1.6 | 9/10 |
| PPO-Trusting | risk0.05-cap0.03 | -52.0 ± 2.4 | -43.1 | — | 8.9 | 1/10 |
| PPO-Trusting | risk0.03-cap0.03 | -47.2 ± 0.5 | -45.0 | — | 2.2 | 9/10 |
| PPO-Trusting | risk0.02-cap0.03 | -46.0 ± 0.2 | -45.5 | — | 0.4 | 10/10 |
| RiskAware p0.2 | none | -45.6 ± 1.8 | -34.8 | — | 2.7 | 9/10 |
| RiskAware p0.2 | d0.5-cap0.03 | -44.3 ± 1.7 | -40.6 | — | 3.7 | 9/10 |
| RiskAware p0.2 | d0.3-cap0.03 | -49.2 ± 2.1 | -43.1 | — | 6.1 | 5/10 |
| RiskAware p0.2 | d0.2-cap0.03 | -47.4 ± 0.4 | -44.6 | — | 2.8 | 9/10 |
| RiskAware p0.2 | d0.1-cap0.03 | -45.8 ± 0.1 | -45.4 | — | 0.4 | 10/10 |
| RiskAware p0.2 | d0.1-cap0.1 | -45.7 ± 0.3 | -44.8 | — | 0.9 | 10/10 |
| RiskAware p0.2 | d0.1-cap0.2 | -46.1 ± 0.6 | -44.8 | — | 1.4 | 10/10 |
| RiskAware p0.2 | d0.1 | -46.1 ± 0.6 | -44.8 | — | 1.4 | 10/10 |
| RiskAware p0.2 | risk0.05-cap0.03 | -50.1 ± 2.3 | -43.2 | — | 6.9 | 3/10 |
| RiskAware p0.2 | risk0.03-cap0.03 | -46.7 ± 0.4 | -44.9 | — | 1.8 | 10/10 |
| RiskAware p0.2 | risk0.02-cap0.03 | -45.8 ± 0.1 | -45.4 | — | 0.4 | 10/10 |

**synthetic 0%, λ 1000** (AFAP-target: score -48.2, money -47.9 €/day, early leavers below 70 % nan %)

| Agent | Layer | Score | Money (€/day) | Early leavers below 70 % | Overload penalty | Seeds beating AFAP-target |
|---|---|---|---|---|---|---|
| PPO-Trusting | none | -50.1 ± 4.4 | -40.1 | — | 3.2 | 4/10 |
| PPO-Trusting | d0.5-cap0.03 | -50.1 ± 2.8 | -40.7 | — | 9.4 | 3/10 |
| PPO-Trusting | d0.3-cap0.03 | -51.4 ± 0.7 | -43.8 | — | 7.6 | 0/10 |
| PPO-Trusting | d0.2-cap0.03 | -48.6 ± 0.7 | -45.5 | — | 3.1 | 4/10 |
| PPO-Trusting | d0.1-cap0.03 | -46.7 ± 0.2 | -46.3 | — | 0.4 | 10/10 |
| PPO-Trusting | d0.1-cap0.1 | -47.7 ± 0.5 | -46.7 | — | 1.0 | 7/10 |
| PPO-Trusting | d0.1-cap0.2 | -50.2 ± 1.7 | -48.1 | — | 2.0 | 3/10 |
| PPO-Trusting | d0.1 | -50.2 ± 1.7 | -48.1 | — | 2.0 | 3/10 |
| PPO-Trusting | risk0.05-cap0.03 | -52.4 ± 0.8 | -43.9 | — | 8.6 | 0/10 |
| PPO-Trusting | risk0.03-cap0.03 | -47.8 ± 0.6 | -45.7 | — | 2.1 | 7/10 |
| PPO-Trusting | risk0.02-cap0.03 | -46.7 ± 0.2 | -46.2 | — | 0.5 | 10/10 |
| RiskAware p0.2 | none | -51.2 ± 1.8 | -41.6 | — | 1.6 | 1/10 |
| RiskAware p0.2 | d0.5-cap0.03 | -43.6 ± 0.9 | -41.9 | — | 1.7 | 10/10 |
| RiskAware p0.2 | d0.3-cap0.03 | -47.6 ± 1.1 | -44.0 | — | 3.6 | 7/10 |
| RiskAware p0.2 | d0.2-cap0.03 | -48.3 ± 0.5 | -45.4 | — | 2.9 | 4/10 |
| RiskAware p0.2 | d0.1-cap0.03 | -46.6 ± 0.2 | -46.2 | — | 0.4 | 10/10 |
| RiskAware p0.2 | d0.1-cap0.1 | -47.7 ± 0.6 | -46.8 | — | 0.9 | 7/10 |
| RiskAware p0.2 | d0.1-cap0.2 | -50.1 ± 1.1 | -48.4 | — | 1.7 | 0/10 |
| RiskAware p0.2 | d0.1 | -50.1 ± 1.1 | -48.4 | — | 1.7 | 0/10 |
| RiskAware p0.2 | risk0.05-cap0.03 | -47.8 ± 1.1 | -44.0 | — | 3.8 | 6/10 |
| RiskAware p0.2 | risk0.03-cap0.03 | -47.4 ± 0.5 | -45.6 | — | 1.8 | 9/10 |
| RiskAware p0.2 | risk0.02-cap0.03 | -46.6 ± 0.2 | -46.1 | — | 0.5 | 10/10 |
