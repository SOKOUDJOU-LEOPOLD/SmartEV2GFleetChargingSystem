**Test world: synthetic 0%**

| Agent | Score per day | Money (€/day) | V2G discharged (kWh/day) | Early leavers below 70 % (%) |
|---|---|---|---|---|
| PPO-Trusting | -42.9 ± 1.1 | -35.2 ± 0.6 | 206 ± 6 | — |
| RiskAware p0.2 | -45.3 ± 1.0 | -34.9 ± 0.7 | 184 ± 5 | — |
| RiskAware-ACN | -47.3 ± 0.7 | -37.2 ± 0.7 | 164 ± 5 | — |
| Oracle-ACN | -45.0 ± 2.0 | -35.2 ± 1.2 | 205 ± 6 | — |
| AFAP-target (reference) | -48.2 | -47.9 | 0 | — |
| Optimum-announced (reference) | -24.0 | -21.8 | 320 | — |
| Optimum-real (reference) | -24.0 | -21.8 | 320 | — |

**Test world: synthetic 5%**

| Agent | Score per day | Money (€/day) | V2G discharged (kWh/day) | Early leavers below 70 % (%) |
|---|---|---|---|---|
| PPO-Trusting | -47.7 ± 1.4 | -34.9 ± 0.6 | 202 ± 6 | 23.3 ± 5.1 |
| RiskAware p0.2 | -46.2 ± 0.9 | -35.2 ± 0.7 | 178 ± 5 | 8.4 ± 2.4 |
| RiskAware-ACN | -48.3 ± 0.8 | -37.8 ± 0.7 | 158 ± 4 | 5.5 ± 2.7 |
| Oracle-ACN | -43.8 ± 1.0 | -35.3 ± 1.2 | 201 ± 6 | 1.8 ± 0.8 |

**Test world: synthetic 10%**

| Agent | Score per day | Money (€/day) | V2G discharged (kWh/day) | Early leavers below 70 % (%) |
|---|---|---|---|---|
| PPO-Trusting | -52.1 ± 1.2 | -34.5 ± 0.6 | 198 ± 6 | 23.9 ± 2.5 |
| RiskAware p0.2 | -47.3 ± 0.8 | -35.4 ± 0.7 | 172 ± 5 | 8.3 ± 1.8 |
| RiskAware-ACN | -49.1 ± 0.8 | -38.3 ± 0.7 | 151 ± 4 | 6.1 ± 1.9 |
| Oracle-ACN | -43.3 ± 1.0 | -35.1 ± 1.2 | 196 ± 6 | 1.9 ± 0.9 |

**Test world: synthetic 20%**

| Agent | Score per day | Money (€/day) | V2G discharged (kWh/day) | Early leavers below 70 % (%) |
|---|---|---|---|---|
| PPO-Trusting | -60.5 ± 2.9 | -33.4 ± 0.7 | 195 ± 6 | 26.0 ± 2.3 |
| RiskAware p0.2 | -50.0 ± 1.0 | -35.3 ± 0.7 | 167 ± 5 | 11.9 ± 1.9 |
| RiskAware-ACN | -50.5 ± 0.9 | -38.9 ± 0.8 | 144 ± 4 | 6.7 ± 1.9 |
| Oracle-ACN | -43.6 ± 1.2 | -35.2 ± 1.2 | 192 ± 6 | 2.7 ± 0.8 |
| AFAP-target (reference) | -48.4 | -47.9 | 0 | 0.6 |
| Optimum-announced (reference) | -49.3 | -25.5 | 289 | 21.7 |
| Optimum-real (reference) | -25.8 | -23.5 | 300 | 0.6 |

**Test world: ACN 0.5×**

| Agent | Score per day | Money (€/day) | V2G discharged (kWh/day) | Early leavers below 70 % (%) |
|---|---|---|---|---|
| PPO-Trusting | -70.5 ± 2.8 | -33.1 ± 0.7 | 196 ± 6 | 35.9 ± 2.6 |
| RiskAware p0.2 | -56.0 ± 1.3 | -34.4 ± 0.7 | 170 ± 5 | 22.4 ± 2.1 |
| RiskAware-ACN | -53.2 ± 0.9 | -37.4 ± 0.6 | 148 ± 4 | 14.1 ± 1.3 |
| Oracle-ACN | -45.1 ± 1.1 | -35.0 ± 1.2 | 191 ± 6 | 6.9 ± 1.5 |
| AFAP-target (reference) | -49.9 | -47.6 | 0 | 4.5 |
| Optimum-announced (reference) | -64.9 | -23.2 | 294 | 33.1 |
| Optimum-real (reference) | -27.2 | -23.1 | 296 | 4.5 |

**Test world: ACN 1×**

| Agent | Score per day | Money (€/day) | V2G discharged (kWh/day) | Early leavers below 70 % (%) |
|---|---|---|---|---|
| PPO-Trusting | -103.1 ± 5.8 | -30.5 ± 0.6 | 190 ± 5 | 36.0 ± 2.6 |
| RiskAware p0.2 | -73.6 ± 2.9 | -33.3 ± 0.5 | 159 ± 4 | 23.1 ± 1.3 |
| RiskAware-ACN | -60.7 ± 1.3 | -37.3 ± 0.8 | 136 ± 3 | 14.8 ± 0.9 |
| Oracle-ACN | -47.7 ± 1.1 | -35.0 ± 1.1 | 180 ± 6 | 7.3 ± 1.0 |
| AFAP-target (reference) | -52.1 | -47.1 | 0 | 4.9 |
| Optimum-announced (reference) | -106.0 | -23.2 | 273 | 32.4 |
| Optimum-real (reference) | -31.1 | -24.1 | 278 | 4.9 |
