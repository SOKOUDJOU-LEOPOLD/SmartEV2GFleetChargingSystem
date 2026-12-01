**Test world: 0% of drivers leave early**

| λ_dep | Agent | Score per day (RL return) | Money (€/day) | V2G energy discharged (kWh/day) | All cars reaching the 80 % target (%) | Early leavers reaching the target (%) | Mean shortfall of early leavers (SoC) | Early leavers driving off below 70 % (%) |
|---|---|---|---|---|---|---|---|---|
| 200 | PPO-Trusting | -36.9 ± 1.0 | -24.8 ± 1.4 | 230 ± 7 | 19.6 ± 1.4 | — | — | — |
| 200 | RiskAware p0.2 | -36.8 ± 0.6 | -25.7 ± 0.7 | 213 ± 4 | 18.6 ± 1.2 | — | — | — |
| 500 | PPO-Trusting | -43.3 ± 1.1 | -34.9 ± 0.9 | 203 ± 5 | 46.9 ± 2.6 | — | — | — |
| 500 | RiskAware p0.2 | -45.6 ± 1.8 | -34.8 ± 0.6 | 186 ± 6 | 43.3 ± 1.8 | — | — | — |
| 500 | Oracle p0.2 | -42.3 ± 1.3 | -34.0 ± 1.5 | 206 ± 5 | 40.6 ± 3.1 | — | — | — |
| 1000 | PPO-Trusting | -50.1 ± 4.4 | -40.1 ± 0.7 | 185 ± 5 | 65.7 ± 1.6 | — | — | — |
| 1000 | RiskAware p0.2 | -51.2 ± 1.8 | -41.6 ± 1.1 | 159 ± 5 | 64.1 ± 1.8 | — | — | — |
| 2000 | PPO-Trusting | -54.8 ± 1.7 | -46.9 ± 1.1 | 167 ± 8 | 79.6 ± 2.3 | — | — | — |
| 2000 | RiskAware p0.2 | -59.0 ± 1.8 | -49.9 ± 1.1 | 130 ± 6 | 81.3 ± 1.3 | — | — | — |

**Test world: 20% of drivers leave early**

| λ_dep | Agent | Score per day (RL return) | Money (€/day) | V2G energy discharged (kWh/day) | All cars reaching the 80 % target (%) | Early leavers reaching the target (%) | Mean shortfall of early leavers (SoC) | Early leavers driving off below 70 % (%) |
|---|---|---|---|---|---|---|---|---|
| 200 | PPO-Trusting | -44.5 ± 1.6 | -24.2 ± 1.1 | 216 ± 7 | 23.7 ± 1.0 | 38.3 ± 3.9 | 0.080 ± 0.006 | 32.4 ± 2.9 |
| 200 | RiskAware p0.2 | -40.0 ± 0.8 | -26.5 ± 0.5 | 195 ± 4 | 24.0 ± 1.7 | 42.8 ± 3.7 | 0.052 ± 0.004 | 19.3 ± 1.6 |
| 500 | PPO-Trusting | -60.5 ± 3.1 | -33.5 ± 0.6 | 192 ± 5 | 45.2 ± 2.2 | 42.1 ± 4.0 | 0.064 ± 0.007 | 25.7 ± 2.1 |
| 500 | RiskAware p0.2 | -50.3 ± 2.1 | -35.3 ± 0.4 | 168 ± 5 | 45.3 ± 2.1 | 52.6 ± 4.5 | 0.033 ± 0.002 | 11.8 ± 1.0 |
| 500 | Oracle p0.2 | -43.1 ± 1.2 | -34.2 ± 1.4 | 192 ± 4 | 41.4 ± 3.5 | 43.4 ± 6.1 | 0.022 ± 0.002 | 2.7 ± 0.6 |
| 1000 | PPO-Trusting | -74.2 ± 3.2 | -38.3 ± 0.6 | 174 ± 4 | 61.3 ± 2.3 | 46.6 ± 5.2 | 0.053 ± 0.005 | 20.6 ± 2.0 |
| 1000 | RiskAware p0.2 | -57.4 ± 2.2 | -42.1 ± 1.1 | 143 ± 5 | 64.0 ± 1.9 | 64.2 ± 2.8 | 0.023 ± 0.003 | 7.7 ± 1.3 |
| 2000 | PPO-Trusting | -103.4 ± 15.5 | -44.8 ± 1.5 | 156 ± 8 | 73.5 ± 3.1 | 52.0 ± 6.8 | 0.046 ± 0.010 | 17.9 ± 3.7 |
| 2000 | RiskAware p0.2 | -66.4 ± 2.4 | -50.5 ± 1.1 | 116 ± 5 | 80.4 ± 1.1 | 79.6 ± 2.4 | 0.012 ± 0.002 | 4.8 ± 0.9 |
