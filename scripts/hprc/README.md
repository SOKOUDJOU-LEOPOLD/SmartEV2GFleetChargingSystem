# Running the Phase 6 sweep on TAMU HPRC (Grace)

The sweep (`configs/sweeps/p6_acn.yaml`) is 40 training runs: PPO-Trusting, PPO-RiskAware
p0.2, PPO-RiskAware-ACN and PPO-Oracle-ACN × 10 seeds (on 2026-12-02: 1 h 17 min – 1 h 49 min
each, all 40 at once). On
HPRC each run is one task of a Slurm **job array**; Slurm runs as many at once as the
cluster allows. You never run training on the login node.

Cost estimate: 40 runs × 8 cores × ~1.5–2 h ≈ **500–650 core-hours** (Service Units),
plus ~30 for the teacher step and ~10 for the test job. Check your balance with `myproject`.

> HPRC details (host names, `$SCRATCH`, quotas, partitions, accounts) can change; if a
> command below fails, check https://hprc.tamu.edu/kb/ or ask help@hprc.tamu.edu.

## 0. Before you start
- Off campus: connect to the TAMU VPN first; logins need your NetID and Duo.
- You can also get a shell in the browser: HPRC OnDemand portal → Clusters → Grace shell.

## 1–2. Get the code and set up on HPRC (once)
```bash
ssh <NetID>@grace.hprc.tamu.edu
cd $SCRATCH
git clone -b yeshas/feat/p6-acn-data https://github.com/yesh-krish/SmartEV2GFleetChargingSystem.git
cd SmartEV2GFleetChargingSystem
bash scripts/hprc/setup.sh          # ~5–10 min: Python 3.12 + pinned packages in .venv
```
(Once the branch is merged, clone the main repository instead. Without GitHub access, a
`git bundle create` file copied with `scp -O` works too.)
Work in `$SCRATCH`, not `$HOME` (small quota). The ACN raw data is NOT needed: the fitted
model is in `configs/departures/acn_fitted.yaml`, which is in git.

## 3. Test on a compute node (~15–30 min)
```bash
sbatch scripts/hprc/smoke.slurm
squeue -u $USER                              # wait until it is gone
tail -30 results/logs/smartev2g-tests-*.log  # expect "N passed", no failures
```
This also runs the tiny training tests that fail on Windows (PyTorch model reload), so it
is the first real check that training + evaluation work end to end.

## 4. Launch: teacher data first, then the 40 runs
```bash
JOB=$(sbatch --parsable scripts/hprc/prepare.slurm)
sbatch --dependency=afterok:$JOB scripts/hprc/train_array.slurm
```
The array waits until the teacher data is cached, then starts all 40 tasks.
If Slurm asks for an account, add `--account=<your project>` (see `myproject`).

## 5. Watch it
```bash
squeue -u $USER                                 # running / pending tasks
sacct -j <array job id> --format=JobID,State,Elapsed,MaxRSS
tail -f results/logs/p6-acn-<arrayid>_<task>.log
source .venv/bin/activate   # once per login, before any python command
python scripts/sweep.py configs/sweeps/p6_acn.yaml --dry-run   # done / resume / train per job
seff <array job id>_<task>                      # after a task: CPU and memory actually used
```
If the first finished tasks show much less memory than 24G (`seff`), lower `--mem` for
later submissions; if a task ran out of memory, raise it.

## 6. Re-run anything that failed or timed out
```bash
python scripts/sweep.py configs/sweeps/p6_acn.yaml --list-jobs | cat -n   # line n = index n-1
sbatch --array=7,13 scripts/hprc/train_array.slurm
```
Re-submitted tasks resume from their last checkpoint and skip work already done.

## 7. Bring the results back
Only the small files are needed for the report (not the models or wandb copies):
```bash
cd $SCRATCH/SmartEV2GFleetChargingSystem
# runs are named after the experiment config (p4_arrival), not the sweep
tar czf p6_results.tgz results/*_p4-arrival-lam500-*_s?/{config_resolved.yaml,run_info.json,val_curve.csv,eval,eval_acn}
```
```powershell
scp -O <NetID>@grace.hprc.tamu.edu:/scratch/user/<NetID>/SmartEV2GFleetChargingSystem/p6_results.tgz .
```
wandb ran offline; to upload later: `wandb sync results/*_p6-acn-*/wandb/offline-run-*`.
