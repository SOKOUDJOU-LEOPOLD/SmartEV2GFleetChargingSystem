# Running the Phase 6 sweep on TAMU HPRC (Grace)

The sweep (`configs/sweeps/p6_acn.yaml`) is 20 training runs: PPO-RiskAware-ACN and
PPO-Oracle-ACN × 10 seeds, about 1–1.5 h each. On HPRC each run is one task of a Slurm
**job array**, all 20 on compute nodes at once. You never run training on the login node.
PPO-Trusting and PPO-RiskAware p0.2 are already trained (Leopold's p4-arrival runs) and
only need testing in the ACN worlds; see the sweep file's header.

Cost estimate: 20 runs × 8 cores × ~1.5–2 h ≈ **250–330 core-hours** (Service Units),
plus ~30 for the teacher step and ~10 for the test job. Check your balance with `myproject`.

> HPRC details (host names, `$SCRATCH`, quotas, partitions, accounts) can change; if a
> command below fails, check https://hprc.tamu.edu/kb/ or ask help@hprc.tamu.edu.

## 0. Before you start
- Off campus: connect to the TAMU VPN first; logins need your NetID and Duo.
- You can also get a shell in the browser: HPRC OnDemand portal → Clusters → Grace shell.

## 1. Package the code on your laptop (PowerShell)
Your branches are not on GitHub yet, so send the committed branch as one git "bundle"
file (written next to the repo folder, not inside it; only committed work is included):
```powershell
cd "C:\Users\Yeshas Krishna\SmartEV2GFleetChargingSystem"
git bundle create ..\p6.bundle yeshas/feat/p6-acn-data
scp ..\p6.bundle <NetID>@grace.hprc.tamu.edu:/scratch/user/<NetID>/
```
(Once the branch is pushed to GitHub you can `git clone` on HPRC instead.)

## 2. Set up on HPRC (once)
```bash
ssh <NetID>@grace.hprc.tamu.edu
cd $SCRATCH
git clone -b yeshas/feat/p6-acn-data p6.bundle SmartEV2GFleetChargingSystem
cd SmartEV2GFleetChargingSystem
bash scripts/hprc/setup.sh          # ~5–10 min: Python 3.12 + pinned packages in .venv
```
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

## 4. Launch: teacher data first, then the 20 runs
```bash
JOB=$(sbatch --parsable scripts/hprc/prepare.slurm)
sbatch --dependency=afterok:$JOB scripts/hprc/train_array.slurm
```
The array waits until the teacher data is cached, then runs all 20 tasks.
If Slurm asks for an account, add `--account=<your project>` (see `myproject`).

## 5. Watch it
```bash
squeue -u $USER                                 # running / pending tasks
sacct -j <array job id> --format=JobID,State,Elapsed,MaxRSS
tail -f results/logs/p6-acn-<arrayid>_<task>.log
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
tar czf p6_results.tgz results/*_p6-acn-*/{config_resolved.yaml,run_info.json,val_curve.csv,eval,eval_acn}
```
```powershell
scp <NetID>@grace.hprc.tamu.edu:/scratch/user/<NetID>/SmartEV2GFleetChargingSystem/p6_results.tgz .
```
wandb ran offline; to upload later: `wandb sync results/*_p6-acn-*/wandb/offline-run-*`.
