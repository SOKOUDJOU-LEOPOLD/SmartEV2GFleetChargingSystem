#!/bin/bash
# Step 2 on HPRC: collect the imitation teacher's data ONCE (cached in
# results/expert_data/), before the job array starts. Otherwise up to 20 jobs starting
# together would each compute and write the same cache files.
#   sbatch scripts/hprc/prepare.slurm                       # p6_acn.yaml by default
#   SWEEP=configs/sweeps/<file>.yaml sbatch scripts/hprc/prepare.slurm
#SBATCH --job-name=p6-teacher
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32        # matches pretrain.workers in the experiment config
#SBATCH --mem=64G
#SBATCH --output=results/logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# shellcheck disable=SC1091
source .venv/bin/activate
export WANDB_MODE=offline
SWEEP="${SWEEP:-configs/sweeps/p6_acn.yaml}"
python scripts/sweep.py "$SWEEP" --prepare-only
ls -la results/expert_data/
