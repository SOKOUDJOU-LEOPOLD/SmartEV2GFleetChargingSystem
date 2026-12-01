#!/bin/bash
# Step 3 on HPRC: one Slurm array task per sweep job (train + test), using the sweep's
# own --job mode, so runs are named, resumed and evaluated exactly as on the server.
# Array index i = line i+1 of `python scripts/sweep.py <sweep> --list-jobs`.
#   sbatch scripts/hprc/train_array.slurm                    # all 20 jobs at once
#   sbatch --array=7,13 scripts/hprc/train_array.slurm       # re-run / resume chosen jobs
# A job that hits the time limit resumes from its last checkpoint when re-submitted.
#SBATCH --job-name=p6-acn
#SBATCH --array=0-19%20
#SBATCH --time=05:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8         # 16 simulator processes used ~5–6 cores on the server
#SBATCH --mem=24G
#SBATCH --output=results/logs/%x-%A_%a.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# shellcheck disable=SC1091
source .venv/bin/activate
export WANDB_MODE=offline         # compute nodes may have no internet; sync later if wanted
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1   # one thread per simulator process

SWEEP="${SWEEP:-configs/sweeps/p6_acn.yaml}"
LINE=$(python scripts/sweep.py "$SWEEP" --list-jobs 2>/dev/null | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
if [ -z "$LINE" ]; then
    echo "array index $SLURM_ARRAY_TASK_ID has no job in $SWEEP"; exit 1
fi
read -r VARIANT SEED <<< "$LINE"
echo "job $SLURM_ARRAY_TASK_ID: $VARIANT seed $SEED on $(hostname), $(date)"
python scripts/sweep.py "$SWEEP" --job "$VARIANT" "$SEED"
echo "finished $(date)"
