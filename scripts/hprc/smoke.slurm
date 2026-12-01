#!/bin/bash
# Step 1 on HPRC: run the whole test suite on a compute node (Linux), including the tiny
# training runs that cannot run on Windows. ~15–30 min.
#   sbatch scripts/hprc/smoke.slurm
#SBATCH --job-name=smartev2g-tests
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --output=results/logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# shellcheck disable=SC1091
source .venv/bin/activate
export WANDB_MODE=disabled   # tests must never need wandb (CODING_RULES §10)
pytest -q -rA
