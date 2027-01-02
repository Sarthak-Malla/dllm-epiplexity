#!/bin/bash
#SBATCH --job-name=rw-control
#SBATCH --output=.logs/%x_%j.out
#SBATCH --error=.logs/%x_%j.err
#SBATCH --time=16:00:00
#SBATCH --nodes=1
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64

# Stage 1. Usage: sbatch scripts/rewrite/slurms/control.slurm.sh gsm8k|math500|mbpp|humaneval
# Submit the same command again to resume. Set LIMIT=N for a pilot.
cd "${SLURM_SUBMIT_DIR:?}"
SET="${1:?Pass gsm8k, math500, mbpp or humaneval}"
source scripts/rewrite/slurms/setup.sh
source "$src/conf/rewrite.conf"
out="$PWD/.logs/rewrite/control${LIMIT:+-pilot$LIMIT}/$SET"
mkdir -p "$out"
declare -p SET SLOTS BLOCK PER_STEP BATCH LIMIT | tee "$out/effective.$SLURM_JOB_ID.conf"
if [[ ! -f "$out/jobs.jsonl" ]]; then python "$src/control.py" prepare "$SET" "$out" ${LIMIT:+--limit "$LIMIT"}; fi
for model in llada dream; do rewrite "$out/jobs.jsonl" "$out/$model.jsonl" "$model"; done
python "$src/control.py" report "$SET" "$out"
