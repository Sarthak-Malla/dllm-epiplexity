#!/bin/bash
#SBATCH --job-name=rw-draft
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

# Stage 1b, votes and stage 3 drafts. Usage: sbatch scripts/rewrite/slurms/generate.slurm.sh SET llada|dream ["VARIANTS"] [I/N]
# VARIANTS is 1 (the draft) by default, "2 3 4" adds votes. I/N runs one of N shards. Finished shards are skipped.
cd "${SLURM_SUBMIT_DIR:?}"
SET="${1:?Pass a question set}"
MODEL="${2:?Pass llada or dream}"
VARIANTS="${3:-1}"
SHARD="${4:-1/1}"
LIMIT="${LIMIT:-}"
source scripts/rewrite/slurms/setup.sh
declare -p SET MODEL VARIANTS SHARD LIMIT
for variant in $VARIANTS; do
    time srun python -u "$src/generate.py" "$SET" "$MODEL" "$variant" --shard "$SHARD" ${LIMIT:+--limit "$LIMIT"}
done
