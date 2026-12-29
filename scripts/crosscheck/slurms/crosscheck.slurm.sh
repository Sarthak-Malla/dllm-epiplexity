#!/bin/bash
#SBATCH --job-name=crosscheck
#SBATCH --output=.logs/%x_%j.out
#SBATCH --error=.logs/%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64

# Usage: sbatch scripts/crosscheck/slurms/crosscheck.slurm.sh [PRIOR_JOB_ID]
# Pass a prior job ID to resume it. Set LIMIT=N for a pilot.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
if [[ -f ~/.zshrc ]]; then source ~/.zshrc; fi
source /apps/local/conda_init.sh
conda activate dllm
set -u
src=scripts/crosscheck
source "$src/conf/crosscheck.conf"
out=".logs/crosscheck/${1:-$SLURM_JOB_ID}"
mkdir -p "$out"
echo "Partition=$SLURM_JOB_PARTITION QoS=${SLURM_JOB_QOS:-unknown} CPUs=$SLURM_CPUS_PER_TASK Output=$out"
declare -p GROUPS_PER_ANSWER SPAN MAX_TOKENS CHUNK LIMIT | tee "$out/effective.$SLURM_JOB_ID.conf"
git rev-parse HEAD
git status --short
# Import this worktree's dllm even if another copy is installed.
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
srun nvidia-smi
if [[ ! -f "$out/candidates.jsonl" ]]; then
    python "$src/candidates.py" "$out/candidates.tmp" ${LIMIT:+--limit "$LIMIT"}
    mv "$out/candidates.tmp" "$out/candidates.jsonl"
fi
for model in llada dream; do
    time srun python -u "$src/score.py" "$out/candidates.jsonl" "$out/$model.jsonl" \
        --model "$model" --groups "$GROUPS_PER_ANSWER" --span "$SPAN" \
        --max-tokens "$MAX_TOKENS" --chunk "$CHUNK"
done
python "$src/analyze.py" "$out"
