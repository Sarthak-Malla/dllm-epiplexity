#!/bin/bash
#SBATCH --job-name=convert
#SBATCH --output=.logs/%x_%j.out
#SBATCH --error=.logs/%x_%j.err
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64

# Usage: sbatch scripts/conversion/slurms/conversion.slurm.sh [PRIOR_JOB_ID]
# Pass a prior job ID to resume it. Set LIMIT=N for a pilot.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
if [[ -f ~/.zshrc ]]; then source ~/.zshrc; fi
source /apps/local/conda_init.sh
conda activate dllm
set -u
src=scripts/conversion
source "$src/conf/gsm8k.conf"
out="$PWD/.logs/conversion/${1:-$SLURM_JOB_ID}"
mkdir -p "$out"
echo "Partition=$SLURM_JOB_PARTITION QoS=${SLURM_JOB_QOS:-unknown} CPUs=$SLURM_CPUS_PER_TASK Output=$out"
declare -p RATIO ANSWER_SLOTS BLOCK PER_STEP SEED BATCH_SIZE LIMIT EVAL_ROOT | tee "$out/effective.$SLURM_JOB_ID.conf"
git rev-parse HEAD
git status --short
git -C "$EVAL_ROOT" rev-parse HEAD
git -C "$EVAL_ROOT" status --short
export PYTHONPATH="$EVAL_ROOT" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
srun nvidia-smi
# Check the policy, the hiding and the decoding loop before spending GPU time.
python -m pytest scripts/tests/test_conversion.py -q --noconftest -p no:cacheprovider
if [[ ! -f "$out/candidates.jsonl" ]]; then
    python "$src/conversion.py" prepare "$out/candidates.tmp" ${LIMIT:+--limit "$LIMIT"}
    mv "$out/candidates.tmp" "$out/candidates.jsonl"
fi
for model in llada dream; do
    time srun python -u "$src/refill.py" "$out/candidates.jsonl" "$out/$model.jsonl" --model "$model" \
        --ratio "$RATIO" --answer-slots "$ANSWER_SLOTS" --block "$BLOCK" --per-step "$PER_STEP" --seed "$SEED" --batch "$BATCH_SIZE"
done
python "$src/conversion.py" report "$out"
