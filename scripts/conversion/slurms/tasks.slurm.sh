#!/bin/bash
#SBATCH --job-name=conv-tasks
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

# Usage: sbatch scripts/conversion/slurms/tasks.slurm.sh math500|mbpp|humaneval
# Refills the disputed drafts. Submit the same command again to resume. Set LIMIT=N for a pilot.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
task="${1:?Pass math500, mbpp or humaneval}"
if [[ -f ~/.zshrc ]]; then source ~/.zshrc; fi
source /apps/local/conda_init.sh
conda activate dllm
set -u
src="$PWD/scripts/conversion"
source "$src/conf/$task.conf"
out="$PWD/.logs/conversion_tasks/$task${LIMIT:+-pilot$LIMIT}"
mkdir -p "$out/reruns"
echo "Partition=$SLURM_JOB_PARTITION QoS=${SLURM_JOB_QOS:-unknown} CPUs=$SLURM_CPUS_PER_TASK Output=$out"
declare -p TASK RATIO ANSWER_SLOTS BLOCK PER_STEP SEED REFILL_BATCH LIMIT EVAL_ROOT | tee "$out/refill.$SLURM_JOB_ID.conf"
git rev-parse HEAD
git status --short
git -C "$EVAL_ROOT" rev-parse HEAD
git -C "$EVAL_ROOT" status --short
export PYTHONPATH="$EVAL_ROOT:$PWD/.cache/math_verify_0.9.0" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_ALLOW_CODE_EVAL=1
srun nvidia-smi
# Check the comparison, the hiding and the decoding loop before spending GPU time.
python -m pytest scripts/tests/test_conversion.py scripts/tests/test_conversion_tasks.py -q --noconftest -p no:cacheprovider
if [[ ! -f "$out/candidates.jsonl" ]]; then
    python "$src/conversion_tasks.py" prepare "$task" "$out/candidates.tmp" ${LIMIT:+--limit "$LIMIT"}
    mv "$out/candidates.tmp" "$out/candidates.jsonl"
fi
for model in llada dream; do
    time srun python -u "$src/refill_tasks.py" "$out/candidates.jsonl" "$out/$model.jsonl" --model "$model" \
        --ratio "$RATIO" --answer-slots "$ANSWER_SLOTS" --block "$BLOCK" --per-step "$PER_STEP" --seed "$SEED" --batch "$REFILL_BATCH"
done
touch "$out/refills.done"
python "$src/conversion_tasks.py" report "$task" "$out"
if [[ -f "$out/reruns.done" ]]; then
    python "$src/conversion_tasks.py" report "$task" "$out" --reruns "$out/reruns"
fi
