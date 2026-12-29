#!/bin/bash
#SBATCH --job-name=conv-reruns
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

# Usage: sbatch scripts/conversion/slurms/reruns.slurm.sh math500|mbpp|humaneval
# Runs the better single model three more times. Submit the same command again to skip finished reruns.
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
if [[ -n "$LIMIT" ]]; then echo "Reruns cover all questions, so LIMIT must be empty" >&2; exit 2; fi
declare -p TASK NUM_FEWSHOT MAX_NEW_TOKENS RERUN_BATCH MODEL_ARGS EVAL_ROOT | tee "$out/reruns.$SLURM_JOB_ID.conf"
git rev-parse HEAD
git status --short
git -C "$EVAL_ROOT" rev-parse HEAD
git -C "$EVAL_ROOT" status --short
export PYTHONPATH="$EVAL_ROOT:$PWD/.cache/math_verify_0.9.0" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_ALLOW_CODE_EVAL=1
srun nvidia-smi
python -m pytest scripts/tests/test_conversion_tasks.py -q --noconftest -p no:cacheprovider
for v in 1 2 3; do
    if compgen -G "$out/reruns/r$v/samples_*.jsonl" >/dev/null; then echo "r$v already done"; continue; fi
    # Start in EVAL_ROOT because this worktree's own dllm package has no TSE pipeline.
    (cd "$EVAL_ROOT" && time srun python -u -m dllm.pipelines.tse.eval \
        --model tse_llada --model_args "$MODEL_ARGS" \
        --tasks "conv_${task}_r$v" --include_path "$src/tasks" \
        --num_fewshot "$NUM_FEWSHOT" --batch_size "$RERUN_BATCH" --gen_kwargs "max_gen_toks=$MAX_NEW_TOKENS" \
        --apply_chat_template --confirm_run_unsafe_code --log_samples --output_path "$out/reruns/r$v/results.json")
done
touch "$out/reruns.done"
if [[ -f "$out/refills.done" ]]; then
    python "$src/conversion_tasks.py" report "$task" "$out" --reruns "$out/reruns"
fi
