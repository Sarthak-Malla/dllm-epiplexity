#!/bin/bash
#SBATCH --job-name=vote-llada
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

# Usage: sbatch scripts/agreement/slurms/gsm8k_votes.slurm.sh llada|dream [PRIOR_JOB_ID]
# A prior job ID skips the prompt variants that job already finished.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
arm="${1:?Pass llada or dream}"
source scripts/agreement/conf/gsm8k_votes.conf
case "$arm" in
    llada) MODEL_ARGS="pretrained=$LLADA,$DECODING" ;;
    dream) MODEL_ARGS="pretrained=$DREAM,$DECODING" ;;
    *) echo "Unknown arm: $arm" >&2; exit 2 ;;
esac
if [[ -f ~/.zshrc ]]; then source ~/.zshrc; fi
source /apps/local/conda_init.sh
conda activate dllm
set -u
out=".logs/gsm8k_votes/$arm-${2:-$SLURM_JOB_ID}"
mkdir -p "$out"
echo "Partition=$SLURM_JOB_PARTITION QoS=${SLURM_JOB_QOS:-unknown} CPUs=$SLURM_CPUS_PER_TASK Output=$out"
declare -p arm VARIANTS NUM_FEWSHOT BATCH_SIZE LIMIT MODEL_ARGS | tee "$out/effective.$SLURM_JOB_ID.conf"
git rev-parse HEAD
git status --short
# Import this worktree's dllm even if another copy is installed.
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
srun nvidia-smi
# Check prompts and the voting rule before spending GPU time.
python -m pytest scripts/tests/test_agreement.py -q --noconftest -p no:cacheprovider
for v in $VARIANTS; do
    if compgen -G "$out/p$v/samples_*.jsonl" >/dev/null; then echo "p$v already done"; continue; fi
    time srun python -u -m dllm.pipelines.tse.eval \
        --model tse_llada --model_args "$MODEL_ARGS" \
        --tasks "gsm8k_vote_p$v" --include_path scripts/agreement/tasks \
        --num_fewshot "$NUM_FEWSHOT" --batch_size "$BATCH_SIZE" \
        --apply_chat_template --log_samples --output_path "$out/p$v/results.json" \
        ${LIMIT:+--limit "$LIMIT"}
done
