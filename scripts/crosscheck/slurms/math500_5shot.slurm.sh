#!/bin/bash
#SBATCH --job-name=math5-dream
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

# Usage: sbatch scripts/crosscheck/slurms/math500_5shot.slurm.sh dream|llada|fusion
# Fusion needs --gres=gpu:2 --mem=128G. Set LIMIT=N for a pilot.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
arm="${1:?Pass dream, llada or fusion}"
source scripts/crosscheck/conf/math500_5shot.conf
case "$arm" in
    dream) MODEL_ARGS="pretrained=$DREAM,$DECODING" ;;
    llada) MODEL_ARGS="pretrained=$LLADA,$DECODING" ;;
    fusion) MODEL_ARGS="model_a=$LLADA,model_b=$DREAM,$DECODING,$FUSION" ;;
    *) echo "Unknown arm: $arm" >&2; exit 2 ;;
esac
if [[ -f ~/.zshrc ]]; then source ~/.zshrc; fi
source /apps/local/conda_init.sh
conda activate dllm
set -u
out=".logs/math500_5shot/$arm-$SLURM_JOB_ID"
mkdir -p "$out"
echo "Partition=$SLURM_JOB_PARTITION QoS=${SLURM_JOB_QOS:-unknown} CPUs=$SLURM_CPUS_PER_TASK Output=$out"
declare -p arm TASK NUM_FEWSHOT BATCH_SIZE LIMIT MODEL_ARGS | tee "$out/effective.conf"
git rev-parse HEAD
git status --short
# Import this worktree's dllm even if another copy is installed.
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export CTCA_CANVAS_WORKERS=16
srun nvidia-smi
# Check the prompt, examples and scoring before spending GPU time.
python -m pytest scripts/tests/test_math500_fewshot.py -q --noconftest -p no:cacheprovider
time srun python -u -m dllm.pipelines.tse.eval \
    --model tse_llada --model_args "$MODEL_ARGS" \
    --tasks "$TASK" --include_path scripts/crosscheck/tasks \
    --num_fewshot "$NUM_FEWSHOT" --batch_size "$BATCH_SIZE" \
    --gen_kwargs "max_gen_toks=$MAX_NEW_TOKENS" \
    --apply_chat_template --log_samples --output_path "$out/results.json" \
    ${LIMIT:+--limit "$LIMIT"}
