#!/bin/bash
# Submit with sbatch /home/juan.guevara/naruto/dllm-epiplexity/scripts/tse/ctca/ctca_gsm8k_disagreements_slurm.sh
#SBATCH --job-name=ctca-gsm8k-disagreements
#SBATCH --output=/home/juan.guevara/naruto/dllm-epiplexity/.logs/%x_%A_%a.out
#SBATCH --error=/home/juan.guevara/naruto/dllm-epiplexity/.logs/%x_%A_%a.err
#SBATCH --array=0-1
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --exclude=gpu-37,gpu-62
#SBATCH --gres=gpu:2
#SBATCH --mem=128G
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64

set -eo pipefail
shopt -s nullglob

REPO=/home/juan.guevara/naruto/dllm-epiplexity
cd "${REPO}"
TRACE_ROOT="${REPO}/.logs/ctca-disagreement-traces"
MANIFEST="${1:-${TRACE_ROOT}/cases.json}"
source_jobs=(433483 433484)
directions=(dream-master llada-master)
arm="${SLURM_ARRAY_TASK_ID:?Submit with the Slurm array}"
source_job="${source_jobs[arm]:?Array task must be 0 or 1}"
direction="${directions[arm]}"

results=("${REPO}/.logs"/ctca_gsm8k_cot_llada_dream_gsm8k300_greedy_*_"${source_job}"_*.json)
if (( ${#results[@]} != 1 )); then
    printf 'Expected one result JSON for Slurm job %s, found %s.\n' \
        "${source_job}" "${#results[@]}" >&2
    exit 1
fi
MODEL_ARGS=$(jq -er '.config.model_args | split(",progress_wandb=")[0]' "${results[0]}")

OUTPUT_DIR="${TRACE_ROOT}/${SLURM_ARRAY_JOB_ID}/${direction}"
mkdir -p "${OUTPUT_DIR}"
cp "${MANIFEST}" "${OUTPUT_DIR}/cases.json"
SAMPLES=$(jq -ce 'select(.filter == "flexible-extract" and (.gsm8k_cot | length > 0)) | {gsm8k_cot}' \
    "${OUTPUT_DIR}/cases.json")

source /apps/local/conda_init.sh
conda activate dllm
set -u
export TOKENIZERS_PARALLELISM=false
export CTCA_CANVAS_WORKERS=16

MODEL_ARGS+=",ctca_trace_manifest=${OUTPUT_DIR}/cases.json,ctca_distribution_dir=${OUTPUT_DIR}"
printf 'Replaying %s for %s. Outputs go to %s\n' "${SAMPLES}" "${direction}" "${OUTPUT_DIR}"

python -m dllm.pipelines.tse.eval \
    --model tse_llada \
    --model_args "${MODEL_ARGS}" \
    --tasks gsm8k_cot \
    --include_path "${REPO}/scripts/tse/configs" \
    --num_fewshot 5 \
    --batch_size 1 \
    --apply_chat_template \
    --samples "${SAMPLES}" \
    --log_samples \
    --output_path "${OUTPUT_DIR}/results.json"
