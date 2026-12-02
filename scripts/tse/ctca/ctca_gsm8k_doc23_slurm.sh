#!/bin/bash
# Submit array tasks 0-1 for the baselines and 2-3 with two GPUs for CTCA.
#SBATCH --job-name=ctca-gsm8k-doc23
#SBATCH --output=/home/juan.guevara/naruto/dllm-epiplexity/.logs/%x_%A_%a.out
#SBATCH --error=/home/juan.guevara/naruto/dllm-epiplexity/.logs/%x_%A_%a.err
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --exclude=gpu-37,gpu-62
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24

set -eo pipefail
shopt -s nullglob

REPO=/home/juan.guevara/naruto/dllm-epiplexity
cd "${REPO}"

source_job_ids=(433481 433482 433483 433484)
arm="${SLURM_ARRAY_TASK_ID:?Submit with --array=0-1 for baselines or --array=2-3 for CTCA}"
source_job_id="${source_job_ids[arm]:?Array task must be between 0 and 3}"

results=("${REPO}/.logs"/ctca_gsm8k_cot_llada_dream_gsm8k300_greedy_*_"${source_job_id}"_*.json)
if (( ${#results[@]} != 1 )); then
    printf 'Expected one result JSON for Slurm job %s, found %s.\n' \
        "${source_job_id}" "${#results[@]}" >&2
    exit 1
fi
MODEL_ARGS=$(jq -er '.config.model_args | split(",progress_wandb=")[0]' "${results[0]}")

source /apps/local/conda_init.sh
conda activate dllm
set -u
export TOKENIZERS_PARALLELISM=false
export CTCA_CANVAS_WORKERS=16

OUTPUT_DIR="${REPO}/.logs/ctca-doc23/${source_job_id}/${SLURM_JOB_ID}"
mkdir -p "${OUTPUT_DIR}"
if (( arm >= 2 )); then
    MODEL_ARGS+=",ctca_trace_doc_id=23,ctca_trace_path=${OUTPUT_DIR}/doc23-trace.jsonl"
    printf 'CTCA commit trace will be written to %s\n' "${OUTPUT_DIR}/doc23-trace.jsonl"
fi

# Keep the first two full batches so doc 23 has its original batch neighbors.
python -m dllm.pipelines.tse.eval \
    --model tse_llada \
    --model_args "${MODEL_ARGS}" \
    --tasks gsm8k_cot \
    --num_fewshot 5 \
    --batch_size 16 \
    --apply_chat_template \
    --limit 32 \
    --log_samples \
    --output_path "${OUTPUT_DIR}/results.json"

samples=("${OUTPUT_DIR}"/samples_gsm8k_cot_*.jsonl)
if (( ${#samples[@]} != 1 )); then
    printf 'Expected one sample log in %s, found %s.\n' \
        "${OUTPUT_DIR}" "${#samples[@]}" >&2
    exit 1
fi

printf '\nGSM8K doc 23 generation for source job %s\n' "${source_job_id}"
jq -er 'select(.doc_id == 23 and .filter == "flexible-extract") | .resps[0][0] | strings' \
    "${samples[0]}"
