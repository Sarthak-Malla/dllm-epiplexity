#!/bin/bash
#SBATCH --job-name=ctca-gsm8k-static-check-projection-mode
#SBATCH --output=.logs/%x_%j.out
#SBATCH --error=.logs/%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --exclude=gpu-37
#SBATCH --gres=gpu:2
#SBATCH --mem=128G
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64

set -eo pipefail

cd "${SLURM_SUBMIT_DIR}"
mkdir -p .logs

CONFIG_PATH="${1:-scripts/tse/configs/ctca_gsm8k_dream_master.conf}"
if [[ ! -f "${CONFIG_PATH}" ]]; then
    echo "Configuration file not found: ${CONFIG_PATH}" >&2
    exit 1
fi
source "${CONFIG_PATH}"

# Preserve existing configurations that do not specify an evaluation batch size.
batch_size="${batch_size:-1}"
progress_wandb="${progress_wandb:-false}"
progress_wandb_project="${progress_wandb_project:-dllm-ensemble}"
progress_wandb_entity="${progress_wandb_entity:-}"
progress_wandb_log_interval="${progress_wandb_log_interval:-1}"
ctca_canvas_workers="${ctca_canvas_workers:-8}"
ctca_commitment_mode="${ctca_commitment_mode:-projection}"

: "${experiment_name:?experiment_name is required}"
: "${model_a:?model_a is required}"
: "${model_b:?model_b is required}"
: "${master_model:?master_model is required}"
: "${model_a_device:?model_a_device is required}"
: "${model_b_device:?model_b_device is required}"
: "${fusion_device:?fusion_device is required}"
: "${dtype:?dtype is required}"
: "${max_new_tokens:?max_new_tokens is required}"
: "${steps:?steps is required}"
: "${block_size:?block_size is required}"
: "${selection_mode:?selection_mode is required}"
: "${weighting_mode:?weighting_mode is required}"
: "${alpha:?alpha is required}"
: "${temperature_a:?temperature_a is required}"
: "${temperature_b:?temperature_b is required}"
: "${weight_temperature:?weight_temperature is required}"
: "${temperature:?temperature is required}"
: "${remasking:?remasking is required}"
: "${stochastic_transfer:?stochastic_transfer is required}"
: "${capture_logits:?capture_logits is required}"
: "${normalize_entropy:?normalize_entropy is required}"
: "${epsilon:?epsilon is required}"
: "${ctca_enabled:?ctca_enabled is required}"
: "${ctca_cache_dir:?ctca_cache_dir is required}"
: "${ctca_force_rebuild:?ctca_force_rebuild is required}"
: "${ctca_anchor_temperature:?ctca_anchor_temperature is required}"
: "${ctca_projection_temperature:?ctca_projection_temperature is required}"
: "${ctca_chunk_size:?ctca_chunk_size is required}"
: "${ctca_projection_mode:?ctca_projection_mode is required}"
: "${ctca_projection_top_k:?ctca_projection_top_k is required}"
: "${ctca_num_anchors:?ctca_num_anchors is required}"
: "${ctca_min_anchors:?ctca_min_anchors is required}"
: "${task:?task is required}"
: "${num_fewshot:?num_fewshot is required}"
: "${batch_size:?batch_size is required}"
: "${progress_wandb:?progress_wandb is required}"
: "${progress_wandb_project:?progress_wandb_project is required}"
: "${progress_wandb_log_interval:?progress_wandb_log_interval is required}"
: "${ctca_canvas_workers:?ctca_canvas_workers is required}"

source /apps/local/conda_init.sh
conda activate dllm
set -u

echo "===== CTCA GSM8K run config ====="
echo "CONFIG_PATH=${CONFIG_PATH}"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"
echo "SLURM_JOB_NAME=${SLURM_JOB_NAME:-}"
echo "HOSTNAME=$(hostname)"
echo "DATE=$(date --iso-8601=seconds)"
echo "experiment_name=${experiment_name}"
echo "model_a=${model_a}"
echo "model_b=${model_b}"
echo "master_model=${master_model}"
echo "model_a_device=${model_a_device}"
echo "model_b_device=${model_b_device}"
echo "fusion_device=${fusion_device}"
echo "dtype=${dtype}"
echo "max_new_tokens=${max_new_tokens}"
echo "steps=${steps}"
echo "block_size=${block_size}"
echo "selection_mode=${selection_mode}"
echo "weighting_mode=${weighting_mode}"
echo "alpha=${alpha}"
echo "temperature_a=${temperature_a}"
echo "temperature_b=${temperature_b}"
echo "weight_temperature=${weight_temperature}"
echo "temperature=${temperature}"
echo "remasking=${remasking}"
echo "stochastic_transfer=${stochastic_transfer}"
echo "capture_logits=${capture_logits}"
echo "normalize_entropy=${normalize_entropy}"
echo "epsilon=${epsilon}"
echo "ctca_enabled=${ctca_enabled}"
echo "ctca_commitment_mode=${ctca_commitment_mode}"
echo "ctca_cache_dir=${ctca_cache_dir}"
echo "ctca_force_rebuild=${ctca_force_rebuild}"
echo "ctca_anchor_temperature=${ctca_anchor_temperature}"
echo "ctca_projection_temperature=${ctca_projection_temperature}"
echo "ctca_chunk_size=${ctca_chunk_size}"
echo "ctca_projection_mode=${ctca_projection_mode}"
echo "ctca_projection_top_k=${ctca_projection_top_k}"
echo "ctca_num_anchors=${ctca_num_anchors}"
echo "ctca_min_anchors=${ctca_min_anchors}"
echo "ctca_canvas_workers=${ctca_canvas_workers}"
echo "task=${task}"
echo "limit=${limit:-full}"
echo "num_fewshot=${num_fewshot}"
echo "batch_size=${batch_size}"
echo "progress_wandb=${progress_wandb}"
echo "progress_wandb_project=${progress_wandb_project}"
echo "progress_wandb_entity=${progress_wandb_entity}"
echo "progress_wandb_log_interval=${progress_wandb_log_interval}"
echo "================================="

if ! timeout 15s nvidia-smi; then
    printf 'GPU diagnostic failed on %s. Starting evaluation.\n' "${HOSTNAME}" >&2
fi

export PYTHONPATH=".:${PYTHONPATH:-}"
export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=True
export TOKENIZERS_PARALLELISM=false
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=warn
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export CTCA_CANVAS_WORKERS="${ctca_canvas_workers}"

RESULT_PATH=".logs/ctca_${task}_${experiment_name}_${SLURM_JOB_ID}.json"
RUN_NAME="ctca-${task}-${experiment_name}-${SLURM_JOB_ID}"

MODEL_ARGS="model_a=${model_a},model_b=${model_b},model_a_device=${model_a_device},model_b_device=${model_b_device},fusion_device=${fusion_device},dtype=${dtype},max_new_tokens=${max_new_tokens},steps=${steps},block_size=${block_size},selection_mode=${selection_mode},weighting_mode=${weighting_mode},alpha=${alpha},temperature_a=${temperature_a},temperature_b=${temperature_b},weight_temperature=${weight_temperature},temperature=${temperature},remasking=${remasking},stochastic_transfer=${stochastic_transfer},capture_logits=${capture_logits},normalize_entropy=${normalize_entropy},epsilon=${epsilon},ctca_enabled=${ctca_enabled},master_model=${master_model},ctca_cache_dir=${ctca_cache_dir},ctca_force_rebuild=${ctca_force_rebuild},ctca_anchor_temperature=${ctca_anchor_temperature},ctca_projection_temperature=${ctca_projection_temperature},ctca_chunk_size=${ctca_chunk_size},ctca_projection_mode=${ctca_projection_mode},ctca_projection_top_k=${ctca_projection_top_k},ctca_num_anchors=${ctca_num_anchors},ctca_min_anchors=${ctca_min_anchors}"
MODEL_ARGS="${MODEL_ARGS},ctca_commitment_mode=${ctca_commitment_mode}"
if [[ -n "${ctca_experiment:-}" ]]; then
    MODEL_ARGS+=",ctca_experiment=${ctca_experiment}"
fi
MODEL_ARGS+=",ctca_alignment=${ctca_alignment:-legacy}"
for option in top_k max_length beam band threshold master_gap auxiliary_gap shift_penalty; do
    setting="ctca_span_${option}"
    if [[ -v "${setting}" ]]; then
        MODEL_ARGS+=",$setting=${!setting}"
    fi
done
if [[ -n "${begin_suppress_tokens:-}" ]]; then
    MODEL_ARGS+=",begin_suppress_tokens=${begin_suppress_tokens}"
fi
MODEL_ARGS="${MODEL_ARGS},progress_wandb=${progress_wandb},progress_wandb_project=${progress_wandb_project},progress_wandb_run_name=${RUN_NAME}-progress,progress_wandb_log_interval=${progress_wandb_log_interval}"
if [[ -n "${progress_wandb_entity}" ]]; then
    MODEL_ARGS="${MODEL_ARGS},progress_wandb_entity=${progress_wandb_entity}"
fi
echo "MODEL_ARGS=${MODEL_ARGS}"

eval_args=(
    --tasks "${task}"
    --num_fewshot "${num_fewshot}"
    --model tse_llada
    --batch_size "${batch_size}"
    --apply_chat_template
    --model_args "${MODEL_ARGS}"
)
if [[ -n "${task_include_path:-}" ]]; then
    eval_args+=(--include_path "${task_include_path}")
fi
if [[ -n "${eval_gen_kwargs:-}" ]]; then
    eval_args+=(--gen_kwargs "${eval_gen_kwargs}")
fi
if [[ "${confirm_run_unsafe_code:-false}" == "true" ]]; then
    eval_args+=(--confirm_run_unsafe_code)
fi
if [[ "${log_samples:-false}" == "true" ]]; then
    RESULT_PATH=".logs/${RUN_NAME}/results.json"
    eval_args+=(--log_samples)
fi
RESULT_PATH="${result_path_override:-${RESULT_PATH}}"
eval_args+=(--output_path "${RESULT_PATH}")
if [[ -n "${eval_samples_path:-}" ]]; then
    eval_args+=(--samples "${eval_samples_path}")
fi
if [[ -n "${eval_seed:-}" ]]; then
    eval_args+=(--seed "${eval_seed}")
fi
if [[ -n "${limit:-}" ]]; then
    eval_args+=(--limit "${limit}")
fi
launch=(accelerate launch --num_processes 1 dllm/pipelines/tse/eval.py "${eval_args[@]}")
if [[ -n "${ctca_experiment:-}" ]]; then
    python scripts/tse/measure_ctca.py "${RESULT_PATH}" "${task}" "${launch[@]}"
else
    "${launch[@]}"
fi

if [[ "${log_eval_wandb:-true}" == "false" ]]; then
    exit 0
fi
python scripts/tse/log_eval_to_wandb.py \
    --result-path "${RESULT_PATH}" \
    --project "${progress_wandb_project}" \
    --run-name "${RUN_NAME}" \
    --mode ctca \
    --weighting-mode "${weighting_mode}" \
    --model-a "${model_a}" \
    --model-b "${model_b}" \
    --temperature-a "${temperature_a}" \
    --temperature-b "${temperature_b}" \
    --alpha "${alpha}" \
    --config-path "${CONFIG_PATH}"
