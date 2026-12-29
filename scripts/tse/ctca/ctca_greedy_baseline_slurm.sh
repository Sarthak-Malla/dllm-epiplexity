#!/bin/bash
#SBATCH --job-name=ctca-gsm8k-greedy
#SBATCH --output=.logs/%x_%j.out
#SBATCH --error=.logs/%x_%j.err
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --exclude=gpu-37,gpu-62
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=24

set -eo pipefail

cd "${SLURM_SUBMIT_DIR}"
mkdir -p .logs
baseline_slot="${1:-}"
CONFIG_PATH="${2:-scripts/tse/configs/ctca_gsm8k_greedy.conf}"
if [[ "${baseline_slot}" == "--config" ]]; then
    CONFIG_PATH="${2:?Pass the baseline config path after --config}"
    baseline_slot=""
fi
source "${CONFIG_PATH}"

baseline_slot="${baseline_slot:-${baseline_model:-}}"
case "${baseline_slot}" in
    a)
        pretrained="${model_a}"
        probability_temperature="${temperature_a}"
        ;;
    b)
        pretrained="${model_b}"
        probability_temperature="${temperature_b}"
        ;;
    *)
        echo "Pass a for Model A, b for Model B, or --config with a baseline config." >&2
        exit 2
        ;;
esac

source /apps/local/conda_init.sh
conda activate dllm
set -u
export TOKENIZERS_PARALLELISM=false

RESULT_PATH=".logs/ctca_${task}_${experiment_name}_greedy_${baseline_slot}_${SLURM_JOB_ID}.json"
RUN_NAME="baseline-${task}-${experiment_name}-${baseline_slot}-${SLURM_JOB_ID}"
MODEL_ARGS="pretrained=${pretrained},dtype=${dtype},max_new_tokens=${max_new_tokens},steps=${steps},block_size=${block_size},temperature_a=${probability_temperature},temperature=${temperature:-0.0},remasking=${remasking:-low_confidence},stochastic_transfer=${stochastic_transfer:-false}"
if [[ -n "${begin_suppress_tokens:-}" ]]; then
    MODEL_ARGS+=",begin_suppress_tokens=${begin_suppress_tokens}"
fi
eval_args=(
    --model tse_llada
    --model_args "${MODEL_ARGS}"
    --tasks "${task}"
    --num_fewshot "${num_fewshot}"
    --batch_size "${batch_size:-1}"
    --apply_chat_template
)
if [[ -n "${task_include_path:-}" ]]; then
    eval_args+=(--include_path "${task_include_path}")
fi
if [[ -n "${eval_gen_kwargs:-}" ]]; then
    eval_args+=(--gen_kwargs "${eval_gen_kwargs}")
fi
if [[ "${confirm_run_unsafe_code:-false}" == "true" ]]; then
    export HF_ALLOW_CODE_EVAL=1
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
python -m dllm.pipelines.tse.eval "${eval_args[@]}"

if [[ "${log_eval_wandb:-true}" == "false" ]]; then
    exit 0
fi
python scripts/tse/log_eval_to_wandb.py \
    --result-path "${RESULT_PATH}" \
    --project "${progress_wandb_project:-${WANDB_PROJECT:-dllm-ensemble}}" \
    --entity "${progress_wandb_entity:-${WANDB_ENTITY:-}}" \
    --run-name "${RUN_NAME}" \
    --mode greedy_baseline \
    --model-a "${pretrained}" \
    --probability-temperature "${probability_temperature}" \
    --config-path "${CONFIG_PATH}"
