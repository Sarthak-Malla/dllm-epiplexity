#!/bin/bash

# Shared launcher: corrected seed, no lookahead, most confident candidate (N=4),
# decoded with the same prompt, canvas and block size as the native baselines.
# Submit run_gsm8k_block16.slurm.sh or run_humaneval_full_canvas.slurm.sh instead.
#
# MAXCONF_SETTING   gsm8k_5shot | gsm8k_0shot | humaneval | humaneval_suppressed
# MAXCONF_LIMIT     optional number of examples for a quick check
# MAXCONF_RUN_TAG   optional tag for a fresh result directory (default: v1)
# MAXCONF_DRY_RUN   set to 1 to print the settings without launching

# Conda CUDA hooks reference optional unset variables, so do not enable -u.
set -eo pipefail

repo=/home/juan.guevara/naruto/dllm-maxconf
checkpoint=/home/juan.guevara/.cache/huggingface/hub/models--GSAI-ML--LLaDA-8B-Instruct/snapshots/08b83a6feb34df1a6011b80c3c00c7563e963b07
setting=${MAXCONF_SETTING:-}
limit=${MAXCONF_LIMIT:-}
run_tag=${MAXCONF_RUN_TAG:-v1}
num_gpu=${SLURM_GPUS_ON_NODE:-1}
seed=42

# Suppression follows each baseline exactly: 126336 is the mask token, while
# 126081 and 126348 are the end-of-text and end-of-turn tokens.
suppress_tokens=[]
begin_suppress_tokens=[]
unsafe_code_arguments=()
case "${setting}" in
    gsm8k_5shot)
        task=gsm8k_cot; num_fewshot=5; max_new_tokens=256; block_size=16
        baseline="native, 4 tokens/step: 893/1319 = 67.70% (job 437570, W&B n619xs6t)"
        ;;
    gsm8k_0shot)
        task=gsm8k_cot; num_fewshot=0; max_new_tokens=256; block_size=16
        suppress_tokens=[126336]
        baseline="native, 1 token/step: 1032/1319 = 78.24% (W&B c7jdn52s)"
        ;;
    humaneval)
        task=humaneval_instruct; num_fewshot=0; max_new_tokens=768; block_size=768
        baseline="native, 2 tokens/step: 30/164 = 18.29% (job 448908, W&B ee3xh91h)"
        ;;
    humaneval_suppressed)
        task=humaneval_instruct; num_fewshot=0; max_new_tokens=768; block_size=768
        begin_suppress_tokens="[126081;126348]"
        baseline="native, 2 tokens/step: 56/164 = 34.15% (job 466207, W&B bcdki4a3)"
        ;;
    *)
        echo "MAXCONF_SETTING must be gsm8k_5shot, gsm8k_0shot, humaneval, or humaneval_suppressed" >&2
        exit 2
        ;;
esac
if [ "${task}" = humaneval_instruct ]; then
    unsafe_code_arguments=(--confirm_run_unsafe_code)
fi
if [[ ! "${run_tag}" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "MAXCONF_RUN_TAG may contain only letters, numbers, dot, underscore, and dash" >&2
    exit 2
fi

limit_arguments=()
limit_name=
if [ -n "${limit}" ]; then
    if [[ ! "${limit}" =~ ^[1-9][0-9]*$ ]]; then
        echo "MAXCONF_LIMIT must be a positive integer" >&2
        exit 2
    fi
    limit_arguments=(--limit "${limit}")
    limit_name=-limit${limit}
fi

run_name=maxconf-${setting}-c${max_new_tokens}-b${block_size}${limit_name}-${run_tag}
run_directory=${repo}/eval_results/path_selection/maxconf_baseline_match/${run_name}
runtime_summary=${run_directory}/results.json_max_confidence_runtime.json

# Same method settings as W&B run ye5zuxbf (78.54%); only the canvas, block size,
# suppression and step logging differ. The group cap equals the block size, i.e.
# no separate cap. steps is ignored: decoding ends when the block is full.
model_args="pretrained=${checkpoint},dtype=bfloat16,load_in_4bit=false,max_length=4096,max_new_tokens=${max_new_tokens},steps=${max_new_tokens},block_size=${block_size},temperature=0.0,cfg_scale=0.0,stochastic_transfer=false,return_dict=true"
model_args+=",suppress_tokens=${suppress_tokens},begin_suppress_tokens=${begin_suppress_tokens}"
model_args+=",sampler_type=max_confidence,dependency_candidate_selector=max_confidence,proposal_strategy=dependency,candidate_budget=4,candidate_chunk_size=1"
model_args+=",dependency_seed_strategy=incoming,dependency_seed_entropy_weight=1.0,dependency_generation_seed=${seed}"
model_args+=",dependency_cardinality_strategy=entropy_budget,dependency_entropy_budget=2.0,dependency_max_action_size=${block_size},dependency_commit_k=1,dependency_size_scoring=per_token,dependency_immediate_cost_weight=1.0,dependency_size_penalty=0.0"
model_args+=",dependency_parallel_variant=soft_full,dependency_last_n_layers=4,dependency_direction=outgoing,dependency_target_weighting=entropy,dependency_position_temperature=1.0,dependency_confidence_exponent=0.0"
model_args+=",dependency_sink_filter_enabled=true,dependency_sink_quantile=0.99,dependency_zero_diagonal=true,dependency_renormalize_selected_keys=true,dependency_fallback_strategy=dependency_only"
model_args+=",dependency_conflict_normalization=max,dependency_conflict_penalty=1.0,dependency_hard_conflict_threshold=0.25,dependency_anchor_support_weight=1.0,dependency_anchor_confidence_threshold=0.8"
# Count passes and group sizes for every question, but keep no per-step records.
model_args+=",diagnostic_metadata=true,diagnostic_retention=none"

echo "Setting: ${setting} (${task}, ${num_fewshot}-shot, ${max_new_tokens} tokens, block ${block_size})"
echo "Suppressed tokens: always ${suppress_tokens}, while ranking ${begin_suppress_tokens}"
echo "Compare with: ${baseline}"
echo "GPUs: ${num_gpu}; limit: ${limit:-full}"
echo "Output: ${run_directory}"
if [ "${MAXCONF_DRY_RUN:-0}" = 1 ]; then
    echo "Model arguments: ${model_args}"
    exit 0
fi
if compgen -G "${run_directory}/results_*.json" > /dev/null; then
    echo "Scores already exist; skipping. Set MAXCONF_RUN_TAG for a fresh run."
    exit 0
fi

source /apps/local/conda_init.sh
conda activate dllm

export PYTHONPATH=${repo}
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=True
export TOKENIZERS_PARALLELISM=false
export WANDB_DIR=${repo}/.wandb
# Keep this short: the code grader's sockets must fit Linux's 108-byte limit.
export TMPDIR=/tmp/maxconf-${SLURM_JOB_ID:-manual}
mkdir -p "${run_directory}" "${WANDB_DIR}" "${TMPDIR}"
cd "${repo}"

# The response cache lets a job that crashes while scoring resume without decoding.
accelerate launch \
    --num_processes "${num_gpu}" \
    --num_machines 1 \
    --main_process_port "$((26000 + ${SLURM_JOB_ID:-0} % 14000))" \
    --mixed_precision no \
    --dynamo_backend no \
    "${repo}/examples/path_selection/eval.py" \
        --model llada_path_selection \
        --model_args "${model_args}" \
        --tasks "${task}" \
        --batch_size 1 \
        --device cuda \
        --seed 0,1234,1234,1234 \
        --apply_chat_template \
        --num_fewshot "${num_fewshot}" \
        --log_samples \
        "${unsafe_code_arguments[@]}" \
        "${limit_arguments[@]}" \
        --wandb_args "project=dllm-selection-ensemble,name=${run_name},group=maxconf-baseline-match,job_type=eval,dir=${WANDB_DIR}" \
        --wandb_config_args "setting=${setting},task=${task},num_fewshot=${num_fewshot},max_new_tokens=${max_new_tokens},block_size=${block_size},selector=max_confidence,seed_strategy=incoming,candidate_budget=4,entropy_budget=2.0,gpu_count=${num_gpu},evaluation_limit=${limit:-full},run_tag=${run_tag}" \
        --output_path "${run_directory}/results.json" \
        --use_cache "${run_directory}/responses.cache"

echo "Compare with: ${baseline}"
python - "${runtime_summary}" "${max_new_tokens}" <<'PY'
import json
import sys

summary = json.load(open(sys.argv[1]))["decoding_summary"]
passes = summary["mean_model_calls_per_example"]
print(f"Questions measured: {summary['unique_measured_examples']}")
if passes:
    print(f"Passes per question: {passes:.1f}; tokens per step: {int(sys.argv[2]) / passes:.2f}")
PY
