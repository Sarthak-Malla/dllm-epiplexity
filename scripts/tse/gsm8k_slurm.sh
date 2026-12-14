#!/usr/bin/env bash
#SBATCH --job-name=tse-gsm8k
#SBATCH --output=.logs/%x_%j.out
#SBATCH --error=.logs/%x_%j.err
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --exclude=gpu-03,gpu-05,gpu-06,gpu-07,gpu-21,gpu-52,gpu-56
#SBATCH --time=03:00:00

set -eo pipefail

dry_run=false
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=true
    shift
fi

arms=(
    prompt_a prompt_b value_fusion position_fusion full_fusion
    identical_single identical_fusion temperature_single temperature_fusion
)
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    arm="${arms[$SLURM_ARRAY_TASK_ID]:-}"
    limit="${1:-20}"
else
    arm="${1:-full_fusion}"
    limit="${2:-20}"
fi
if [[ "$limit" != full && ! "$limit" =~ ^[1-9][0-9]*$ ]]; then
    echo "Sample limit must be a positive integer or 'full'." >&2
    exit 2
fi

group=()
case "$arm" in
    prompt_arms)
        group=("${arms[@]:0:5}")
        ;;
    control_arms)
        group=("${arms[@]:5}")
        ;;
esac

if [[ ${#group[@]} -gt 0 ]]; then
    child_options=()
    if "$dry_run"; then
        child_options+=(--dry-run)
    fi
    group_status=0
    for group_arm in "${group[@]}"; do
        if ! bash "${BASH_SOURCE[0]}" "${child_options[@]}" "$group_arm" "$limit"; then
            printf 'GSM8K arm failed: %s\n' "$group_arm" >&2
            group_status=1
        fi
    done
    exit "$group_status"
fi

instruction_a="Solve step by step."
instruction_b="Write the equations and check each calculation."
temperature_b=1.0
position_source=fused
token_source=fused
fusion_window=""

case "$arm" in
    prompt_a)
        position_source=a
        token_source=a
        ;;
    prompt_b)
        position_source=b
        token_source=b
        ;;
    value_fusion)
        position_source=a
        ;;
    position_fusion)
        token_source=a
        ;;
    full_fusion)
        ;;
    early_fusion) fusion_window=early ;;
    late_fusion) fusion_window=late ;;
    steps_*|window_*) fusion_window=interval ;;
    identical_single|identical_fusion|temperature_single|temperature_fusion)
        instruction_a=""
        instruction_b=""
        if [[ "$arm" == identical_single ]]; then
            position_source=a
            token_source=a
        fi
        if [[ "$arm" == temperature_* ]]; then
            temperature_b=0.7
        fi
        if [[ "$arm" == temperature_single ]]; then
            position_source=b
            token_source=b
        fi
        ;;
    *)
        printf 'Unknown arm: %s\nAvailable arms: %s\n' "$arm" "${arms[*]}" >&2
        exit 2
        ;;
esac

worktree="${TSE_SWEEP_SOURCE:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}}"
harness="$worktree/lm-evaluation-harness"
if [[ ! -f "$harness/lm_eval/__init__.py" || ! -f "$worktree/dllm/pipelines/tse/eval.py" ]]; then
    echo "Run from the TSE worktree with its lm-evaluation-harness initialized." >&2
    exit 2
fi
cd -- "$worktree"

checkpoint=GSAI-ML/LLaDA-8B-Instruct
auxiliary_checkpoint=""
study_args=()
if [[ -n "${TSE_STUDY_DIR:-}" ]]; then
    if [[ "$limit" != full || ! "$arm" =~ ^(prompt_a|prompt_b|full_fusion|early_fusion|late_fusion|steps_[0-9]{2}_[0-9]{2}|window_[1-4])$ ]]; then
        echo "Unsupported arm or question limit for a GSM8K study." >&2
        exit 2
    fi
    study_dir="$(cd -- "$TSE_STUDY_DIR" && pwd)"
    if [[ "$study_dir" == *,* ]]; then
        echo "The study path cannot contain commas." >&2
        exit 2
    fi
    study_manifest="$study_dir/manifest.json"
    phase="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["phase"])' "$study_manifest")"
    if [[ "$phase" != fusion_windows && -n "$fusion_window" ]]; then
        echo "Window arms require a fusion-window manifest." >&2
        exit 2
    fi
    checkpoint="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["snapshot"])' "$study_manifest")"
    checkpoint_b="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("snapshot_b", ""))' "$study_manifest")"
    if [[ -n "$checkpoint_b" && "$phase" != fusion_windows ]]; then
        instruction_a="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["instruction"])' "$study_manifest")"
        instruction_b="$instruction_a"
        case "$arm" in
            prompt_a) echo "The cross-checkpoint study reuses the archived A scores." >&2; exit 2 ;;
            prompt_b) checkpoint="$checkpoint_b" ;;
            full_fusion|early_fusion|late_fusion|steps_*) auxiliary_checkpoint="$checkpoint_b" ;;
        esac
    fi
    study_args=(--samples "$study_dir/samples.json")
elif [[ -n "$fusion_window" ]]; then
    echo "Set TSE_STUDY_DIR to a prepared fusion-window study." >&2
    exit 2
fi
canvas_size=256
model_args="pretrained=$checkpoint,dtype=bfloat16,max_new_tokens=$canvas_size,steps=64,block_size=$canvas_size"
model_args+=",instruction_a=$instruction_a,instruction_b=$instruction_b"
model_args+=",position_source=$position_source,token_source=$token_source,alpha=0.5,temperature_a=1.0,temperature_b=$temperature_b"
if [[ -n "$auxiliary_checkpoint" ]]; then
    model_args+=",pretrained_b=$auxiliary_checkpoint"
fi
if [[ "${phase:-}" == fusion_windows ]]; then
    model_args="$(python3 - "$study_manifest" "$arm" <<'PY'
import json
import sys

path, arm = sys.argv[1:]
with open(path) as file:
    manifest = json.load(file)
generation = dict(arg.split("=", 1) for arg in
                  manifest.get("window_model_args", manifest["archived_model_args"]).split(","))
windows = manifest.get("fusion_intervals", {"early_fusion": "early", "late_fusion": "late"})
if arm in windows:
    generation["fusion_window"] = windows[arm]
elif arm not in manifest.get("window_controls", []):
    sys.exit(f"{arm} is not part of this window study")
elif arm == "prompt_a":
    generation.update(position_source="a", token_source="a")
    generation.pop("pretrained_b", None)
print(",".join(f"{key}={value}" for key, value in generation.items()))
PY
)"
fi
output_path="$worktree/.logs/tse-gsm8k/$arm/${SLURM_JOB_ID:-dry-run}"
if [[ -n "${study_dir:-}" ]]; then
    output_path="$study_dir/$arm"
    model_args+=",study_manifest=$study_manifest,study_arm=$arm,study_output=$output_path"
fi

eval_command=(
    python -u -m dllm.pipelines.tse.eval
    --model llada_tse --tasks gsm8k_cot --apply_chat_template --num_fewshot 5
    --batch_size 1 --seed 0 --log_samples
    --model_args "$model_args" --output_path "$output_path" "${study_args[@]}"
)
if [[ "$limit" != full ]]; then
    eval_command+=(--limit "$limit")
fi

printf 'GSM8K arm: %s | sample limit: %s\n' "$arm" "$limit"
printf '%q ' "${eval_command[@]}"
printf '\n'
if "$dry_run"; then
    exit 0
fi
: "${SLURM_JOB_ID:?Submit this launcher with sbatch for GPU evaluation.}"
if [[ -n "${study_dir:-}" ]]; then
    mkdir -- "$output_path"
    trap 'status=$?; printf "%s\n" "$status" > "$output_path/exit_status.tmp"; mv -- "$output_path/exit_status.tmp" "$output_path/exit_status"' EXIT
    printf '%q ' "${eval_command[@]}" > "$output_path/command.txt"
    export TSE_STUDY_OUTPUT="$output_path"
fi

if [[ -f "$HOME/.zshrc" ]]; then
    source "$HOME/.zshrc"
fi
source /apps/local/conda_init.sh
conda activate dllm
export PYTHONPATH="$harness:$worktree:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

if [[ -n "${study_dir:-}" ]]; then
    python "$worktree/scripts/tse/gsm8k_study.py" check "$study_dir"
    printf 'GPU status on %s\n' "$(hostname)"
    timeout --kill-after=5s 15s nvidia-smi ||
        printf 'nvidia-smi exited with status %s. Checking CUDA through PyTorch next.\n' "$?" >&2
    export HF_DATASETS_OFFLINE=1
    exec python "$worktree/scripts/tse/gsm8k_study.py" run "$study_dir" "$arm" -- "${eval_command[@]}"
else
    exec "${eval_command[@]}"
fi
