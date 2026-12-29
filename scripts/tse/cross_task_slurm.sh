#!/usr/bin/env bash
#SBATCH --job-name=tse-cross-task
#SBATCH --output=.logs/%x_%j.out
#SBATCH --error=.logs/%x_%j.err
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --exclude=gpu-03,gpu-05,gpu-06,gpu-07,gpu-15,gpu-21,gpu-24,gpu-38,gpu-52,gpu-56
#SBATCH --time=12:00:00

set -euo pipefail

dry_run=false
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=true
    shift
fi
mode="${1:-}"
task="${2:-}"
arm="${3:-}"
fusion_policy="${4:-}"
case "$mode" in
    run) ;;
    smoke) task=ifeval; arm=fusion ;;
    *) echo 'Use run <humaneval|ifeval|gsm8k|gsm8k-prompts> <a|b|fusion> [jsd_lambda|log-prob] or smoke.' >&2; exit 2 ;;
esac

# Slurm runs a spooled copy of the script.
worktree="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd -- "$worktree"
[[ -f dllm/pipelines/tse/eval.py && -f lm-evaluation-harness/lm_eval/__init__.py ]]

checkpoint_a="$HOME/.cache/huggingface/hub/models--GSAI-ML--LLaDA-8B-Instruct/snapshots/08b83a6feb34df1a6011b80c3c00c7563e963b07"
checkpoint_b="$HOME/.cache/huggingface/hub/models--GSAI-ML--LLaDA-1.5/snapshots/84346fd91ba60252d260022201ad6fc5a3468fb2"
checkpoint="$checkpoint_a"
source=a
gpus=1
extra_model_args=''
case "$arm" in
    a) ;;
    b) checkpoint="$checkpoint_b" ;;
    fusion)
        source=fused
        gpus=2
        extra_model_args=",pretrained_b=$checkpoint_b"
        ;;
    *) echo 'Choose arm a, b, or fusion.' >&2; exit 2 ;;
esac

if [[ "$task" == gsm8k-prompts ]]; then
    checkpoint="$checkpoint_a"
    gpus=1
    extra_model_args=''
fi

eval_flags=()
fewshot=0
block_size=''
case "$task" in
    humaneval)
        benchmark=humaneval_instruct_llada
        canvas=512
        steps=128
        extra_model_args+=',suppress_tokens=[126081]'
        eval_flags+=(--confirm_run_unsafe_code)
        ;;
    ifeval)
        benchmark=ifeval_jsonl
        canvas=1280
        steps=320
        eval_flags+=(--include_path "$worktree/scripts/tse/ifeval_tasks")
        ;;
    gsm8k|gsm8k-prompts)
        benchmark=gsm8k_cot
        canvas=256
        steps=64
        block_size=16
        fewshot=5
        instruction_a='Solve step by step.'
        instruction_b="$instruction_a"
        if [[ "$task" == gsm8k-prompts ]]; then
            instruction_b='Write the equations and check each calculation.'
            if [[ "$arm" == b ]]; then
                source=b
            fi
        fi
        extra_model_args+=",instruction_a=$instruction_a,instruction_b=$instruction_b"
        eval_flags+=(--samples "$worktree/.logs/tse-study/main-full-gsm8k/samples.json")
        ;;
    *) echo 'Choose humaneval, ifeval, gsm8k, or gsm8k-prompts.' >&2; exit 2 ;;
esac

study="$worktree/.logs/tse-study/cross-task"
if [[ "$benchmark" == gsm8k_cot ]]; then
    study="$worktree/.logs/tse-study/gsm8k-block16"
fi
output_arm="$arm"
if [[ -n "$fusion_policy" ]]; then
    if [[ "$benchmark" != gsm8k_cot || "$arm" != fusion ]]; then
        echo 'Choose a fusion policy only for a GSM8K fusion arm.' >&2
        exit 2
    fi
    if [[ "$fusion_policy" == log-prob ]]; then
        output_arm=fusion-log-prob
        extra_model_args+=',log_prob=True,disagreement_penalty=0.0'
    elif [[ "$fusion_policy" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
        output_arm="fusion-jsd-$fusion_policy"
        extra_model_args+=",disagreement_penalty=$fusion_policy"
    else
        echo 'Choose log-prob or a nonnegative decimal jsd_lambda.' >&2
        exit 2
    fi
fi
job_label="${SLURM_JOB_ID:-dry-run}"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    if [[ "$benchmark" != ifeval_jsonl || "$mode" != run ||
          "${SLURM_ARRAY_TASK_MIN:-}" != 0 ||
          "${SLURM_ARRAY_TASK_MAX:-}" != "$((SLURM_ARRAY_TASK_COUNT - 1))" ]]; then
        echo 'Arrays require a full IFEval run and consecutive task IDs starting at zero.' >&2
        exit 2
    fi
    job_label="$SLURM_ARRAY_JOB_ID-$SLURM_ARRAY_TASK_ID"
fi
output="$study/$task/$output_arm/$mode-$job_label"
model_args="pretrained=$checkpoint,dtype=bfloat16,max_new_tokens=$canvas,steps=$steps,block_size=${block_size:-$canvas}"
model_args+=",position_source=$source,token_source=$source,alpha=0.5,temperature_a=1.0,temperature_b=1.0$extra_model_args"
model_args+=",trace_output=$output/trajectories.jsonl"
command=(
    srun --ntasks=1 --gres="gpu:$gpus" --cpus-per-task=24
    python -u -m dllm.pipelines.tse.eval --model llada_tse
    --tasks "$benchmark" --num_fewshot "$fewshot" --apply_chat_template --batch_size 1 --seed 0
    --log_samples --model_args "$model_args" --output_path "$output"
    "${eval_flags[@]}"
)
if [[ "$mode" == smoke || -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    command+=(--samples "$output/samples.json")
fi
printf '%q ' "${command[@]}"
printf '\n'
if "$dry_run"; then
    exit 0
fi
: "${SLURM_JOB_ID:?Submit from the TSE worktree with sbatch}"

mkdir -p -- "$(dirname -- "$output")"
mkdir -- "$output"
trap 'status=$?; printf "%s\n" "$status" > "$output/exit_status"' EXIT
printf '%q ' "${command[@]}" > "$output/command.txt"
git rev-parse HEAD > "$output/worktree-revision.txt"
git -C lm-evaluation-harness rev-parse HEAD > "$output/harness-revision.txt"
if [[ "${CONDA_PREFIX:-}" != "$HOME/.conda/envs/dllm" ]]; then
    set +u
    if [[ -f "$HOME/.zshrc" ]]; then source "$HOME/.zshrc"; fi
    source /apps/local/conda_init.sh
    conda activate dllm
    set -u
fi
export PYTHONPATH="$worktree/lm-evaluation-harness:$worktree"
export TOKENIZERS_PARALLELISM=false
if [[ "$task" == humaneval ]]; then
    export HF_ALLOW_CODE_EVAL=1
    # Keep multiprocessing sockets and code-evaluation scratch on the compute node.
    export TMPDIR="${SLURM_TMPDIR:-/tmp}"
fi

if [[ "$mode" == smoke ]]; then
    PYTHONPATH="$worktree/scripts/tse/ifeval_tasks:$PYTHONPATH" \
        python - "$checkpoint_a" "$output/samples.json" <<'PY'
"""Select the longest rendered prompt for the full-fusion IFEval smoke run."""
import json
import sys
from pathlib import Path

from dllm.utils import get_tokenizer
from ifeval_data import load_rows

tokenizer = get_tokenizer(model_name_or_path=sys.argv[1])
dataset = load_rows()


def prompt_length(row):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        continue_final_message=False,
    )
    return len(tokenizer(prompt)["input_ids"])


length, index = max((prompt_length(row), index) for index, row in enumerate(dataset))
print(f"IFEval smoke example {index}: {length} prompt tokens + 1280 canvas tokens", flush=True)
Path(sys.argv[2]).write_text(json.dumps({"ifeval_jsonl": [index]}) + "\n")
PY
elif [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    PYTHONPATH="$worktree/scripts/tse/ifeval_tasks:$PYTHONPATH" \
        python - "$output/samples.json" "$SLURM_ARRAY_TASK_ID" "$SLURM_ARRAY_TASK_COUNT" <<'PY'
"""Assign disjoint IFEval document IDs to a Slurm array."""
import json
import sys
from pathlib import Path

from ifeval_data import load_rows

output, index, num_shards = sys.argv[1:]
ids = list(range(int(index), len(load_rows()), int(num_shards)))
print(f"IFEval shard {index}/{num_shards}: {len(ids)} documents", flush=True)
Path(output).write_text(json.dumps({"ifeval_jsonl": ids}) + "\n")
PY
fi

"${command[@]}"
