#!/usr/bin/env bash
#SBATCH --job-name=tse-gsm8k-ablation
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --exclude=gpu-03,gpu-05,gpu-06,gpu-07,gpu-15,gpu-21,gpu-24,gpu-38,gpu-52,gpu-56
#SBATCH --time=07:00:00

# Submit from the worktree with sbatch and pass position_fusion or value_fusion.
set -eo pipefail

worktree="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
main="$worktree/.logs/tse-study/main-full-gsm8k"
ablation="$worktree/.logs/tse-study/main-full-gsm8k-ablations"
cd "$worktree"

arm="${1:?Specify position_fusion or value_fusion}"
case "$arm" in
    position_fusion) position_source=fused; token_source=a ;;
    value_fusion) position_source=a; token_source=fused ;;
    *) printf 'Unknown ablation arm %s\n' "$arm" >&2; exit 2 ;;
esac

dry_run=false
if [[ "${2:-}" == --dry-run ]]; then
    dry_run=true
fi
job_output="$ablation/$arm/${SLURM_JOB_ID:-dry-run}"

baseline_results=("$main"/full_fusion/*/results_*.json)
[[ ${#baseline_results[@]} == 1 && -f "${baseline_results[0]}" ]]
model_args="$(jq -er .config.model_args "${baseline_results[0]}")"
model_args="${model_args%%,study_manifest=*}"
[[ "$model_args" == *,max_new_tokens=256,steps=64,block_size=256,* ]]
model_args="${model_args/position_source=fused/position_source=$position_source}"
model_args="${model_args/token_source=fused/token_source=$token_source}"

if ! "$dry_run"; then
    : "${SLURM_JOB_ID:?Submit this script with sbatch}"
    mkdir -p "$ablation/$arm"
    mkdir "$job_output"
    trap 'status=$?; printf "%s\n" "$status" > "$job_output/exit_status"' EXIT

    jq -r '.source_sha256 | to_entries[] | select(.key | startswith("dllm/")) | [.value, .key] | join("  ")' "$main/manifest.json" | sha256sum -c
    [[ "$(git -C "$worktree/lm-evaluation-harness" rev-parse HEAD)" == "$(jq -r .harness_revision "$main/manifest.json")" ]]

    if [[ -f ~/.zshrc ]]; then source ~/.zshrc; fi
    source /apps/local/conda_init.sh
    conda activate dllm
    export PYTHONPATH="$worktree/lm-evaluation-harness:$worktree${PYTHONPATH:+:$PYTHONPATH}"
    export TOKENIZERS_PARALLELISM=false
    export HF_DATASETS_OFFLINE=1
fi

shard_logs=()
for shard in 0 1; do
    shard_output="$job_output/shard-$shard"
    shard_manifest="$ablation/shard-$shard/manifest.json"
    shard_samples="$ablation/shard-$shard/samples.json"
    shard_model_args="$model_args,study_manifest=$shard_manifest,study_arm=$arm,study_output=$shard_output"
    command=(
        python -u -m dllm.pipelines.tse.eval
        --model llada_tse --tasks gsm8k_cot --apply_chat_template --num_fewshot 5
        --batch_size 1 --seed 0 --log_samples
        --model_args "$shard_model_args" --output_path "$shard_output" --samples "$shard_samples"
    )
    printf '%q ' "${command[@]}"
    printf '\n'
    if "$dry_run"; then continue; fi

    mkdir "$shard_output"
    printf '%q ' "${command[@]}" > "$shard_output/command.txt"
    printf '\n' >> "$shard_output/command.txt"
    export TSE_STUDY_OUTPUT="$shard_output"
    srun --ntasks=1 --gres=gpu:1 --cpus-per-task=24 --time=03:00:00 "${command[@]}"
    shard_logs+=("$shard_output/questions.jsonl")
done

if ! "$dry_run"; then
    cat "${shard_logs[@]}" > "$job_output/questions.jsonl.tmp"
    diff -u \
        <(jq -r '[.doc_id, .doc_hash] | @tsv' "$main/full_fusion/questions.jsonl" | sort -n) \
        <(jq -r '[.doc_id, .doc_hash] | @tsv' "$job_output/questions.jsonl.tmp" | sort -n)
    mv "$job_output/questions.jsonl.tmp" "$job_output/questions.jsonl"
    printf 'Verified full coverage against the main run for %s\n' "$arm"
fi
