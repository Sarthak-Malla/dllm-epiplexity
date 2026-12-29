#!/usr/bin/env bash
#SBATCH --job-name=tse-gsm8k-replay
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
#SBATCH --time=00:30:00

# From the TSE ensemble worktree, submit with sbatch or inspect with --dry-run.
set -euo pipefail

worktree="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
revision=e0712df6b0a601c0c22656a1e661e0fd497b7000
studies="$worktree/.logs/tse-study"
study="$studies/prompt-commit-replay-264"
source_parent="$worktree/.logs/tse-source"
replay_source="$source_parent/$revision"
mode="${1:-run}"
case "$mode" in
    run|--prepare|--dry-run) ;;
    *) echo "Use --prepare, --dry-run, or submit with sbatch." >&2; exit 2 ;;
esac

mkdir -p -- "$study" "$source_parent"
(
    flock 9
    if [[ ! -d "$replay_source" ]]; then
        staging="$(mktemp -d "$source_parent/replay.XXXXXXXX")"
        trap 'rm -rf -- "$staging"' EXIT
        git -C "$worktree" archive "$revision" | tar -xf - -C "$staging"
        printf '%s\n' "$revision" > "$staging/.tse-source-revision"
        if [[ -d "$staging/lm-evaluation-harness" ]]; then
            rmdir -- "$staging/lm-evaluation-harness"
        fi
        ln -s -- "$worktree/lm-evaluation-harness" "$staging/lm-evaluation-harness"
        mv -T -- "$staging" "$replay_source"
    fi
) 9>"$source_parent/.export-$revision.lock"
[[ "$(<"$replay_source/.tse-source-revision")" == "$revision" ]]

if [[ "${CONDA_PREFIX:-}" != "$HOME/.conda/envs/dllm" ]]; then
    set +u
    if [[ -f "$HOME/.zshrc" ]]; then source "$HOME/.zshrc"; fi
    source /apps/local/conda_init.sh
    conda activate dllm
    set -u
fi
export PYTHONPATH="$replay_source/lm-evaluation-harness:$replay_source"
export TOKENIZERS_PARALLELISM=false HF_DATASETS_OFFLINE=1
cd -- "$replay_source"
plan="$study/plan.json"
(
    flock 8
    if [[ ! -f "$plan" ]]; then
        python -m dllm.pipelines.tse.commit_replay prepare "$studies" "$plan"
    fi
) 8>"$study/.prepare.lock"

if [[ "$mode" == --prepare ]]; then
    printf 'Replay ready at %s\n' "$plan"
    exit
fi
output="$study/job-${SLURM_JOB_ID:-dry-run}"
command=(python -u -m dllm.pipelines.tse.commit_replay run "$plan" "$output")
printf '%q ' "${command[@]}"
printf '\n'
if [[ "$mode" == --dry-run ]]; then
    exit
fi
: "${SLURM_JOB_ID:?Submit this launcher with sbatch for GPU evaluation}"
exec srun --ntasks=1 --gres=gpu:1 --cpus-per-task=24 "${command[@]}"
