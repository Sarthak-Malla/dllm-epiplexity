#!/usr/bin/env bash
#SBATCH --job-name=tse-gsm8k-quarter
#SBATCH --output=.logs/%x_%A_%a.out
#SBATCH --error=.logs/%x_%A_%a.err
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --exclude=gpu-03,gpu-05,gpu-06,gpu-07,gpu-15,gpu-21,gpu-24,gpu-38,gpu-52,gpu-56
#SBATCH --time=07:00:00

# Submit from the TSE ensemble worktree. Use --gres=gpu:2 for checkpoint fusion.
set -euo pipefail

worktree="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
revision=e28f728fe4e44105a99ff2123f4da83a766a4d74
source_parent="$worktree/.logs/tse-source"
export TSE_SWEEP_SOURCE="$source_parent/$revision"

ensure_source() (
    mkdir -p -- "$source_parent"
    exec 9>"$source_parent/.export-$revision.lock"
    flock 9
    if [[ ! -d "$TSE_SWEEP_SOURCE" ]]; then
        snapshot="$(mktemp -d "$source_parent/export.XXXXXXXX")"
        trap 'rm -rf -- "$snapshot"' EXIT
        git -C "$worktree" archive "$revision" | tar -xf - -C "$snapshot"
        printf '%s\n' "$revision" > "$snapshot/.tse-source-revision"
        if [[ -d "$snapshot/lm-evaluation-harness" ]]; then
            rmdir -- "$snapshot/lm-evaluation-harness"
        fi
        ln -s -- "$worktree/lm-evaluation-harness" "$snapshot/lm-evaluation-harness"
        mv -T -- "$snapshot" "$TSE_SWEEP_SOURCE"
    fi
    if [[ ! -f "$TSE_SWEEP_SOURCE/.tse-source-revision" ||
          "$(<"$TSE_SWEEP_SOURCE/.tse-source-revision")" != "$revision" ]]; then
        echo "The pinned source export is incomplete or has the wrong revision." >&2
        exit 2
    fi
)

prepare_study() (
    local output="$1" archive="$2" reuse="$3" parent staging
    shift 3
    parent="$(dirname -- "$output")"
    mkdir -p -- "$parent"
    exec 8>"$parent/.${output##*/}.prepare.lock"
    flock 8
    if [[ -f "$output/manifest.json" && -f "$output/samples.json" && "$reuse" == yes ]]; then
        exit 0
    fi
    if [[ -e "$output" ]]; then
        printf 'Study directory %s already exists. Use a new directory for preparation.\n' "$output" >&2
        exit 2
    fi
    staging="$(mktemp -d "$parent/.quarter-prepare.XXXXXXXX")"
    trap 'rm -rf -- "$staging"' EXIT
    if [[ -f /home/juan.guevara/.zshrc ]]; then source /home/juan.guevara/.zshrc; fi
    source /apps/local/conda_init.sh
    conda activate dllm
    python "$TSE_SWEEP_SOURCE/scripts/tse/gsm8k_study.py" \
        prepare "$staging/study" --equal-budget --fusion-windows-from "$archive" "$@"
    mv -T -- "$staging/study" "$output"
    printf 'Study ready at %s\n' "$output"
)

if [[ "${1:-}" == --prepare ]]; then
    output="$(realpath -m -- "${2:?Specify the new study directory}")"
    archive="${3:?Specify the completed GSM8K study directory}"
    shift 3
    ensure_source
    prepare_study "$output" "$archive" no "$@"
    exit
fi

study_dir="$(realpath -m -- "${1:?Specify the study directory}")"
shift
ensure_source
if [[ ! -f "$study_dir/manifest.json" || ! -f "$study_dir/samples.json" ]]; then
    case "${study_dir##*/}" in
        prompt-window-sweep-quarters) archive=main-full-gsm8k ;;
        checkpoint-window-sweep-quarters) archive=cross-checkpoint-full-gsm8k ;;
        *)
            echo "Use --prepare with an archive for a custom study directory." >&2
            exit 2
            ;;
    esac
    prepare_study "$study_dir" "$worktree/.logs/tse-study/$archive" yes
fi
exec bash "$TSE_SWEEP_SOURCE/scripts/tse/gsm8k_window_sweep_slurm.sh" "$study_dir" "$@"
