#!/usr/bin/env bash
#SBATCH --job-name=tse-gsm8k-window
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
#SBATCH --exclude=gpu-03,gpu-05,gpu-06,gpu-07,gpu-21,gpu-52,gpu-56
#SBATCH --time=07:00:00

# Submit with the prepared study directory. Request two GPUs for checkpoint fusion.
set -euo pipefail

worktree="${TSE_SWEEP_SOURCE:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}}"
study_dir="$(cd -- "${1:?Specify the prepared equal-budget study directory}" && pwd)"
mode=()
if [[ "${2:-}" == --dry-run ]]; then
    mode=(--dry-run)
    index="${3:?Specify a dry-run array index}"
else
    index="${SLURM_ARRAY_TASK_ID:?Submit this launcher as a Slurm array}"
fi
arm="$(python3 - "$study_dir/manifest.json" "$index" <<'PY'
import json
import sys

with open(sys.argv[1]) as file:
    manifest = json.load(file)
arms = [*manifest["fusion_intervals"], *manifest.get("window_controls", [])]
index = int(sys.argv[2])
if not 0 <= index < len(arms):
    sys.exit("Array index does not select an interval in the study manifest")
print(arms[index])
PY
)"

# The shared launcher handles an explicit arm and writes the pinned evaluation command.
exec env -u SLURM_ARRAY_TASK_ID TSE_STUDY_DIR="$study_dir" \
    bash "$worktree/scripts/tse/gsm8k_slurm.sh" "${mode[@]}" "$arm" full
