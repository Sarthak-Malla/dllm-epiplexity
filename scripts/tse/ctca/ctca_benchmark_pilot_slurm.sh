#!/bin/bash
# Submit from the repository root. Use baseline with one GPU or ctca with two.
#SBATCH --job-name=ctca-benchmark-pilot
#SBATCH --output=/home/juan.guevara/naruto/dllm-epiplexity/.logs/%x_%A_%a.out
#SBATCH --error=/home/juan.guevara/naruto/dllm-epiplexity/.logs/%x_%A_%a.err
#SBATCH --array=0-5
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --exclude=gpu-12,gpu-37,gpu-56,gpu-62
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24

set -eo pipefail

REPO=/home/juan.guevara/naruto/dllm-epiplexity
PILOT_CONFIG="${REPO}/scripts/tse/configs/ctca_benchmark_pilot.conf"
mode="${1:-}"

case "${mode}" in
    preflight)
        cd "${REPO}"
        source /apps/local/conda_init.sh
        conda activate dllm
        export HF_ALLOW_CODE_EVAL=1
        exec python - "${REPO}/scripts/tse/configs" <<'PY'
"""Check task names and scorers with the pilot launcher's preflight mode."""

import sys

from lm_eval.tasks import TaskManager

manager = TaskManager(include_path=sys.argv[1])
for name in ("humaneval_instruct", "mbpp_instruct", "hendrycks_math500_answer_extracted"):
    config = manager._get_config(name)
    if config["output_type"] != "generate_until" or config["test_split"] != "test":
        raise ValueError(f"Unexpected evaluation setup for {name}")
    print(f"Ready: {name} (generation, test split, scorer loaded)", flush=True)
PY
        ;;
    baseline|ctca)
        : "${SLURM_ARRAY_TASK_ID:?Submit pilot jobs as a Slurm array}"
        if [[ ! "${SLURM_SUBMIT_DIR:-}" -ef "${REPO}" ]]; then
            printf 'Submit from %s so the evaluation launchers can find the repository.\n' "${REPO}" >&2
            exit 2
        fi
        if [[ "${mode}" == "baseline" ]]; then
            exec bash "${REPO}/scripts/tse/ctca/ctca_greedy_baseline_slurm.sh" --config "${PILOT_CONFIG}"
        fi
        exec bash "${REPO}/scripts/tse/ctca/ctca_static_gsm8k_slurm.sh" "${PILOT_CONFIG}"
        ;;
    *)
        printf 'Choose baseline, ctca, or preflight.\n' >&2
        exit 2
        ;;
esac
