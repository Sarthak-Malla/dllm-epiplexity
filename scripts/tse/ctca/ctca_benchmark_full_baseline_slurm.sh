#!/bin/bash
# Submit from the repository root. The default array runs HumanEval and MATH-500.
# Submit MBPP separately with --array=2 --time=28:00:00 for LLaDA
# and --array=3 --time=08:00:00 for Dream.
#SBATCH --job-name=tse-full-baseline
#SBATCH --output=/home/juan.guevara/naruto/dllm-epiplexity/.logs/%x_%A_%a.out
#SBATCH --error=/home/juan.guevara/naruto/dllm-epiplexity/.logs/%x_%A_%a.err
#SBATCH --open-mode=append
#SBATCH --array=0,1,4,5
#SBATCH --time=06:00:00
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
CONFIG="${REPO}/scripts/tse/configs/ctca_benchmark_full_baseline.conf"
BASELINE="${REPO}/scripts/tse/ctca/ctca_greedy_baseline_slurm.sh"
index="${SLURM_ARRAY_TASK_ID:?Submit this launcher as a Slurm array}"
if [[ ! "${SLURM_SUBMIT_DIR:-}" -ef "${REPO}" ]]; then
    printf 'Submit from %s so the evaluation launcher can find the repository.\n' "${REPO}" >&2
    exit 2
fi
if (( $# != 0 )); then
    printf 'Submit this launcher without script arguments.\n' >&2
    exit 2
fi
printf 'Slurm job %s, array %s task %s, node %s, restart %s\n' \
    "${SLURM_JOB_ID}" "${SLURM_ARRAY_JOB_ID}" "${index}" "${SLURMD_NODENAME:-${HOSTNAME}}" "${SLURM_RESTART_COUNT:-0}"

exec bash "${BASELINE}" --config "${CONFIG}"
