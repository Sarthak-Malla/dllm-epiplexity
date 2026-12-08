#!/bin/bash
# Submit from the repository root. Array slots 0 and 1 use LLaDA and Dream masters.
#SBATCH --job-name=tse-humaneval-ctca-union
#SBATCH --output=/home/juan.guevara/naruto/dllm-epiplexity/.logs/%x_%A_%a.out
#SBATCH --error=/home/juan.guevara/naruto/dllm-epiplexity/.logs/%x_%A_%a.err
#SBATCH --open-mode=append
#SBATCH --array=0,1
#SBATCH --time=18:00:00
#SBATCH --nodes=1
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --exclude=gpu-12,gpu-37,gpu-56,gpu-62,gpu-63
#SBATCH --gres=gpu:2
#SBATCH --mem=128G
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64

set -eo pipefail

REPO=/home/juan.guevara/naruto/dllm-epiplexity
CONFIG="${REPO}/scripts/tse/configs/ctca_humaneval_full_union.conf"
: "${SLURM_ARRAY_TASK_ID:?Submit this launcher as a Slurm array}"
if [[ ! "${SLURM_SUBMIT_DIR:-}" -ef "${REPO}" ]]; then
    printf 'Submit from %s so the evaluation launcher can find the repository.\n' "${REPO}" >&2
    exit 2
fi

exec bash "${REPO}/scripts/tse/ctca/ctca_static_gsm8k_slurm.sh" "${CONFIG}"
