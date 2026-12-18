#!/bin/bash
# Submit from the repository root. Array slots 0 and 1 use LLaDA and Dream masters.
#SBATCH --job-name=tse-gsm8k-0shot-ctca-256-top32
#SBATCH --output=/home/juan.guevara/naruto/dllm-epiplexity/.logs/%x_%A_%a.out
#SBATCH --error=/home/juan.guevara/naruto/dllm-epiplexity/.logs/%x_%A_%a.err
#SBATCH --open-mode=append
#SBATCH --array=0,1
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --gres=gpu:2
#SBATCH --mem=128G
#SBATCH --ntasks-per-node=1
#SBATCH --exclude=gpu-03,gpu-05,gpu-06,gpu-07,gpu-15,gpu-21,gpu-24,gpu-38,gpu-52,gpu-56
#SBATCH --cpus-per-task=24

set -eo pipefail

REPO=/home/juan.guevara/naruto/dllm-epiplexity
CONFIG="${1:-${REPO}/scripts/tse/configs/ctca_gsm8k_256_top32.conf}"
if [[ ! "${SLURM_SUBMIT_DIR:-}" -ef "${REPO}" ]]; then
    printf 'Submit from %s so the evaluation launcher can find the repository.\n' "${REPO}" >&2
    exit 2
fi

exec bash "${REPO}/scripts/tse/ctca/ctca_static_gsm8k_slurm.sh" "${CONFIG}"
