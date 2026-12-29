#!/bin/bash
#SBATCH --job-name=sa-ctca-gsm8k-pilot
#SBATCH --chdir=/home/juan.guevara/naruto/dllm-epiplexity
#SBATCH --output=.logs/%x-%A_%a.out
#SBATCH --error=.logs/%x-%A_%a.err
#SBATCH --array=0-3
#SBATCH --time=00:45:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --gres=gpu:2
#SBATCH --mem=128G
#SBATCH --cpus-per-task=24
#SBATCH --exclude=gpu-06,gpu-15,gpu-21,gpu-38

set -eo pipefail

if [[ ! "${SLURM_SUBMIT_DIR:-}" -ef "$PWD" ]]; then
    printf 'Submit this pilot from %s.\n' "$PWD" >&2
    exit 2
fi
exec bash scripts/tse/ctca/ctca_static_gsm8k_slurm.sh scripts/tse/configs/sa_ctca_gsm8k_pilot.conf
