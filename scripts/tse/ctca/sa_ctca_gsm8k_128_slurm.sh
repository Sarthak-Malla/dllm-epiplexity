#!/bin/bash
#SBATCH --job-name=sa-ctca-gsm8k128
#SBATCH --chdir=/home/juan.guevara/naruto/dllm-epiplexity
#SBATCH --output=.logs/%x-%A_%a.out
#SBATCH --error=.logs/%x-%A_%a.err
#SBATCH --array=0-3
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:2
#SBATCH --mem=128G
#SBATCH --cpus-per-task=24
#SBATCH --exclude=gpu-06,gpu-15,gpu-21,gpu-38,gpu-55

set -eo pipefail

if [[ ! "${SLURM_SUBMIT_DIR:-}" -ef "$PWD" ]]; then
    printf 'Submit the comparison from %s.\n' "$PWD" >&2
    exit 2
fi

export HF_HUB_OFFLINE=1
export SA_CTCA_GSM8K_GROUP="${1:-ensemble}"
config=scripts/tse/configs/sa_ctca_gsm8k_128.conf
case "${SA_CTCA_GSM8K_GROUP}" in
    ensemble) exec bash scripts/tse/ctca/ctca_static_gsm8k_slurm.sh "$config" ;;
    standalone) exec bash scripts/tse/ctca/ctca_greedy_baseline_slurm.sh --config "$config" ;;
    *) printf 'Expected ensemble or standalone.\n' >&2; exit 2 ;;
esac
