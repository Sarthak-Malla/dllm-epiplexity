#!/bin/bash
#SBATCH --job-name=sa-ctca-stage06
#SBATCH --chdir=/home/juan.guevara/naruto/dllm-epiplexity
#SBATCH --output=.logs/%x-%j.out
#SBATCH --error=.logs/%x-%j.err
#SBATCH --time=01:20:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --gres=gpu:2
#SBATCH --mem=128G
#SBATCH --cpus-per-task=24
# Match the recent GSM8K top-32 CTCA launcher.
#SBATCH --exclude=gpu-06,gpu-15,gpu-21,gpu-38

set -eo pipefail

source /apps/local/anaconda3/etc/profile.d/conda.sh
conda activate /home/juan.guevara/.conda/envs/dllm
export HF_HUB_OFFLINE=1
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
export TOKENIZERS_PARALLELISM=false

exec python -u SA-CTCA/plan/validate_real.py \
    --out ".logs/sa-ctca-stage06-${SLURM_JOB_ID:?Submit this script with sbatch}.jsonl" "$@"
