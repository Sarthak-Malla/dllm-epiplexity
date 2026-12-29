#!/bin/bash
#SBATCH --job-name=cf-validation
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --exclude=gpu-15,gpu-21,gpu-38
#SBATCH --output=/home/juan.guevara/naruto/dllm-counterfactual/.logs/%x-%j.out
#SBATCH --error=/home/juan.guevara/naruto/dllm-counterfactual/.logs/%x-%j.err
#SBATCH --open-mode=append
set -eo pipefail
cd /home/juan.guevara/naruto/dllm-counterfactual
if [[ -f ~/.zshrc ]]; then source ~/.zshrc; else source /apps/local/conda_init.sh; fi
conda activate dllm
set -u
export CF_SPLIT_LOGS=1
source counterfactual/slurm/record.sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
case "${SLURM_ARRAY_TASK_ID:-0}" in
    0) start=0; count=4 ;;
    1) start=4; count=43 ;;
    2) start=47; count=43 ;;
    *) exit 2 ;;
esac
record_attempt E09h validation "$start" "$count"
python -u -m counterfactual.experiments.validation --folder "$run_dir" --first "$start"
