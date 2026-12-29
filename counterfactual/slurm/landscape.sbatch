#!/bin/bash
#SBATCH --job-name=cf-landscape
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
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
index=${SLURM_ARRAY_TASK_ID:-0}
(( index >= 0 && index <= 4 )) || exit 2
if (( index == 0 )); then
    start=0; count=4
else
    start=$((4+23*(index-1))); count=23
fi
record_attempt E09 landscape "$start" "$count"
for task in gsm8k humaneval; do
    python -u -m counterfactual.experiments.diagnostic "$task" "$start" "$count" "$run_dir/$task.jsonl" --landscape
done
