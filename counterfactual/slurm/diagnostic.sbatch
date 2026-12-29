#!/bin/bash
#SBATCH --job-name=cf-diagnostic
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --exclude=gpu-03,gpu-06,gpu-07,gpu-15,gpu-21,gpu-38,gpu-52,gpu-56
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
if [[ "${1:-}" == pair ]]; then
    index=${SLURM_ARRAY_TASK_ID:-0}
    (( index >= 0 && index <= 5 )) || exit 2
    if (( index == 0 )); then
        start=0; count=4
    else
        start=$((4+12*(index-1))); count=12
    fi
    record_attempt E02 pair "$start" "$count"
    for task in gsm8k humaneval; do
        output="$run_dir/pair-$index-$task-$SLURM_JOB_ID.jsonl"
        echo "$task $start $count $output"
        python -u counterfactual/diagnostic.py "$task" "$start" "$count" "$output"
    done
    exit 0
fi
task=${1:?choose gsm8k, humaneval, ifeval or pair}
mode=${2:-smoke}
case "$mode" in
    smoke) start=0; count=2 ;;
    study) start=$((16*SLURM_ARRAY_TASK_ID)); count=16 ;;
    *) exit 2 ;;
esac
record_attempt E03 "$task-$mode" "$start" "$count"
python -u counterfactual/diagnostic.py "$task" "$start" "$count" "$run_dir/diag-$mode-$task-$SLURM_JOB_ID.jsonl"
