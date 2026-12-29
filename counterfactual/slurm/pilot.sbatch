#!/bin/bash
#SBATCH --job-name=cf-transfer
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --exclude=gpu-03,gpu-06,gpu-07,gpu-15,gpu-21,gpu-38,gpu-52,gpu-55,gpu-56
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
case "${1:-smoke}" in
    smoke) start=100; count=4; shards=1 ;;
    pilot)
        shards=${2:-1}
        [[ "$shards" =~ ^[123]$ ]] || exit 2
        first=$((SLURM_ARRAY_TASK_ID * shards))
        (( first >= 0 && first < 16 )) || exit 2
        if (( first + shards > 16 )); then shards=$((16-first)); fi
        start=$((100+16*first))
        count=16
        ;;
    *) exit 2 ;;
esac
record_attempt E01 "${1:-smoke}" "$start" "$((count*shards))"
python -u counterfactual/pilot.py "$start" "$count" "$run_dir/${1:-smoke}-$SLURM_JOB_ID.jsonl" --shards "$shards"
