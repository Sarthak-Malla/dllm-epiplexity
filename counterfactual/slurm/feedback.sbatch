#!/bin/bash
#SBATCH --job-name=cf-feedback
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
export CF_SPLIT_LOGS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
source counterfactual/slurm/record.sh

case "${1:-}" in
  fit)
    [[ $# == 1 && -z "${SLURM_ARRAY_TASK_ID:-}" ]] || exit 2
    record_attempt E15 feedback-fit 0 192
    python -u -m counterfactual.experiments.feedback --folder "$run_dir"
    ;;
  eval)
    [[ $# == 2 && "$2" =~ ^job-[0-9]+-r[0-9]+$ ]] || exit 2
    index=${SLURM_ARRAY_TASK_ID:-0}
    [[ "$index" =~ ^[0-4]$ ]] || exit 2
    starts=(0 4 35 66 97)
    counts=(4 31 31 31 31)
    record_attempt E15 feedback-eval "${starts[index]}" "${counts[index]}"
    python -u -m counterfactual.experiments.feedback --folder "$run_dir" --fit "$2"
    ;;
  *) echo 'Expected fit or eval job-ID-rN' >&2; exit 2 ;;
esac
