#!/bin/bash
#SBATCH --job-name=tie-gsm8k
#SBATCH --output=.logs/%x_%j.out
#SBATCH --error=.logs/%x_%j.err
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --exclude=gpu-03,gpu-06,gpu-52
#SBATCH -p cscc-gpu-p
#SBATCH -q cscc-gpu-qos
#SBATCH --gres=gpu:2
#SBATCH --mem=64G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64

set -eo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script via sbatch from the repository root}"
mkdir -p .logs

config_path="$PWD/scripts/tie/configs/gsm8k.conf"
if [[ $# -gt 0 && "$1" != -* ]]; then
    config_path="$1"
    shift
fi
if [[ ! -f "$config_path" ]]; then
    echo "TIE configuration file not found: $config_path" >&2
    exit 1
fi
source "$config_path"
: "${max_new_tokens:?max_new_tokens is required}"
: "${block_size:?block_size is required}"
: "${tokens_per_step:?tokens_per_step is required}"

source /apps/local/conda_init.sh
conda activate dllm
set -u

export PYTHONPATH="$PWD/lm-evaluation-harness:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_ORDER=PCI_BUS_ID

result_path="$PWD/.logs/tie_gsm8k_${SLURM_JOB_ID}.json"

# Report GPU status inside the same Slurm step as the evaluator.
srun --ntasks=1 --gpus-per-task=2 --gpu-bind=none \
    bash -c '
        printf "GPU status on %s (job GPUs %s, step GPUs %s)\n" \
            "${SLURMD_NODENAME:-unknown}" "${SLURM_JOB_GPUS:-unset}" "${SLURM_STEP_GPUS:-unset}"
        nvidia-smi || printf "nvidia-smi failed (exit %s)\n" "$?" >&2
        exec "$@"
    ' bash \
    python -m dllm.pipelines.tie.eval \
    --max-new-tokens "$max_new_tokens" \
    --block-size "$block_size" \
    --tokens-per-step "$tokens_per_step" \
    "$@" --mode tie --devices cuda:0 cuda:1 --output "$result_path"

if [[ "${WANDB_MODE:-online}" != "disabled" ]]; then
    python -m dllm.pipelines.tie.wandb_logging "$result_path"
fi
