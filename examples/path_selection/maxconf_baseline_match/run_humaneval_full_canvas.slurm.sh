#!/bin/bash
#SBATCH --job-name=maxconf-humaneval
#SBATCH --output=/home/juan.guevara/naruto/dllm-maxconf/.logs/%x_%A_%a.out
#SBATCH --error=/home/juan.guevara/naruto/dllm-maxconf/.logs/%x_%A_%a.err
#SBATCH --array=0-1
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH -p cscc-gpu-p
#SBATCH -q cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16

# Task 0 has no suppression, task 1 suppresses early end tokens; both have a baseline.
# One GPU on purpose: the September two-GPU HumanEval runs crashed before scoring.
# Submit with:
#   sbatch /home/juan.guevara/naruto/dllm-maxconf/examples/path_selection/maxconf_baseline_match/run_humaneval_full_canvas.slurm.sh

settings=(humaneval humaneval_suppressed)
export MAXCONF_SETTING=${settings[${SLURM_ARRAY_TASK_ID:-0}]}
source /home/juan.guevara/naruto/dllm-maxconf/examples/path_selection/maxconf_baseline_match/run_common.sh
