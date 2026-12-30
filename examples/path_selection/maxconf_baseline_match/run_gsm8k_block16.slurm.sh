#!/bin/bash
#SBATCH --job-name=maxconf-gsm8k
#SBATCH --output=/home/juan.guevara/naruto/dllm-maxconf/.logs/%x_%A_%a.out
#SBATCH --error=/home/juan.guevara/naruto/dllm-maxconf/.logs/%x_%A_%a.err
#SBATCH --array=0-1
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH -p cscc-gpu-p
#SBATCH -q cscc-gpu-qos
#SBATCH --gres=gpu:2
#SBATCH --mem=96G
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32

# Task 0 is 5-shot (4-token/step baseline), task 1 is 0-shot (1-token/step baseline).
# Submit with:
#   sbatch /home/juan.guevara/naruto/dllm-maxconf/examples/path_selection/maxconf_baseline_match/run_gsm8k_block16.slurm.sh

settings=(gsm8k_5shot gsm8k_0shot)
export MAXCONF_SETTING=${settings[${SLURM_ARRAY_TASK_ID:-0}]}
source /home/juan.guevara/naruto/dllm-maxconf/examples/path_selection/maxconf_baseline_match/run_common.sh
