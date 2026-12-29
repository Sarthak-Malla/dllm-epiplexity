#!/bin/bash
#SBATCH --job-name=probe-joint
#SBATCH --output=.logs/%x_%j.out
#SBATCH --error=.logs/%x_%j.err
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
if [[ -f ~/.zshrc ]]; then source ~/.zshrc; fi
source /apps/local/anaconda3/etc/profile.d/conda.sh
conda activate dllm
set -u
src=scripts/linear_probe
base=.logs/linear_probe
out="$base/$SLURM_JOB_ID"
mkdir -p "$base"
mkdir "$out"
cp "$src"/*.py "$src/conf/complementarity.conf" "$src/slurms/complementarity.slurm.sh" "$out/"
cat "$out/complementarity.conf"
source "$out/complementarity.conf"
cache="$base/$CACHE_JOB"
echo "Partition=$SLURM_JOB_PARTITION QoS=${SLURM_JOB_QOS:-unknown} CPUs=$SLURM_CPUS_PER_TASK Output=$out"
declare -p CACHE_JOB VALIDATION_JOB SEED LR CHECKPOINTS PAIR_BATCH BOOTSTRAPS | tee "$out/effective.conf"
echo "Original extraction settings"
cat "$cache/effective.conf"
git rev-parse HEAD
git status --short
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 MPLBACKEND=Agg
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
srun nvidia-smi
time srun python -u "$out/complementarity.py" "$cache" "$base/$VALIDATION_JOB" "$out" "$SEED" "$LR" "$CHECKPOINTS" "$PAIR_BATCH" "$BOOTSTRAPS"
python "$out/plot_complementarity.py" "$out"
