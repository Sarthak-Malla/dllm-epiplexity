#!/bin/bash
#SBATCH --job-name=linear-probe
#SBATCH --output=.logs/%x_%j.out
#SBATCH --error=.logs/%x_%j.err
#SBATCH --time=05:00:00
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
mode=${1:-pilot}
stage=${2:-all}
previous=${3:-}
case "$mode" in pilot|prefix|random) ;; *) exit 2 ;; esac
case "$stage" in all|extract|probe) ;; *) exit 2 ;; esac
base=.logs/linear_probe
out="$base/$SLURM_JOB_ID"
mkdir -p "$base"
mkdir "$out"
cp scripts/linear_probe/*.py scripts/linear_probe/conf/*.conf scripts/linear_probe/slurms/pilot.slurm.sh "$out/"
cat "$out/pilot.conf"
set -a
source "$out/pilot.conf"
if [[ "$mode" != pilot ]]; then
    cat "$out/$mode.conf"
    source "$out/$mode.conf"
fi
PAIRS=${4:-$PAIRS}
POSITIONS=${5:-$POSITIONS}
STATE=${6:-}
set +a
export PYTHONPATH="$PWD:${PYTHONPATH:-}" HF_HUB_OFFLINE=1
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "Partition=$SLURM_JOB_PARTITION QoS=${SLURM_JOB_QOS:-unknown} CPUs=$SLURM_CPUS_PER_TASK Output=$out"
printf 'Mode=%s Stage=%s Previous=%s\n' "$mode" "$stage" "$previous"
declare -p SEED KUDO KUDO_REV DREAM LLADA BATCH EPOCHS SAMPLES TARGETS PREFIXES RANDOM_COUNTS MASK_SEEDS POSITIONS PAIRS STATE | tee "$out/effective.conf"
git rev-parse HEAD
git status --short
srun nvidia-smi
cache="$out"
if [[ -n "$previous" ]]; then
    [[ "$previous" =~ ^[0-9]+$ ]] || exit 2
    cache="$base/$previous"
    test -f "$cache/plan.json"
    cat "$cache/effective.conf"
    echo "Reusing the saved sample, models, states and positions from $cache"
elif [[ "$stage" == probe ]]; then
    echo "A probe-only job needs an extraction job ID" >&2
    exit 2
else
    cat "$KUDO"/experiments/preprocess/configs/prepro_formula_config_3step_*.jsonnet
    time python -u "$out/data.py" "$out" "$KUDO" "$KUDO_REV"
    time python -u "$out/canvas.py" "$out" "$out"
fi
if [[ "$stage" != probe ]]; then
    for model in dream llada; do
        time srun python -u "$out/extract.py" "$cache" "$model" "$BATCH"
    done
fi
if [[ "$stage" != extract ]]; then
    time srun python -u "$out/evaluate.py" "$cache" "$out/readout"
fi
