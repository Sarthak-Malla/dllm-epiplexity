# Shared start of the rewrite jobs. Sourced by control, loop and generate.slurm.sh from the worktree root.
set -eo pipefail
if [[ -f ~/.zshrc ]]; then source ~/.zshrc; fi
source /apps/local/conda_init.sh
conda activate dllm
set -u +o noclobber
src="$PWD/scripts/rewrite"
# Import this worktree's dllm even if another copy is installed. Math-Verify is not part of the environment.
export PYTHONPATH="$PWD:$PWD/.cache/math_verify_0.9.0" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
# One math thread per worker process. Counting dataset downloads can hang without internet access.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_ALLOW_CODE_EVAL=1 HF_UPDATE_DOWNLOAD_COUNTS=0
if [[ ! -d .cache/math_verify_0.9.0 ]]; then echo "Missing .cache/math_verify_0.9.0, see experiments/rewrite_agreement/README.md" >&2; exit 2; fi
echo "Job=$SLURM_JOB_ID Node=$SLURMD_NODENAME Partition=$SLURM_JOB_PARTITION QoS=${SLURM_JOB_QOS:-unknown} CPUs=$SLURM_CPUS_PER_TASK"
git rev-parse HEAD
git status --short
srun nvidia-smi
# Check hiding, decisions and the decoding loop before spending GPU time.
python -m pytest scripts/tests/test_rewrite.py scripts/tests/test_conversion.py -q --noconftest -p no:cacheprovider

rewrite() {  # jobs file, output file, model
    if [[ ! -s "$1" ]]; then : > "$2"; : > "${2%.jsonl}.times.jsonl"; return; fi
    time srun python -u "$src/fill.py" "$1" "$2" --model "$3" --answer-slots "$SLOTS" --block "$BLOCK" --per-step "$PER_STEP" --batch "$BATCH"
}
