#!/bin/bash
#SBATCH --job-name=ref-authors
#SBATCH --output=.logs/%x_%j.out
#SBATCH --error=.logs/%x_%j.err
#SBATCH --time=10:00:00
#SBATCH --nodes=1
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64

# Usage: sbatch scripts/referee/slurms/referee.slurm.sh authors [RUN_ID]
#        sbatch --gres=gpu:2 --mem=128G scripts/referee/slurms/referee.slurm.sh fusion RUN_ID
# RUN_ID is the authors job ID. Passing it to authors resumes that run.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
stage="${1:?Pass authors or fusion}"
source scripts/referee/conf/gsm8k_fresh.conf
case "$stage" in
    authors) run="${2:-$SLURM_JOB_ID}" ;;
    fusion) run="${2:?Pass the authors job ID}" ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
if [[ -f ~/.zshrc ]]; then source ~/.zshrc; fi
source /apps/local/conda_init.sh
conda activate dllm
set -u
out="$PWD/.logs/referee/$run"
mkdir -p "$out"
echo "Partition=$SLURM_JOB_PARTITION QoS=${SLURM_JOB_QOS:-unknown} CPUs=$SLURM_CPUS_PER_TASK Output=$out"
declare -p stage run IDS NUM_FEWSHOT BATCH_SIZE LIMIT LLADA DREAM EVAL_ROOT DECODING FUSION | tee "$out/effective.$SLURM_JOB_ID.conf"
git rev-parse HEAD
git status --short
git -C "$EVAL_ROOT" rev-parse HEAD
git -C "$EVAL_ROOT" status --short
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false CTCA_CANVAS_WORKERS=16
srun nvidia-smi
# Check the rule and the prompts before spending GPU time.
python -m pytest scripts/tests/test_referee.py -q --noconftest -p no:cacheprovider

tasks="$PWD/$TASKS"
generate() {  # name, prompt variant, id file, model args
    if compgen -G "$out/$1/samples_*.jsonl" >/dev/null; then echo "$1 already done"; return; fi
    # Run from EVAL_ROOT so python -m imports its dllm.
    (cd "$EVAL_ROOT" && PYTHONPATH="$EVAL_ROOT" srun python -u -m dllm.pipelines.tse.eval \
        --model tse_llada --model_args "$4" \
        --tasks "gsm8k_fresh_p$2" --include_path "$tasks" --samples "$3" \
        --num_fewshot "$NUM_FEWSHOT" --batch_size "$BATCH_SIZE" \
        --apply_chat_template --log_samples --output_path "$out/$1/results.json")
}
if [[ "$stage" == authors ]]; then
    for v in 1 2; do
        python -c 'import json,sys; ids=json.load(open(sys.argv[1])); n=int(sys.argv[4] or len(ids)); json.dump({sys.argv[2]: ids[:n]}, open(sys.argv[3], "w"))' \
            "$IDS" "gsm8k_fresh_p$v" "$out/all_p$v.json" "$LIMIT"
    done
    time generate llada1 1 "$out/all_p1.json" "pretrained=$LLADA,$DECODING"
    time generate dream1 1 "$out/all_p1.json" "pretrained=$DREAM,$DECODING"
    time generate llada2 2 "$out/all_p2.json" "pretrained=$LLADA,$DECODING"
    # Referees only see questions their authors dispute.
    python scripts/referee/referee.py route gsm8k_fresh_p3 "$out/disputes_llada3.json" "$out/llada1" "$out/dream1" "$out/llada2"
    python scripts/referee/referee.py route gsm8k_fresh_p1 "$out/disputes_fusion.json" "$out/llada1" "$out/dream1"
    time generate llada3 3 "$out/disputes_llada3.json" "pretrained=$LLADA,$DECODING"
else
    time generate fusion1 1 "$out/disputes_fusion.json" "model_a=$LLADA,model_b=$DREAM,$DECODING,$FUSION"
    python scripts/referee/referee.py report "$out"
fi
