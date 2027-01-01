#!/bin/bash
#SBATCH --job-name=order-fusion
#SBATCH --output=.logs/%x_%j.out
#SBATCH --error=.logs/%x_%j.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --gres=gpu:2
#SBATCH --exclude=gpu-32
#SBATCH --mem=128G
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64

# Usage: sbatch --job-name=NAME scripts/order_fusion/slurms/order.slurm.sh gsm8k|humaneval left|block32|free
# The single models run side by side, one per GPU. Fusion then puts one model on each GPU.
# Submit the same command again to resume. LIMIT=N gives a pilot, ARMS="..." chooses the arms.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
task="${1:?Pass gsm8k or humaneval}"
order="${2:?Pass left, block32 or free}"
if [[ -f ~/.zshrc ]]; then source ~/.zshrc; fi
source /apps/local/conda_init.sh
conda activate dllm
set -u
src="$PWD/scripts/order_fusion"
pilot="${LIMIT:-}"
source "$src/conf/common.conf"
source "$src/conf/$task.conf"
export EVAL_ROOT
if [[ ! -d "$EVAL_ROOT/dllm/pipelines/tse" ]]; then echo "No TSE code in $EVAL_ROOT" >&2; exit 2; fi
case "$order" in
    left) BLOCK=1 ;;
    block32) BLOCK=32 ;;
    free) BLOCK=$MAX_NEW_TOKENS ;;
    *) echo "Unknown order: $order" >&2; exit 2 ;;
esac
root="$PWD/.logs/order_fusion/$task${pilot:+-pilot$pilot}"
out="$root/$order"
mkdir -p "$out"
echo "Partition=$SLURM_JOB_PARTITION QoS=${SLURM_JOB_QOS:-unknown} CPUs=$SLURM_CPUS_PER_TASK Output=$out"
declare -p TASK_NAME NUM_FEWSHOT MAX_NEW_TOKENS BLOCK LIMIT SUPPRESS MODEL_A MODEL_B BATCH_SIZE ARMS EVAL_ROOT | tee "$out/order.$SLURM_JOB_ID.conf"
git rev-parse HEAD
git status --short
git -C "$EVAL_ROOT" rev-parse HEAD
git -C "$EVAL_ROOT" status --short
export PYTHONPATH="$EVAL_ROOT:$src" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_ALLOW_CODE_EVAL=1
srun nvidia-smi
# Stop at once on a broken or occupied GPU. gpu-32 is excluded because it had both (entry 005).
srun python - <<'CHECK'
import socket
import torch

for i in range(2):
    torch.ones(1, device=f"cuda:{i}")
    free = torch.cuda.mem_get_info(i)[0] / 2**30
    print(f"{socket.gethostname()} GPU {i}: {free:.1f} GiB free", flush=True)
    if free < 34:
        raise SystemExit(f"GPU {i} is already in use")
CHECK
# Check the decoding loop and the decision rule before spending GPU time.
python -m pytest scripts/tests/test_order_fusion.py -q --noconftest -p no:cacheprovider
run_arm() {
    local arm="$1" device="${2:-cuda:0}" models
    local pair="model_a=$MODEL_A,model_b=$MODEL_B,model_a_device=cuda:0,model_b_device=cuda:1,selection_mode=tse"
    case "$arm" in
        a) models="pretrained=$MODEL_A,model_a_device=$device" ;;
        b) models="pretrained=$MODEL_B,model_a_device=$device" ;;
        fusion) models="$pair,fuse=both" ;;
        fusion-place) models="$pair,fuse=place" ;;
        fusion-token) models="$pair,fuse=token" ;;
        *) echo "Unknown arm: $arm" >&2; exit 2 ;;
    esac
    if compgen -G "$out/$arm/samples_*.jsonl" >/dev/null; then echo "$arm already done"; return; fi
    mkdir -p "$out/$arm"
    echo "Starting $arm: $models"
    # Start in EVAL_ROOT because this worktree's own dllm package has no TSE pipeline.
    # --overlap lets the two single-model steps share the job's resources.
    (cd "$EVAL_ROOT" && time srun --overlap python -u "$src/order_eval.py" \
        --model order_llada \
        --model_args "$models,rows=$out/$arm/rows.jsonl,dtype=bfloat16,max_new_tokens=$MAX_NEW_TOKENS,steps=$MAX_NEW_TOKENS,block_size=$BLOCK${SUPPRESS:+,begin_suppress_tokens=$SUPPRESS}" \
        --tasks "$TASK_NAME" --num_fewshot "$NUM_FEWSHOT" --batch_size "$BATCH_SIZE" \
        --gen_kwargs "max_gen_toks=$MAX_NEW_TOKENS" --apply_chat_template --confirm_run_unsafe_code \
        --log_samples --output_path "$out/$arm/results.json" ${LIMIT:+--limit "$LIMIT"})
}
pids=()
for arm in $ARMS; do
    if [[ "$arm" == a || "$arm" == b ]]; then run_arm "$arm" "cuda:${#pids[@]}" & pids+=("$!"); fi
done
# Let both finish, even if one fails, so that its work is kept.
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if [[ "$failed" == 1 ]]; then echo "A single-model run failed" >&2; exit 1; fi
for arm in $ARMS; do
    if [[ "$arm" != a && "$arm" != b ]]; then run_arm "$arm"; fi
done
python "$src/order_report.py" "$task" "$root"
