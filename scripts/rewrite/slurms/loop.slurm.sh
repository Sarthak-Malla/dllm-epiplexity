#!/bin/bash
#SBATCH --job-name=rw-loop
#SBATCH --output=.logs/%x_%j.out
#SBATCH --error=.logs/%x_%j.err
#SBATCH --time=16:00:00
#SBATCH --nodes=1
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64

# Stages 2 and 3. Usage: sbatch scripts/rewrite/slurms/loop.slurm.sh SET
# Submit the same command again to resume. Set LIMIT=N for a pilot.
# By default only the two arms of the decision run. ARMS="llada-dream dream-llada llada-llada dream-dream" runs all four.
cd "${SLURM_SUBMIT_DIR:?}"
SET="${1:?Pass a question set of scripts/rewrite/tasks.py}"
ARMS="${ARMS:-}"
source scripts/rewrite/slurms/setup.sh
source "$src/conf/rewrite.conf"
out="$PWD/.logs/rewrite/loop${LIMIT:+-pilot$LIMIT}/$SET"
mkdir -p "$out"
declare -p SET ARMS SLOTS BLOCK PER_STEP BATCH LIMIT | tee "$out/effective.$SLURM_JOB_ID.conf"
echo "$ARMS" > "$out/arms.new"
if [[ -f "$out/arms" ]] && ! cmp -s "$out/arms" "$out/arms.new"; then echo "$out was started with other arms: $(cat "$out/arms")" >&2; exit 2; fi
mv "$out/arms.new" "$out/arms"
for round in 1 2 3; do
    if [[ -f "$out/round$round.done" ]]; then echo "round $round already done"; continue; fi
    # The plan of a round depends only on finished rounds, so an interrupted round keeps its plan and its rewrites.
    if [[ ! -f "$out/round$round.planned" ]]; then
        python "$src/loop.py" next "$SET" "$out" "$round" ${ARMS:+--arms $ARMS} ${LIMIT:+--limit "$LIMIT"}
        touch "$out/round$round.planned"
    fi
    for model in llada dream; do rewrite "$out/round$round.$model.jobs.jsonl" "$out/round$round.$model.jsonl" "$model"; done
    touch "$out/round$round.done"
done
python "$src/loop.py" report "$SET" "$out" ${ARMS:+--arms $ARMS} ${LIMIT:+--limit "$LIMIT"}
