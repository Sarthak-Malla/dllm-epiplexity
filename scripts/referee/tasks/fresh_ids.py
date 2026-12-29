"""Freeze the fresh GSM8K questions used by the referee test (CPU).

Run once from the worktree root:
    python scripts/referee/tasks/fresh_ids.py scripts/referee/tasks/fresh_ids.json
Questions come from the training split. Any question in an earlier saved
training-split run is excluded. The file is never overwritten.
"""

import json
import random
import sys
from pathlib import Path

import pyarrow as pa

SPLIT = Path("/home/juan.guevara/.cache/huggingface/datasets/gsm8k/main/0.0.0/"
             "740312add88f781978c0658806c59bc2815b9866/gsm8k-train.arrow")
WORKTREES = Path("/home/juan.guevara/naruto")
COUNT, SEED = 800, 20261228


def main():
    out = Path(sys.argv[1])
    if out.exists():
        raise FileExistsError(out)
    with pa.memory_map(str(SPLIT)) as source:
        questions = pa.ipc.open_stream(source).read_all()["question"].to_pylist()
    used = set()
    for path in WORKTREES.glob("*/.logs/**/samples_*train*.jsonl"):
        with path.open() as handle:
            used.update(json.loads(line)["doc"]["question"] for line in handle)
    pool = [i for i, q in enumerate(questions) if q not in used]
    ids = sorted(random.Random(SEED).sample(pool, COUNT))
    out.write_text(json.dumps(ids) + "\n")
    print(f"{len(questions)} training questions, {len(used)} used before, {len(pool)} left, {len(ids)} chosen")


if __name__ == "__main__":
    main()
