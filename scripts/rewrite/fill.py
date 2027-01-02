"""Let one frozen model rewrite the hidden words of partly hidden drafts (GPU).

Submitted by the user through scripts/rewrite/slurms/{control,loop}.slurm.sh:
    python scripts/rewrite/fill.py JOBS.jsonl OUT.jsonl --model dream --block 32 --per-step 2
The decoding loop, options and resuming are those of scripts/conversion/refill.py. What
to hide is already chosen in JOBS.jsonl by control.py or loop.py, so --ratio and --seed have no effect.
Decoding time per rewrite goes to OUT.times.jsonl. It excludes model loading.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "conversion"))
import refill  # noqa: E402
from mask import place  # noqa: E402
from refill_tasks import timed  # noqa: E402


def build(row: dict, draft: str, model: str, encode, args) -> dict:
    """Place one partly hidden draft after the rewriting model's own prompt."""
    source = row["drafts"][draft]
    ids = encode(row["prompts"][model] + source["lead"])
    tokens, hidden, tail = place(source["text"], source["mask"], encode, args.answer_slots)
    size = max(hidden) + 1
    return {"doc_id": row["doc_id"], "draft": draft, "start": len(ids), "tail": tail, "size": size,
            "hidden": hidden, "ids": ids + tokens + [0] * (size - len(tokens))}


if __name__ == "__main__":
    refill.refill = timed(refill.refill, Path(sys.argv[2]).with_suffix(".times.jsonl"))
    refill.build, refill.cut, refill.extract = build, lambda text: text, lambda text: None
    refill.main()
