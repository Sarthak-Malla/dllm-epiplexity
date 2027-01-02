"""Refill disputed MATH500, MBPP or HumanEval drafts with one frozen model (GPU).

Submitted by the user through scripts/conversion/slurms/tasks.slurm.sh:
    python scripts/conversion/refill_tasks.py CANDIDATES.jsonl OUT.jsonl --model dream
The decoding loop, options and resuming are those of refill.py. Only the hidden
parts come from conversion_tasks.py. Answers are compared later, in its report.
Decoding time per draft goes to OUT.times.jsonl. It excludes model loading.
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refill  # noqa: E402
from conversion_tasks import hide  # noqa: E402


def build(row: dict, draft: str, model: str, encode, args) -> dict:
    """Place one partly hidden draft after the refilling model's own prompt."""
    source, prompt = row["drafts"][draft], row["prompts"][model]
    # Drafts are stored without leading newlines, so code must start on a new line.
    if row["task"] != "math500" and not prompt.endswith("\n"):
        prompt += "\n"
    ids = encode(prompt)
    tokens, hidden, tail = hide(source["text"], source["spans"], encode, args.ratio, args.answer_slots,
                                f"{args.seed}|{row['doc_id']}|{draft}")
    size = max(hidden) + 1
    return {"doc_id": row["doc_id"], "draft": draft, "start": len(ids), "tail": tail, "size": size,
            "hidden": hidden, "ids": ids + tokens + [0] * (size - len(tokens))}


def timed(decode, path: Path):
    """Log each draft's share of its batch's wall time, split by model passes."""

    def run(items, *rest):
        start = time.perf_counter()
        results = decode(items, *rest)
        seconds, passes = time.perf_counter() - start, sum(r["passes"] for r in results)
        with path.open("a") as handle:
            for item, result in zip(items, results):
                handle.write(json.dumps({"doc_id": item["doc_id"], "draft": item["draft"],
                                         "seconds": seconds * result["passes"] / passes}) + "\n")
        return results

    return run


if __name__ == "__main__":
    refill.refill = timed(refill.refill, Path(sys.argv[2]).with_suffix(".times.jsonl"))
    refill.build, refill.cut, refill.extract = build, lambda text: text, lambda text: None
    refill.main()
