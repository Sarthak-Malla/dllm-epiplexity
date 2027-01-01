"""Saved December runs of LLaDA + LLaDA-1.5 on GSM8K: damage by fusion at block 256 and block 16 (CPU).

Run from the worktree root: python experiments/order_fusion/analysis/saved_blocks.py
Four tokens per step, so this is only a hint about the one-token experiment.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts" / name) for name in ("conversion", "referee")]
from conversion import cut, extract  # noqa: E402
from referee import mcnemar, number  # noqa: E402

LOGS = Path("/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study")
RUNS = {
    "256": ("main-full-gsm8k/prompt_a", "cross-checkpoint-full-gsm8k/prompt_b", "cross-checkpoint-full-gsm8k/full_fusion"),
    "16": ("gsm8k-block16/gsm8k/a/run-490524", "gsm8k-block16/gsm8k/b/run-490525", "gsm8k-block16/gsm8k/fusion/run-490526"),
}


def load(folder: str) -> dict:
    (path,) = (LOGS / folder).glob("**/samples_gsm8k_cot*.jsonl")
    out = {}
    for row in map(json.loads, path.open()):
        text = row["resps"][0]
        text = text[0] if isinstance(text, list) else text
        gold = number(row["doc"]["answer"].split("####")[-1].strip())
        out[row["doc_id"]] = {"right": extract(cut(text)) == gold, "length": len(cut(text)), "text": cut(text)}
    return out


runs = {block: [load(f) for f in folders] for block, folders in RUNS.items()}
both, lost = {}, {}
for block, (a, b, fused) in runs.items():
    both[block] = {d for d in a if a[d]["right"] and b[d]["right"]}
    lost[block] = {d for d in both[block] if not fused[d]["right"]}
    print(f"block {block}: correct {[sum(r['right'] for r in x.values()) for x in (a, b, fused)]}, "
          f"both right {len(both[block])}, lost {len(lost[block])} ({len(lost[block]) / len(both[block]):.1%}), "
          f"same text a/b {sum(a[d]['text'] == b[d]['text'] for d in a)}, "
          f"fusion copies a or b {sum(fused[d]['text'] in (a[d]['text'], b[d]['text']) for d in a)}, "
          f"both-right median length {sorted(a[d]['length'] for d in both[block])[len(both[block]) // 2]}")
same = both["256"] & both["16"]
only = {k: len((lost[k] - lost[o]) & same) for k, o in (("256", "16"), ("16", "256"))}
print(f"both right under both orders: {len(same)}, lost at 256 {len(lost['256'] & same)}, at 16 {len(lost['16'] & same)}, "
      f"only at 256 / only at 16 {only['256']}/{only['16']}, p {mcnemar(only['256'], only['16']):.3g}")
