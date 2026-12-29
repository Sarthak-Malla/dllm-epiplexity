"""Replay fusion as author, gate and referee on saved answers (CPU, exploratory).

Run from the worktree root:
    python experiments/referee/analysis/replay.py
answers.json holds [comparable answer, grade] per task, run and question. L and D
are the LLaDA and Dream runs, FL and FD the LLaDA-led and Dream-led fusions.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "scripts" / "referee"))
from referee import mcnemar, settle  # noqa: E402

DATA = json.loads((HERE / "answers.json").read_text())


def compare(runs, base, pick):
    """pick maps a question to the run whose answer is used."""
    fixes = sum(runs[pick[d]][d][1] > runs[base][d][1] for d in pick)
    breaks = sum(runs[pick[d]][d][1] < runs[base][d][1] for d in pick)
    total = sum(runs[pick[d]][d][1] for d in pick)
    return f"{total:5} +{fixes}/-{breaks} p={mcnemar(fixes, breaks):.1g}"


def main():
    for task, base, other, fused in (
        ("gsm8k", "L", "D", "FL"), ("gsm8k", "L", "D", "FD"), ("math500", "D", "L", "FL"),
        ("math500", "D", "L", "FD"), ("mbpp", "D", "L", "FD"), ("mbpp", "D", "L", "FL"),
        ("humaneval", "L", "D", "FL"), ("humaneval", "L", "D", "FD"),
    ):
        runs = DATA[task]
        order = (base, other, fused)
        picks = {d: settle([runs[r][d][0] for r in order]) for d in runs[base]}
        disputed = [d for d, (_, used) in picks.items() if used > 2]
        print(f"{task:9} base {base} {sum(v[1] for v in runs[base].values())}/{len(picks)} fusion {fused} "
              f"disputed {len(disputed)}")
        print("    fusion everywhere      ", compare(runs, base, dict.fromkeys(picks, fused)))
        print("    fusion on disputes only", compare(runs, base, {d: fused if d in set(disputed) else base for d in picks}))
        print("    fusion as referee      ", compare(runs, base, {d: order[i] for d, (i, _) in picks.items()}))
    runs = DATA["gsm8k"]
    print("gsm8k cascades, L is the base")
    for order in (("L", "D", "L16"), ("L", "L16", "L256"), ("L", "D", "FL", "L16"), ("L", "D", "FL", "L16", "FD"),
                  ("L", "L16", "L256", "L256p"), ("L", "D", "B16"), ("L", "D", "B16", "FL", "L16")):
        picks = {d: order[settle([runs[r][d][0] for r in order])[0]] for d in runs["L"]}
        print(f"    {'+'.join(order):20}", compare(runs, "L", picks))


if __name__ == "__main__":
    main()
