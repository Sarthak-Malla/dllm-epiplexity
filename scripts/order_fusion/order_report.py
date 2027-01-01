"""Compare averaging under strict left-to-right and free order (CPU).

Run from the worktree root: python scripts/order_fusion/order_report.py gsm8k|humaneval RUN_DIR
RUN_DIR holds ORDER/ARM folders written by order.slurm.sh. The decision rule is fixed in
experiments/order_fusion/README.md.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts" / "conversion"), str(ROOT / "scripts" / "referee")]
from conversion import cut, extract  # noqa: E402
from referee import mcnemar, number  # noqa: E402

ORDERS = ("left", "block32", "free")
COUNTS = ("split_place", "new_place", "split_token", "new_token", "agreed_new_place")


def load(task: str, folder: Path) -> dict | None:
    """{doc_id: {right, passes, ...}} for one finished arm, or None when it has not finished."""
    files = sorted(folder.glob("samples_*.jsonl"))
    if not files:
        return None
    rows = {r["doc_id"]: r for r in map(json.loads, (folder / "rows.jsonl").open())}
    out = {}
    for sample in map(json.loads, files[-1].open()):
        row = rows[sample["doc_id"]]
        if task == "gsm8k":
            # Same numeric match as the voting and conversion tests.
            gold = number(sample["doc"]["answer"].split("####")[-1].strip())
            right = extract(cut(row["text"])) == gold
        else:
            right = bool(float(next(sample[m] for m in ("pass@1", "pass_at_1") if m in sample)))
        out[sample["doc_id"]] = {**row, "right": right}
    return out


def compare(a: dict, b: dict, fusion: dict) -> dict:
    """Accuracy, damage to shared right answers, and gain over the better model."""
    if not a.keys() == b.keys() == fusion.keys():
        raise ValueError("The arms cover different questions")
    score = {n: sum(r["right"] for r in run.values()) for n, run in (("a", a), ("b", b), ("fusion", fusion))}
    both = [d for d in a if a[d]["right"] and b[d]["right"]]
    best = a if score["a"] >= score["b"] else b
    fixes = sum(fusion[d]["right"] and not best[d]["right"] for d in a)
    breaks = sum(best[d]["right"] and not fusion[d]["right"] for d in a)
    steps = sum(r["steps"] for r in fusion.values())
    return {"questions": len(a), "correct": score, "either_right": sum(a[d]["right"] or b[d]["right"] for d in a),
            "both_right": len(both), "both_right_lost": sum(not fusion[d]["right"] for d in both),
            "vs_better": {"fixes": fixes, "breaks": breaks, "p": mcnemar(fixes, breaks)},
            "very_short": {n: sum(len(r["text"].strip()) < 50 for r in run.values())
                           for n, run in (("a", a), ("b", b), ("fusion", fusion))},
            "steps": steps, **{c: sum(r[c] for r in fusion.values()) / max(1, steps) for c in COUNTS},
            "gpu_hours": {n: sum(r["seconds"] for r in run.values()) / 3600
                          for n, run in (("a", a), ("b", b), ("fusion", fusion))}}


def decide(left: dict, free: dict) -> dict:
    """The fixed rule, on questions that both single models get right under both orders.

    left and free are {a, b, fusion} runs. GSM8K decides. HumanEval shows whether the direction repeats.
    """
    results = {"left": compare(**left), "free": compare(**free)}
    if left["a"].keys() != free["a"].keys():
        raise ValueError("The orders cover different questions")
    shared = [d for d in left["a"] if all(run[m][d]["right"] for run in (left, free) for m in ("a", "b"))]
    lost = {n: {d for d in shared if not run["fusion"][d]["right"]} for n, run in (("left", left), ("free", free))}
    only = {"left": len(lost["left"] - lost["free"]), "free": len(lost["free"] - lost["left"])}
    net = {n: r["vs_better"]["fixes"] - r["vs_better"]["breaks"] for n, r in results.items()}
    p = mcnemar(only["free"], only["left"])
    if only["left"] >= only["free"]:
        verdict = "rejected"
    elif p < 0.05 and net["left"] > net["free"]:
        verdict = "supported"
    else:
        verdict = "unclear"
    return {"shared_right": len(shared), "lost": {n: len(x) for n, x in lost.items()}, "lost_only_in": only,
            "p": p, "net_vs_better": net, "verdict": verdict}


def report(task: str, root: Path) -> dict:
    out, full = {"task": task}, {}
    for order in ORDERS:
        runs = {p.name: load(task, p) for p in sorted((root / order).glob("*")) if p.is_dir()}
        done = {n: r for n, r in runs.items() if r}
        out[order] = {n: sum(x["right"] for x in r.values()) for n, r in done.items()}
        if {"a", "b", "fusion"} <= done.keys():
            out[order] = {n: compare(done["a"], done["b"], r) for n, r in done.items() if n not in ("a", "b")}
            full[order] = {n: done[n] for n in ("a", "b", "fusion")}
    if {"left", "free"} <= full.keys():
        out["decision"] = decide(full["left"], full["free"])
    return out


if __name__ == "__main__":
    task, root = sys.argv[1], Path(sys.argv[2])
    result = json.dumps(report(task, root), indent=1)
    (root / "report.json").write_text(result + "\n")
    print(result)
