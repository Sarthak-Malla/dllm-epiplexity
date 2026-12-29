"""Referee ensemble: keep agreements, settle disputes, never accept a new answer (CPU).

Two authors answer independently. If they agree, that answer stands. If they
disagree, a referee answers too, and its answer only counts as a vote. The base
answer is replaced only when a later run repeats an earlier answer.

Run from the worktree root:
    python scripts/referee/referee.py route TASK OUT.json BASE_DIR OTHER_DIR [OTHER_DIR ...]
    python scripts/referee/referee.py report RUN_DIR
Each directory holds one lm-eval samples_*.jsonl file. The fixed decision rule is
in experiments/referee/README.md.
"""

import argparse
import json
from math import comb
from pathlib import Path
from statistics import mean

# Model passes per answer: 64 denoising steps, two models for fusion.
PASSES = {"llada1": 64, "llada2": 64, "llada3": 64, "dream1": 64, "fusion1": 128}
CASCADES = {
    "referee": ("llada1", "dream1", "fusion1"),
    "referee_rerun": ("llada1", "dream1", "llada3"),
    "llada_only": ("llada1", "llada2", "llada3"),
}


def number(text) -> float | None:
    try:
        return float(str(text).replace("$", "").replace(",", "").strip().rstrip("."))
    except ValueError:
        return None


def settle(keys: list) -> tuple[int, int]:
    """Return (index of the run to use, runs needed).

    Keys are comparable answers in run order and None never matches. Stop at the
    first repeat and return the earliest run that gave it. Otherwise keep run 0.
    """
    for used, key in enumerate(keys, 1):
        if key is not None and key in keys[: used - 1]:
            return keys.index(key), used
    return 0, len(keys)


def load(folder: Path) -> dict:
    """Return {doc_hash: record}. Subset runs are matched by hash, not position."""
    files = list(folder.glob("samples_*.jsonl"))
    if len(files) != 1:
        raise ValueError(f"Expected one sample file in {folder}, found {len(files)}")
    run = {}
    with files[0].open() as handle:
        for line in handle:
            row = json.loads(line)
            guess, text = row["filtered_resps"][0], row["resps"][0]
            key = number(guess[0] if isinstance(guess, list) else guess)
            gold = number(row["target"].split("####")[-1])
            if row["doc_hash"] in run:
                raise ValueError(f"Repeated question in {folder}")
            run[row["doc_hash"]] = {
                "doc_id": row["doc_id"], "key": key, "right": int(key is not None and key == gold),
                "text": text[0] if isinstance(text, list) else text}
    return run


def disputes(base: dict, others: list[dict]) -> list[int]:
    """Question ids where any other author fails to repeat the base answer."""
    if any(other.keys() != base.keys() for other in others):
        raise ValueError("Author runs cover different questions")
    return sorted(row["doc_id"] for doc, row in base.items()
                  if any(row["key"] is None or other[doc]["key"] != row["key"] for other in others))


def cascade(runs: dict, order: tuple[str, ...]) -> dict:
    """Apply settle() per question. A later run may be missing only if unneeded."""
    out = {}
    for doc in runs[order[0]]:
        keys = [runs[name][doc]["key"] for name in order if doc in runs[name]]
        index, used = settle(keys)
        settled = any(key is not None and keys.count(key) > 1 for key in keys)
        if len(keys) < len(order) and not settled:
            raise ValueError(f"Question {runs[order[0]][doc]['doc_id']} is unsettled and has no referee answer")
        out[doc] = {**runs[order[index]][doc], "source": order[index], "used": used}
    return out


def mcnemar(fixes: int, breaks: int) -> float:
    n = fixes + breaks
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(fixes, breaks) + 1)) / 2**n) if n else 1.0


def paired(new: dict, old: dict) -> dict:
    fixes = sum(new[d]["right"] > old[d]["right"] for d in old)
    breaks = sum(new[d]["right"] < old[d]["right"] for d in old)
    return {"fixes": fixes, "breaks": breaks, "p": mcnemar(fixes, breaks)}


def report(runs: dict) -> tuple[dict, dict]:
    base = runs["llada1"]
    out = {"questions": len(base), "single": {n: sum(r["right"] for r in run.values())
                                             for n, run in runs.items() if len(run) == len(base)}}
    picks = {name: cascade(runs, order) for name, order in CASCADES.items()}
    out["ensembles"] = {
        name: {"correct": sum(p["right"] for p in pick.values()),
               "passes_per_question": mean(sum(PASSES[n] for n in CASCADES[name][: p["used"]]) for p in pick.values()),
               "vs_llada": paired(pick, base)} for name, pick in picks.items()}
    # Ablation: let fusion write the final answer on disputes instead of only voting.
    author = {d: runs["fusion1"].get(d, row) if picks["referee"][d]["used"] > 2 else row for d, row in base.items()}
    out["fusion_writes_disputes"] = paired(author, base)
    out["referee_vs_llada_only"] = paired(picks["referee"], picks["llada_only"])
    out["fusion_vs_rerun_referee"] = paired(picks["referee"], picks["referee_rerun"])
    main_test = out["ensembles"]["referee"]["vs_llada"]
    out["pass_fixes_over_breaks"] = main_test["p"] < 0.05 and main_test["fixes"] >= 3 * main_test["breaks"]
    control = out["referee_vs_llada_only"]
    out["pass_second_model_needed"] = control["p"] < 0.05 and control["fixes"] > control["breaks"]
    return out, picks["referee"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    route = commands.add_parser("route")
    route.add_argument("task")
    route.add_argument("out", type=Path)
    route.add_argument("folders", type=Path, nargs="+")
    final = commands.add_parser("report")
    final.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.command == "route":
        base, *others = [load(folder) for folder in args.folders]
        ids = disputes(base, others)
        args.out.write_text(json.dumps({args.task: ids}))
        print(f"{len(ids)} of {len(base)} questions are disputed")
        return
    result, picks = report({name: load(args.folder / name) for name in PASSES})
    with (args.folder / "referee_answers.jsonl").open("w") as handle:
        for row in sorted(picks.values(), key=lambda r: r["doc_id"]):
            handle.write(json.dumps(row) + "\n")
    (args.folder / "report.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
