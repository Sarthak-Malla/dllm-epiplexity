"""Test whether reconstruction scores pick the right answer (CPU only).

Run from the worktree root after both scoring stages:
    python scripts/crosscheck/analyze.py RUN_DIR
RUN_DIR must hold candidates.jsonl, llada.jsonl and dream.jsonl.
"""

import argparse
import json
import random
from pathlib import Path
from statistics import mean, pstdev

MODELS = ("llada", "dream")
ARMS = ("llada", "dream", "self", "cross", "both")


def load(folder: Path) -> dict:
    """Return {task: {doc: {"correct": .., "length": .., scores[model][source]}}}."""
    data: dict = {}
    for line in (folder / "candidates.jsonl").open():
        row = json.loads(line)
        data.setdefault(row["task"], {})[row["doc_id"]] = {
            "correct": {s: a["correct"] for s, a in row["answers"].items()},
            "length": {s: len(a["text"]) for s, a in row["answers"].items()},
            "contrast": {m: {} for m in MODELS}, "raw": {m: {} for m in MODELS}}
    for model in MODELS:
        for line in (folder / f"{model}.jsonl").open():
            r = json.loads(line)
            doc = data[r["task"]][r["doc_id"]]
            full = mean(r["full"]) if r["full"] else None
            null = mean(r["null"]) if r["null"] else None
            for source in r["sources"]:
                doc["raw"][model][source] = full
                doc["contrast"][model][source] = None if full is None else full - null
    for task, docs in data.items():
        for doc, entry in docs.items():
            if any(len(entry["raw"][m]) != len(entry["correct"]) for m in MODELS):
                raise ValueError(f"{task} {doc}: scoring is incomplete")
    return data


def standardize(docs: dict, kind: str, sources: tuple[str, ...]) -> dict:
    """Z-score each model over all candidates without labels. Empty answers rank last."""
    z = {}
    for model in MODELS:
        values = [d[kind][model][s] for d in docs.values() for s in sources]
        known = [v for v in values if v is not None]
        low, center, scale = min(known), mean(known), pstdev(known) or 1.0
        for doc, d in docs.items():
            for s in sources:
                v = d[kind][model][s]
                z[doc, model, s] = ((low if v is None else v) - center) / scale
    return z


def margins(docs: dict, kind: str) -> dict:
    """Positive margins favour LLaDA's answer. both = self + cross."""
    z, out = standardize(docs, kind, MODELS), {}
    for doc in docs:
        ll, ld = z[doc, "llada", "llada"], z[doc, "llada", "dream"]
        dl, dd = z[doc, "dream", "llada"], z[doc, "dream", "dream"]
        out[doc] = {"llada": ll - ld, "dream": dl - dd, "self": ll - dd,
                    "cross": dl - ld, "both": ll - ld + dl - dd}
    return out


def auc(pairs: list[tuple[float, int]]) -> float:
    """Rank-based AUC with half credit for ties."""
    ordered = sorted(pairs)
    positives = sum(bool(y) for _, y in ordered)
    negatives = len(ordered) - positives
    if not positives or not negatives:
        return float("nan")
    rank_sum, start = 0.0, 0
    while start < len(ordered):
        end = start
        while end < len(ordered) and ordered[end][0] == ordered[start][0]:
            end += 1
        rank_sum += (start + 1 + end) / 2 * sum(bool(y) for _, y in ordered[start:end])
        start = end
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def accuracy(pairs, threshold: float) -> float:
    return mean((m > threshold) == bool(y) for m, y in pairs)


def best_threshold(pairs) -> float:
    cuts = sorted(m for m, _ in pairs)
    options = [cuts[0] - 1] + [(a + b) / 2 for a, b in zip(cuts, cuts[1:])] + [cuts[-1]]
    return max(options, key=lambda t: accuracy(pairs, t))


def interval(pairs, metric, draws: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    values = sorted(v for v in (metric(rng.choices(pairs, k=len(pairs))) for _ in range(draws)) if v == v)
    return [values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]] if values else []


def analyze(data: dict, draws: int = 1000, seed: int = 42) -> dict:
    report: dict = {}
    thresholds: dict = {}
    for task in sorted(data, key=lambda t: t != "gsm8k"):  # GSM8K sets the threshold.
        docs = data[task]
        keep = [d for d in docs if docs[d]["correct"]["llada"] != docs[d]["correct"]["dream"]]
        label = {d: docs[d]["correct"]["llada"] for d in keep}
        wins = sum(label.values())
        single = {m: sum(d["correct"][m] for d in docs.values()) for m in MODELS}
        result = {"questions": len(docs), "disagreements": len(keep), "single_correct": single,
                  "either_correct": sum(max(d["correct"][m] for m in MODELS) for d in docs.values()),
                  "always_stronger": max(wins, len(keep) - wins) / len(keep) if keep else None, "arms": {}}
        report[task] = result
        if not keep:
            continue
        arms = {f"{kind}/{arm}": [(m[d][arm], label[d]) for d in keep]
                for kind in ("contrast", "raw") for m in [margins(docs, kind)] for arm in ARMS}
        arms["length"] = [(docs[d]["length"]["llada"] - docs[d]["length"]["dream"], label[d]) for d in keep]
        for name, pairs in arms.items():
            if task == "gsm8k":
                thresholds[name] = best_threshold(pairs)
            cut = thresholds.get(name)
            result["arms"][name] = {
                "auc": auc(pairs), "auc_ci": interval(pairs, auc, draws, seed),
                "accuracy_at_0": accuracy(pairs, 0),
                "accuracy_ci": interval(pairs, lambda p: accuracy(p, 0), draws, seed),
                "accuracy_gsm8k_threshold": None if cut is None else accuracy(pairs, cut),
                "selected_correct": single["llada"] + single["dream"] - result["either_correct"]
                + round(accuracy(pairs, 0) * len(pairs))}
    passed = []
    for task, result in report.items():
        arms = result["arms"]
        if arms:
            both = arms["contrast/both"]
            # Length can predict in either direction, so take its stronger side.
            length = max(arms["length"]["auc"], 1 - arms["length"]["auc"])
            rivals = [arms[f"contrast/{m}"]["auc"] for m in MODELS] + [length]
            if both["accuracy_at_0"] > result["always_stronger"] and both["auc"] > max(rivals):
                passed.append(task)
    return {"tasks": report, "gate": {"passed_tasks": passed, "go": len(passed) >= 2}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--draws", type=int, default=1000)
    args = parser.parse_args()
    report = analyze(load(args.folder), args.draws)
    (args.folder / "report.json").write_text(json.dumps(report, indent=2))
    for task, r in report["tasks"].items():
        print(f"\n{task}: {r['questions']} questions, singles {r['single_correct']}, "
              f"either {r['either_correct']}, disagreements {r['disagreements']}")
        if r["arms"]:
            print(f"  always trust the stronger model: {r['always_stronger']:.3f}")
        for name, a in r["arms"].items():
            print(f"  {name:15} AUC {a['auc']:.3f} {[round(v, 3) for v in a['auc_ci']]}  "
                  f"accuracy {a['accuracy_at_0']:.3f}  correct {a['selected_correct']}")
    print("\nGate:", report["gate"])


if __name__ == "__main__":
    main()
