"""Compare LLaDA-only voting with LLaDA+Dream voting at equal run budgets (CPU).

Run from the worktree root after both jobs finish:
    python scripts/agreement/analyze.py .logs/gsm8k_votes/llada-JOB .logs/gsm8k_votes/dream-JOB
The rule and the decision are fixed in experiments/agreement/README.md.
"""

import argparse
import json
import random
from itertools import permutations
from math import comb
from pathlib import Path
from statistics import mean

VARIANTS = (1, 2, 3, 4)


def number(text) -> float | None:
    try:
        return float(str(text).replace("$", "").replace(",", "").strip().rstrip("."))
    except ValueError:
        return None


def load(folder: Path) -> tuple[dict, dict]:
    """Return numeric answers and gold values by question."""
    files = list(folder.glob("samples_*.jsonl"))
    if len(files) != 1:
        raise ValueError(f"Expected one sample file in {folder}, found {len(files)}")
    answers, gold = {}, {}
    for line in files[0].open():
        row = json.loads(line)
        guess = row["filtered_resps"][0]
        answers[row["doc_id"]] = number(guess[0] if isinstance(guess, list) else guess)
        gold[row["doc_id"]] = number(row["target"].split("####")[-1])
    return answers, gold


def vote(runs: list[dict], doc) -> tuple[float | None, int]:
    """Stop when an answer repeats. Without a repeat, keep the first run's answer."""
    seen = []
    for used, run in enumerate(runs, 1):
        answer = run[doc]
        if answer is not None and answer in seen:
            return answer, used
        seen.append(answer)
    return seen[0], len(runs)


def score(runs: list[dict], gold: dict) -> tuple[dict, float]:
    picks = {d: vote(runs, d) for d in gold}
    return ({d: int(a is not None and a == gold[d]) for d, (a, _) in picks.items()},
            mean(used for _, used in picks.values()))


def mcnemar(fixes: int, breaks: int) -> float:
    n = fixes + breaks
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(fixes, breaks) + 1)) / 2**n) if n else 1.0


def paired(a: dict, b: dict) -> dict:
    fixes, breaks = sum(a[d] > b[d] for d in a), sum(a[d] < b[d] for d in a)
    return {"fixes": fixes, "breaks": breaks, "p": mcnemar(fixes, breaks)}


def lineup(models: str, order, runs: dict) -> list[dict]:
    return [runs[m, v] for m, v in zip(models, order)]


def analyze(runs: dict, gold: dict, draws: int = 1000, seed: int = 42) -> dict:
    report = {"questions": len(gold), "single": {}, "budgets": {}, "agreement": {}}
    for m, v in runs:
        report["single"][f"{m}{v}"] = sum(score([runs[m, v]], gold)[0].values())
    pairs = [(f"{a}{v}-{b}{w}", (a, v), (b, w)) for (a, v) in runs for (b, w) in runs if (a, v) < (b, w)]
    for name, x, y in pairs:
        same = [d for d in gold if runs[x][d] is not None and runs[x][d] == runs[y][d]]
        report["agreement"][name] = {"agree": len(same), "right": sum(runs[x][d] == gold[d] for d in same)}
    rng = random.Random(seed)
    for mixed, solo in (("LDL", "LLL"), ("LDLD", "LLLL")):
        size = len(solo)
        result = {}
        for models in (mixed, solo, "D" * size):
            right, used = score(lineup(models, VARIANTS, runs), gold)
            result[models] = {"correct": sum(right.values()), "runs_per_question": used, "right": right}
        result["mixed_vs_llada"] = paired(result[mixed]["right"], result[solo]["right"])
        for models in (mixed, solo, "D" * size):
            del result[models]["right"]
        gaps = dict.fromkeys(gold, 0.0)
        orders = list(permutations(VARIANTS, size))
        for order in orders:
            a, b = (score(lineup(m, order, runs), gold)[0] for m in (mixed, solo))
            for d in gold:
                gaps[d] += (a[d] - b[d]) / len(orders)
        values = list(gaps.values())
        boot = sorted(mean(rng.choices(values, k=len(values))) for _ in range(draws))
        result["all_orders_gain"] = mean(values)
        result["all_orders_ci"] = [boot[int(0.025 * draws)], boot[int(0.975 * draws) - 1]]
        report["budgets"][size] = result
    main = report["budgets"][4]
    test = main["mixed_vs_llada"]
    report["go"] = test["fixes"] > test["breaks"] and test["p"] < 0.05 and main["all_orders_ci"][0] > 0
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("llada", type=Path)
    parser.add_argument("dream", type=Path)
    args = parser.parse_args()
    runs, gold = {}, None
    for model, folder in (("L", args.llada), ("D", args.dream)):
        for v in VARIANTS:
            answers, targets = load(folder / f"p{v}")
            if gold is not None and targets != gold:
                raise ValueError(f"{folder}/p{v}: questions differ between runs")
            runs[model, v], gold = answers, targets
    print(json.dumps(analyze(runs, gold), indent=2))


if __name__ == "__main__":
    main()
