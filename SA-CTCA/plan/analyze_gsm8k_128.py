"""Run python SA-CTCA/plan/analyze_gsm8k_128.py ENSEMBLE_ARRAY_ID STANDALONE_ARRAY_ID."""

import argparse
import json
import math
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TASK = "gsm8k_cot"
FILTER = "flexible-extract"


def read_arm(array_id, arm, expected_ids):
    folder = ROOT / ".logs" / f"sa-ctca-gsm8k128-{array_id}" / arm
    result, = sorted(folder.glob("results_*.json"))
    stamp = result.stem[len("results_"):]
    samples = folder / f"samples_{TASK}_{stamp}.jsonl"
    rows = {}
    with samples.open(encoding="utf-8") as sample_file:
        for line in sample_file:
            row = json.loads(line)
            if row["filter"] != FILTER:
                continue
            doc_id = row["doc_id"]
            if doc_id in rows or row["exact_match"] not in (0, 1):
                raise ValueError(f"Invalid or duplicate sample {doc_id} in {samples}")
            rows[doc_id] = row
    if set(rows) != set(expected_ids):
        raise ValueError(f"Missing or unexpected document IDs in {samples}")
    metrics = json.loads(result.read_text(encoding="utf-8"))
    accuracy = sum(row["exact_match"] for row in rows.values()) / len(rows)
    if not math.isclose(metrics["results"][TASK][f"exact_match,{FILTER}"], accuracy):
        raise ValueError(f"Aggregate score differs from sample scores in {result}")
    return rows, {"correct": round(accuracy * len(rows)), "accuracy": accuracy,
                  "evaluation_seconds": metrics.get("total_evaluation_time_seconds")}


def paired(reference, variant, ids):
    changes = {}
    for doc_id in ids:
        before, after = reference[doc_id], variant[doc_id]
        if any(before[key] != after[key] for key in ("doc_hash", "target_hash", "prompt_hash")):
            raise ValueError(f"Paired prompt or target differs for document {doc_id}")
        changes[doc_id] = int(after["exact_match"]) - int(before["exact_match"])
    gains = [doc_id for doc_id, delta in changes.items() if delta > 0]
    losses = [doc_id for doc_id, delta in changes.items() if delta < 0]
    rng = random.Random(20261218)
    differences = list(changes.values())
    n = len(differences)
    bootstrap = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(10000))
    discordant = len(gains) + len(losses)
    exact_p = min(1.0, 2 * sum(math.comb(discordant, i)
                              for i in range(min(len(gains), len(losses)) + 1)) / 2**discordant)
    return {"accuracy_difference": sum(differences) / n,
            "bootstrap_95_percent_interval": [bootstrap[249], bootstrap[9749]],
            "mcnemar_exact_p": exact_p, "gain_ids": gains, "loss_ids": losses}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ensemble_array_id", type=int)
    parser.add_argument("standalone_array_id", type=int)
    args = parser.parse_args()
    manifest = ROOT / "scripts/tse/configs/sa_ctca_gsm8k_128_samples.json"
    ids = json.loads(manifest.read_text(encoding="utf-8"))[TASK]
    if len(set(ids)) != len(ids) or ids != sorted(ids) or len(ids) != 128 or min(ids) < 16:
        raise ValueError("Expected 128 sorted, unique IDs excluding the pilot")
    summary = {"sample_count": len(ids), "arms": {}, "paired": {}}
    for master in ("a", "b"):
        rows = {}
        for mode, array_id in (
            ("standalone", args.standalone_array_id),
            ("c0", args.ensemble_array_id),
            ("c4", args.ensemble_array_id),
        ):
            arm = f"{mode}_{master}"
            rows[mode], summary["arms"][arm] = read_arm(array_id, arm, ids)
        for mode in ("standalone", "c0"):
            summary["paired"][f"c4_{master}_vs_{mode}_{master}"] = paired(rows[mode], rows["c4"], ids)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
