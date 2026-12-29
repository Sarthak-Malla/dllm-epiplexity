"""Run python -m counterfactual.analysis.report --mode smoke FILE for one smoke cohort."""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["pilot", "smoke"], required=True)
parser.add_argument("files", type=Path, nargs="+")
args = parser.parse_args()
rows = {}
for path in args.files:
    with path.open() as f:
        for s in map(json.loads, f):
            if s["doc"] in rows or s["dataset"] != "gsm8k-train":
                raise ValueError("Duplicate or wrong cohort")
            rows[s["doc"]] = s
expected = 256 if args.mode == "pilot" else 4
if set(rows) != set(range(100, 100+expected)):
    raise ValueError("Incomplete cohort or incorrect IDs")
for label, subset in [("all", list(rows.values())),
                      ("eligible", [s for s in rows.values() if s["step"] is not None]),
                      ("different context", [s for s in rows.values() if s.get("a_j") != s.get("b_j")])]:
    if not subset:
        print(label, 0)
        continue
    print(label, len(subset))
    for arm in subset[0]["grades"]:
        ref = {"context":"position", "position":"b_self"}.get(arm, "base")
        differences = [s["grades"][arm]-s["grades"][ref] for s in subset]
        print(arm, "correct", sum(s["grades"][arm] for s in subset), "vs", ref,
              "fixes", differences.count(1), "breaks", differences.count(-1))
print("Total model calls including all research branches", sum(sum(r["calls"].values()) for r in rows.values()))
