"""Invoke with python -m counterfactual.analysis.compare study FILE ... for explicit diagnostic files."""
import argparse
from collections import defaultdict, Counter
import json
from pathlib import Path


def compare(rows):
    stats = defaultdict(Counter)
    events = defaultdict(Counter)
    coverage = Counter()
    for r in rows:
        for step,f in enumerate(r["frames"]):
            for key in ["all", "first64" if step < 64 else "later", "Q"+str(f["quarter"]+1)]:
                s = stats[key]
                s[f["kind"]] += 1
                s["steps"] += 1
                s["terminal_only"] += int(f["terminal_only"])
                s["terminal_involved"] += int(f["terminal_involved"])
                if not f["terminal_involved"]:
                    s["clean_steps"] += 1
                    s["clean_changes"] += int(f["kind"]!="D0")
                s["eligible"] += int("i" in f)
        for t in r["trials"]:
            f = r["frames"][t["step"]]
            coverage[f["kind"]] += 1
            grades = dict(t["grades"],base=r["base_grade"])
            for arm in t["grades"]:
                references = ["base"]
                if arm == "position":
                    references.append("b_self")
                if arm == "context":
                    references.append("position")
                for ref in references:
                    d = grades[arm]-grades[ref]
                    groups = ["all", f["kind"], "Q"+str(t["quarter"]+1)]
                    if not f["terminal_involved"]:
                        groups.append("no_terminal_edits")
                    if f["aj"] != f["bj"]:
                        groups.append("distinct_context")
                    if t["gamma"] is not None:
                        groups.append("gamma_"+("positive" if t["gamma"]>0 else "negative" if t["gamma"]<0 else "zero"))
                    for group in groups:
                        c = events[f"{arm} vs {ref} / {group}"]
                        c["n"] += 1
                        c["fixes"] += int(d>0)
                        c["breaks"] += int(d<0)
                        c["net_pp"] = round(100*(c["fixes"]-c["breaks"])/c["n"],3)
    for c in stats.values():
        if c["clean_steps"]:
            c["clean_change_pct"] = round(100*c["clean_changes"]/c["clean_steps"],2)
    return dict(prompts=len(rows), base_correct=sum(r["base_grade"] for r in rows),
                prompts_with_interventions=sum(bool(r["trials"]) for r in rows),
                sampled=coverage, reference=stats, paired=events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("smoke","study"))
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--second", choices=["humaneval","ifeval"], default="humaneval")
    parser.add_argument("--first",action="store_true",help="Check the first four real study rows per task")
    args = parser.parse_args()
    data = {"gsm8k":{}, args.second:{}}
    for path in args.paths:
        with path.open() as stream:
            for row in map(json.loads,stream):
                group = data[row["task"]]
                if row["index"] in group:
                    raise ValueError("Duplicate input")
                group[row["index"]] = row
    for task, group in data.items():
        if set(group) != set(range(2 if args.mode=="smoke" else 4 if args.first else 64)):
            raise ValueError("Incomplete cohort for " + task)
    print(json.dumps({k:compare(v.values()) for k,v in data.items()}, indent=2))
