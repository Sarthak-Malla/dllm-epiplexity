"""Run python -m counterfactual.analysis.complement ATTEMPT to verify and print E07."""
import argparse
from collections import Counter
import json
from pathlib import Path

from ..tasks.registry import SIZES
from .runs import TASKS, PAIR, digest, rows, validate_pair


def references(root, report):
    if report["scope"] != "full" or len(report["inputs"]) != 12:
        raise ValueError("Expected a full E02 report")
    data = {task: [] for task in TASKS}
    for name, sha in report["inputs"].items():
        path = root / name
        match = PAIR.fullmatch(path.name)
        if not match or digest(path) != sha:
            raise ValueError(f"Invalid E02 source {name}")
        shard, task, _ = match.groups()
        data[task].extend(validate_pair(path, int(shard), task))
    for task, batch in data.items():
        batch.sort(key=lambda r: r["index"])
        if ([r["index"] for r in batch] != list(range(64)) or
                any(len({r[key] for r in batch}) != 64 for key in ("doc", "prompt_hash"))):
            raise ValueError(f"Incomplete or duplicate E02 prompts for {task}")
    return data


def check_prompt(ref, task, index, doc, prompt_hash):
    if (task, index, doc, prompt_hash) != tuple(ref[k] for k in ("task","index","doc","prompt_hash")):
        raise ValueError(f"Prompt mismatch at {task} {index}")


def compare(batch, baseline):
    if len(batch) != len(baseline) or not batch:
        raise ValueError("Incomplete standalone cohort")
    groups = {k: Counter() for k in ("both","a_only","b_only","neither")}
    docs = {k: [] for k in groups}
    for a, b in zip(batch, baseline):
        check_prompt(b, a["task"], a["index"], a["doc"], a["prompt_hash"])
        if a["grade"] not in (0,1) or a["calls"] <= 0 or len(a["output"]) != SIZES[a["task"]]:
            raise ValueError("Invalid standalone row")
        key = ("neither","b_only","a_only","both")[2*a["grade"] + b["base_grade"]]
        docs[key].append(a["doc"])
        c = groups[key]
        c["prompts"] += 1
        for f in b["frames"]:
            if not f["terminal_involved"]:
                c["clean_steps"] += 1
                c["disagreements"] += int(f["kind"] != "D0")
            if "i" in f:
                c["eligible"] += 1
                c["distinct_tokens"] += int(f["aj"] != f["bj"])
        for t in b["trials"]:
            c["trials"] += 1
            grades = t["grades"]
            for name, arm, control in (("context_vs_b", "context", b["base_grade"]),
                                       ("position_vs_self", "position", grades["b_self"]),
                                       ("token_vs_position", "context", grades["position"])):
                c[name+"_fixes"] += int(grades[arm] > control)
                c[name+"_breaks"] += int(grades[arm] < control)
    n = len(batch)
    counts = {k: len(v) for k,v in docs.items()}
    return dict(prompts=n, counts=counts, docs=docs, by_outcome=groups,
                a_correct=counts["both"]+counts["a_only"], b_correct=counts["both"]+counts["b_only"],
                oracle_correct=n-counts["neither"], headroom_over_b_pp=100*counts["a_only"]/n,
                headroom_over_a_pp=100*counts["b_only"]/n,
                calls=sum(a["calls"] for a in batch), seconds=sum(a["seconds"] for a in batch))


def evaluate(folder):
    report = json.loads((folder/"reference.json").read_text())
    data = references(folder.parents[1], report)
    paths = [folder/f"{task}.jsonl" for task in TASKS]
    if set(folder.glob("*.jsonl")) != set(paths):
        raise ValueError("Expected exactly two standalone files")
    return dict(reference=report, outputs={p.name:digest(p) for p in paths},
                tasks={t:compare(rows(p), data[t]) for t,p in zip(TASKS,paths)})


def verified(folder):
    manifest = json.loads((folder/"manifest.json").read_text())
    result = evaluate(folder)
    if (manifest["state"] != "complete" or manifest["outputs"] != result["outputs"] or
            digest(folder/"summary.json") != manifest["summary_sha256"] or
            json.loads((folder/"summary.json").read_text()) != result):
        raise ValueError("Incomplete or modified attempt")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder.resolve()
    result = verified(folder)
    print(json.dumps(result["tasks"], indent=2))
