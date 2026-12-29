"""Run python -m counterfactual.analysis.landscape first|full [--jobs job-ID-r0 ...]."""
import argparse
from collections import defaultdict
import json

import numpy as np

from .incremental import incremental
from .runs import RESULTS, TASKS, digest, now, rows, save
from ..tasks.registry import SIZES

ARMS = ("delay","swap","random")
SHARDS = {0:4, 4:23, 27:23, 50:23, 73:23}


def validate(folder, manifest):
    first, count = manifest["first"], manifest["count"]
    paths = {folder/f"{t}.jsonl" for t in TASKS}
    if SHARDS.get(first) != count or set(folder.glob("*.jsonl")) != paths:
        raise ValueError(f"Unexpected E09 shard {folder}")
    result = {}
    for task in TASKS:
        path = folder/f"{task}.jsonl"
        if digest(path) != manifest["outputs"][path.name]:
            raise ValueError(f"Changed file {path}")
        batch = rows(path)
        if [r["index"] for r in batch] != list(range(first,first+count)):
            raise ValueError(f"Missing or duplicate rows in {path}")
        for r in batch:
            if (r["task"] != task or r["base_grade"] not in (0,1) or r["a_grade"] not in (0,1)
                    or not r["frames"] or len(r["standalone_a"]) != SIZES[task]
                    or len(r["base"]) != SIZES[task]):
                raise ValueError(f"Invalid standalone data in {path}")
            eligible = defaultdict(list)
            for step,f in enumerate(r["frames"]):
                if "i" in f:
                    eligible[f["quarter"]].append(step)
            if [t["quarter"] for t in r["trials"]] != sorted(eligible):
                raise ValueError(f"Missing or duplicate quarters in {path}")
            for t in r["trials"]:
                steps = eligible[t["quarter"]]
                if (t["step"] not in steps or t["eligible"] != len(steps)
                        or any(set(t[key]) != set(ARMS) for key in ("grades","outputs","actions"))
                        or any(t["grades"][a] not in (0,1) or len(t["outputs"][a]) != SIZES[task] for a in ARMS)):
                    raise ValueError(f"Invalid intervention in {path}")
        result[task] = batch
    return result


def load(scope, jobs):
    wanted = {0} if scope == "first" else set(SHARDS)
    batches, versions, sources = {}, set(), {}
    for path in sorted((RESULTS/"E09").glob("*/manifest.json")):
        m = json.loads(path.read_text())
        if m["first"] not in wanted or (jobs and path.parent.name not in jobs):
            continue
        if m["state"] != "complete" or m["mode"] != "landscape" or m["first"] in batches:
            raise ValueError(f"Failed, open or duplicate attempt. Select complete folders with --jobs: {path}")
        batches[m["first"]] = validate(path.parent,m)
        versions.add(m["fingerprint"])
        sources[path.parent.name] = m["outputs"]
    if set(batches) != wanted or len(versions) != 1 or (jobs and set(jobs) != set(sources)):
        raise ValueError("Missing shards, unknown jobs or mixed source versions")
    data = {t:[r for i in sorted(batches) for r in batches[i][t]] for t in TASKS}
    for task,batch in data.items():
        for key in ("doc","prompt_hash"):
            if len({r[key] for r in batch}) != len(batch):
                raise ValueError(f"Duplicate {task} {key}")
    return data, sources, versions.pop()


def effects(pairs):
    # Pairs are (prompt index, signed grade change). Give each represented prompt equal weight.
    by_prompt = defaultdict(list)
    for i,d in pairs:
        by_prompt[i].append(d)
    values = np.array([np.mean(v) for v in by_prompt.values()])
    rng = np.random.default_rng(909)
    boots = rng.choice(values, (5000,len(values))).mean(1)
    return dict(prompts=len(values), events=len(pairs), fixes=sum(d>0 for _,d in pairs),
                breaks=sum(d<0 for _,d in pairs), net_pp=100*values.mean(),
                bootstrap95_pp=(100*np.quantile(boots,[.025,.975])).tolist())


def summarize(batch):
    strata = defaultdict(list)
    gains = set()
    for r in batch:
        for t in r["trials"]:
            f = r["frames"][t["step"]]
            i = f["slots"].index(f["i"])
            b = f["b"]
            flip = b["flips"][i]
            groups = ["all", "agreement" if f["kind"]=="D0" else "disagreement",
                      "Q"+str(t["quarter"]+1), f"A{int(r['a_grade'])}B{int(r['base_grade'])}",
                      "confidence>=.9" if b["confidence"][i]>=.9 else "confidence<.9",
                      "unseen" if flip is None else ("unstable" if flip else "stable")]
            for arm in ARMS:
                delta = t["grades"][arm]-r["base_grade"]
                if delta>0:
                    gains.add(r["index"])
                for group in groups:
                    strata[arm+"/"+group].append((r["index"],delta))
            strata["swap-minus-random/all"].append((r["index"],t["grades"]["swap"]-t["grades"]["random"]))
    return dict(prompts=len(batch), eligible_prompts=sum(bool(r["trials"]) for r in batch),
                prompts_with_any_fix=len(gains), base_correct=sum(r["base_grade"] for r in batch),
                a_correct=sum(r["a_grade"] for r in batch), seconds=sum(r["seconds"] for r in batch),
                calls={m:sum(r["calls"][m] for r in batch) for m in "AB"},
                reference_steps=sum(len(r["frames"]) for r in batch),
                eligible_steps=sum(t["eligible"] for r in batch for t in r["trials"]),
                effects={k:effects(v) for k,v in strata.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scope", choices=["first","full"])
    parser.add_argument("--jobs", nargs="+")
    args = parser.parse_args()
    data, sources, version = load(args.scope,args.jobs)
    stamp = now()
    output = RESULTS/"reports"/"E09"/(args.scope+"-"+stamp.replace(":","-")+".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    tables = {t:summarize(batch) for t,batch in data.items()}
    if args.scope == "full":
        for task,batch in data.items():
            tables[task]["incremental"] = incremental(batch)
    save(output, dict(created=stamp, inputs=sources, fingerprint=version, tasks=tables))
    for task,table in tables.items():
        print(task,table["eligible_prompts"],"eligible prompts",table["effects"].get("delay/all"))
    print(output)
