"""Summarize E14 via python -m counterfactual.analysis.transfer first|full [--jobs job-ID-r0 ...]."""
import argparse
from collections import Counter
import json
from .runs import RESULTS, digest, rows, save, now
from .landscape import effects
from ..tasks.compatibility import COHORT, TASKS, SIZES, fingerprint
from ..decoding.transfer import MODELS, POINTS, SHARD, STARTS


def validate(folder,m):
    first = m["first"]
    data = json.loads(COHORT.read_text())
    sha = fingerprint()
    if first not in STARTS or m["count"]!=SHARD or m["cohort_sha256"]!=sha:
        raise ValueError("Invalid E14 cohort")
    if set(folder.glob("*.jsonl"))!={folder/f"{t}.jsonl" for t in TASKS}:
        raise ValueError("Missing task files")
    result = {}
    for task in TASKS:
        path = folder/f"{task}.jsonl"
        if digest(path)!=m["outputs"][path.name]:
            raise ValueError("Changed output")
        batch = rows(path)
        for i,r in zip(range(first,first+SHARD),batch,strict=True):
            if (r["index"],r["doc"],r["source"])!=(i,data[task][i]["doc"],sha):
                raise ValueError("Prompt mismatch")
            seen = {}
            for receiver in MODELS:
                arms = r[receiver]
                if set(arms)!={"native"}|{f"{k}_{p}" for k in ("self","cross") for p in POINTS}:
                    raise ValueError("Unexpected arms")
                base = arms["native"]["output"]
                for name,a in arms.items():
                    if (len(a["output"])!=SIZES[task] or a["grade"] not in (0,1)
                            or seen.setdefault(a["answer"],a["grade"])!=a["grade"] or a["calls"]<=0):
                        raise ValueError("Invalid generation or grade")
                    if name=="native":
                        continue
                    point = int(name.split("_")[1])
                    if a["status"]=="used":
                        prefix = base[:point]+a["inserted"]
                        if (not a["inserted"] or a["output"][:len(prefix)]!=prefix
                                or a["proposal_calls"]!=8 or len(a["proposal"])!=16
                                or a["calls"]!=point//4+8+a["continuation_calls"]):
                            raise ValueError("Invalid handoff")
                    elif a["status"] not in ("finished","prefix","terminal","fragment") or a["output"]!=base:
                        raise ValueError("Invalid fallback")
        result[task] = batch
    return result


def summarize(batch,receiver):
    arms = [r[receiver] for r in batch]
    result = {}
    for name in arms[0]:
        items = [a[name] for a in arms]
        stats = dict(correct=sum(a["grade"] for a in items),calls=sum(a["calls"] for a in items),
                     statuses=dict(Counter(a.get("status","native") for a in items)))
        if name.startswith("cross"):
            control = name.replace("cross","self")
            stats["both_used"] = sum(a[name]["status"]==a[control]["status"]=="used" for a in arms)
            for k in ("native",control):
                stats["vs_"+k] = effects([(i,a[name]["grade"]-a[k]["grade"]) for i,a in enumerate(arms)])
        result[name] = stats
    return result


def report(scope,jobs=None):
    wanted = {0} if scope=="first" else set(STARTS)
    sources,shards,versions = {},{},set()
    for path in sorted((RESULTS/"E14").glob("*/manifest.json")):
        m = json.loads(path.read_text())
        first = m["first"]
        if first not in wanted or (jobs and path.parent.name not in jobs):
            continue
        if m["mode"]!="transfer" or first in shards or m["state"]!="complete":
            raise ValueError("Select unique complete attempts with --jobs")
        shards[first] = validate(path.parent,m)
        sources[path.parent.name] = m["outputs"]
        versions.add(m["fingerprint"])
    if set(shards)!=wanted or len(versions)!=1 or (jobs and set(jobs)!=set(sources)):
        raise ValueError("Incomplete or incompatible attempts")
    tables = {}
    for t in TASKS:
        batch = [r for i in sorted(shards) for r in shards[i][t]]
        tables[t] = {model:summarize(batch,model) for model in MODELS}
    return dict(scope=scope,inputs=sources,fingerprint=versions.pop(),cohort=fingerprint(),tasks=tables)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scope",choices=("first","full"))
    parser.add_argument("--jobs",nargs="+")
    args = parser.parse_args()
    result = report(args.scope,args.jobs)
    path = RESULTS/"reports"/"E14"/(args.scope+"-"+now().replace(":","-")+".json")
    path.parent.mkdir(parents=True,exist_ok=True)
    save(path,result)
    print(path)
    for task,table in result["tasks"].items():
        for model,arms in table.items():
            print(task,model,{k:(v["correct"],v["statuses"]) for k,v in arms.items()})
