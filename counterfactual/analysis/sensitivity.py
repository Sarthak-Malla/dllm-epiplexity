"""Run python -m counterfactual.analysis.sensitivity first|full [--jobs job-ID-r0 ...]."""
import argparse
import hashlib
import json
import math

import numpy as np

from .runs import RESULTS,digest,now,rows,save
from .landscape import effects
from ..decoding.canvas import EOS,MASK,STOP
from ..decoding.sensitivity import ARMS,GRID,schedule
from ..tasks.sensitivity import COUNTS,SHARDS,indices,adapter

COMPARISONS = (("16/8","16/2"),("32/4","16/4"),("32/8","16/8"))


def visible(out):
    return tuple(out[:out.index(EOS)] if EOS in out else out)


def check_config(c,size,index,grades):
    block,k = c["block"],c["commits"]
    arms = c["arms"]
    if set(arms)!=set(ARMS) or not math.isfinite(c["seconds"]) or c["seconds"]<0:
        raise ValueError("Invalid arms or runtime")
    counts = [a["calls"] for a in arms.values()]
    if not max(counts)<=c["forwards"]<=sum(counts):
        raise ValueError("Invalid cache accounting")
    for name,a in arms.items():
        out = a["output"]
        if (len(out)!=size or not 1<=a["calls"]<=size//k or a["grade"] not in (0,1)
                or grades.setdefault(visible(out),a["grade"])!=a["grade"]
                or sum(v!=MASK for v in out)!=a["calls"]*k or MASK in visible(out)):
            raise ValueError("Invalid output, call count or grade")
        edit = a["edit"]
        if edit is None:
            if out!=arms["baseline"]["output"]:
                raise ValueError("Unedited branch differs from baseline")
            continue
        at,rank = schedule(index,name,k)
        if (at is None or edit["step"]*k!=at or a["calls"]<edit["step"]+2
                or not at<=edit["position"]<at+block or edit["token"] in STOP
                or out[edit["position"]]!=edit["token"] or edit["rank"] not in range(k)
                or (name!="entropy" and edit["rank"]!=rank)):
            raise ValueError("Invalid deferral or restoration")


def validate(folder,m):
    start = m["first"]
    if (SHARDS[start]!=m["count"] or m["grid"]!=[list(pair) for pair in GRID]
            or set(folder.glob("*.jsonl"))!={folder/f"{t}.jsonl" for t in COUNTS}):
        raise ValueError("Wrong grid or files")
    batches = {}
    for task in COUNTS:
        path = folder/f"{task}.jsonl"
        if digest(path)!=m["outputs"][path.name]:
            raise ValueError("Changed output")
        size,get = adapter(task)
        batch = rows(path)
        if len(batch)!=m["task_counts"][task]:
            raise ValueError("Wrong task count")
        for i,r in zip(indices(start,task),batch,strict=True):
            text,_,doc = get(i)
            if ((r["task"],r["index"],r["doc"])!=(task,i,doc)
                    or hashlib.sha256(text.encode()).hexdigest()!=r["prompt_hash"]
                    or [(c["block"],c["commits"]) for c in r["configs"]]!=list(GRID)):
                raise ValueError("Wrong prompt or grid order")
            grades = {}
            for c in r["configs"]:
                check_config(c,size,i,grades)
        batches[task] = batch
    return batches


def interval(values):
    x = np.asarray(values,dtype=float)
    boots = np.random.default_rng(911).choice(x,(5000,len(x))).mean(1)
    return dict(mean_pp=100*x.mean(),bootstrap95_pp=(100*np.quantile(boots,[.025,.975])).tolist())


def summarize(batch):
    if any(len({r[k] for r in batch})!=len(batch) for k in ("doc","index","prompt_hash")):
        raise ValueError("Duplicate prompt")
    cells,paired,metrics = {},{},{}
    for pos,(block,k) in enumerate(GRID):
        key = f"{block}/{k}"
        configs = [r["configs"][pos] for r in batch]
        arms = [c["arms"] for c in configs]
        table = {}
        for arm in ARMS:
            values = [a[arm] for a in arms]
            table[arm] = dict(correct=sum(v["grade"] for v in values),
                              edits=sum(v["edit"] is not None for v in values),
                              calls=sum(v["calls"] for v in values),
                              changed=sum(visible(v["output"])!=visible(a["baseline"]["output"])
                                          for v,a in zip(values,arms)))
        contrasts = {}
        for x,y in (("fixed","baseline"),("fixed","random"),("entropy","baseline"),
                    ("random","baseline"),("entropy","fixed")):
            e = effects([(r["index"],a[x]["grade"]-a[y]["grade"]) for r,a in zip(batch,arms)])
            e["distinct_edits"] = sum(a[x]["edit"]!=a[y]["edit"] for a in arms)
            e["sparse"] = e["fixes"]+e["breaks"]<5
            contrasts[x+"_vs_"+y] = e
        cells[key] = dict(arms=table,contrasts=contrasts,forwards=sum(c["forwards"] for c in configs),
                          seconds=sum(c["seconds"] for c in configs))
        metrics[key] = dict(baseline=[a["baseline"]["grade"] for a in arms],
                            fixed_effect=[a["fixed"]["grade"]-a["baseline"]["grade"] for a in arms],
                            sensitivity=[int(visible(a["fixed"]["output"])!=visible(a["baseline"]["output"]))
                                         for a in arms])
    for x,y in COMPARISONS:
        paired[x+"_minus_"+y] = {m:interval(np.subtract(xs,metrics[y][m])) for m,xs in metrics[x].items()}
    return dict(prompts=len(batch),grid=cells,paired=paired)


def report(scope,jobs):
    wanted = {0} if scope=="first" else set(SHARDS)
    shards,versions,sources = {},set(),{}
    for path in sorted((RESULTS/"E09i").glob("*/manifest.json")):
        m = json.loads(path.read_text())
        if m["first"] not in wanted or (jobs and path.parent.name not in jobs):
            continue
        if m["state"]!="complete" or m["mode"]!="sensitivity" or m["first"] in shards:
            raise ValueError("Select unique complete attempts via --jobs")
        shards[m["first"]] = validate(path.parent,m)
        versions.add(m["fingerprint"])
        sources[path.parent.name] = m["outputs"]
    if set(shards)!=wanted or len(versions)!=1 or (jobs and set(jobs)!=set(sources)):
        raise ValueError("Missing or incompatible attempts")
    tables = {t:summarize([r for i in sorted(shards) for r in shards[i][t]]) for t in COUNTS}
    return dict(scope=scope,inputs=sources,fingerprint=versions.pop(),tasks=tables)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scope",choices=("first","full"))
    parser.add_argument("--jobs",nargs="+")
    args = parser.parse_args()
    result = report(args.scope,args.jobs)
    out = RESULTS/"reports"/"E09i"/(args.scope+"-"+now().replace(":","-")+".json")
    out.parent.mkdir(parents=True,exist_ok=True)
    save(out,result)
    print(out)
    for task,t in result["tasks"].items():
        print(task,t["prompts"],"prompts")
        for key,c in t["grid"].items():
            print(key,"baseline",c["arms"]["baseline"]["correct"],"fixed",c["arms"]["fixed"])
