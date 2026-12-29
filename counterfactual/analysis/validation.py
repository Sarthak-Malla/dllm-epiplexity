"""Run python -m counterfactual.analysis.validation first|full [--jobs job-ID-r0 ...]."""
import argparse
import hashlib
import json
import math

from scipy.stats import binomtest

from .landscape import effects
from .runs import RESULTS,digest,now,rows,save
from ..decoding.validation import ARMS,schedule
from ..tasks.validation import TASKS,SHARDS,SIZE,prepare

PRIMARY = ("fixed_vs_baseline","fixed_vs_random")


def validate(folder,m):
    start = m["first"]
    if SHARDS[start]!=m["count"] or set(folder.glob("*.jsonl"))!={folder/f"{t}.jsonl" for t in TASKS}:
        raise ValueError("Unexpected coverage")
    data = {}
    for task in TASKS:
        path = folder/f"{task}.jsonl"
        if digest(path)!=m["outputs"][path.name]:
            raise ValueError("Changed output")
        data[task] = rows(path)
        for i,r in zip(range(start,start+m["count"]),data[task],strict=True):
            text,_,doc = prepare(task,i)
            if ((r["task"],r["index"],r["doc"])!=(task,i,doc) or
                    hashlib.sha256(text.encode()).hexdigest()!=r["prompt_hash"] or set(r["arms"])!=set(ARMS)):
                raise ValueError("Input mismatch")
            seen = {}
            for name,v in r["arms"].items():
                output = tuple(v["output"])
                if (len(output)!=SIZE or v["grade"] not in (0,1) or not 1<=v["calls"]<=SIZE//4
                        or not math.isfinite(v["seconds"]) or v["seconds"]<0
                        or seen.setdefault(output,v["grade"])!=v["grade"]):
                    raise ValueError("Invalid outcome")
                edit = v["edit"]
                step, rank = schedule(i,name)
                if edit is not None:
                    if (step is None or edit["step"]!=step or edit["position"]//16!=step//4
                            or v["calls"]<step+2 or output[edit["position"]]!=edit["token"]
                            or edit["rank"] not in range(4) or (name!="entropy" and edit["rank"]!=rank)):
                        raise ValueError("Invalid schedule or restoration")
                elif v["output"]!=r["arms"]["baseline"]["output"]:
                    raise ValueError("Unedited branch differs from baseline")
    return data


def summarize(batch):
    if any(len({r[k] for r in batch})!=len(batch) for k in ("doc","prompt_hash")):
        raise ValueError("Duplicate prompt")
    arms = {}
    for arm in ARMS:
        values = [r["arms"][arm] for r in batch]
        arms[arm]=dict(correct=sum(v["grade"] for v in values),
                       edits=sum(v["edit"] is not None for v in values),
                       calls=sum(v["calls"] for v in values),seconds=sum(v["seconds"] for v in values))
    paired = {}
    for arm,control in (("fixed","baseline"),("fixed","random"),("random","baseline"),
                        ("entropy","baseline"),("entropy","fixed")):
        s = effects([(r["index"],r["arms"][arm]["grade"]-r["arms"][control]["grade"]) for r in batch])
        n = s["fixes"]+s["breaks"]
        s["distinct_edits"]=sum(r["arms"][arm]["edit"]!=r["arms"][control]["edit"] for r in batch)
        s["sparse"]=n<5
        s["p"]=binomtest(s["fixes"],n).pvalue if n else 1.
        paired[arm+"_vs_"+control]=s
    return dict(prompts=len(batch),arms=arms,paired=paired)


def decision(tables):
    primary = [tables[t]["paired"][key] for t in TASKS for key in PRIMARY]
    previous = 0.
    for i,s in enumerate(sorted(primary,key=lambda x:x["p"])):
        previous = min(1.,max(previous,(len(primary)-i)*s["p"]))
        s["holm_p"]=previous
    return all(not s["sparse"] and s["net_pp"]>0 and s["holm_p"]<.05 for s in primary)


def report(scope,jobs):
    wanted = {0} if scope=="first" else set(SHARDS)
    versions,starts,sources = set(),set(),{}
    batches = {t:[] for t in TASKS}
    for path in sorted((RESULTS/"E09h").glob("*/manifest.json")):
        m = json.loads(path.read_text())
        if m["first"] not in wanted or (jobs and path.parent.name not in jobs):
            continue
        if m["state"]!="complete" or m["mode"]!="validation" or m["first"] in starts:
            raise ValueError("Select unique completed attempts with --jobs")
        sources[path.parent.name]=m["outputs"]
        starts.add(m["first"])
        versions.add(m["fingerprint"])
        for task,batch in validate(path.parent,m).items():
            batches[task].extend(batch)
    if starts!=wanted or len(versions)!=1 or (jobs and set(jobs)!=set(sources)):
        raise ValueError("Missing or incompatible attempts")
    tables = {task:summarize(batch) for task,batch in batches.items()}
    return dict(scope=scope,inputs=sources,fingerprint=versions.pop(),tasks=tables,
                support_general_schedule=decision(tables) if scope=="full" else None)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scope",choices=("first","full"))
    parser.add_argument("--jobs",nargs="+")
    args = parser.parse_args()
    result = report(args.scope,args.jobs)
    path = RESULTS/"reports"/"E09h"/(args.scope+"-"+now().replace(":","-")+".json")
    path.parent.mkdir(parents=True,exist_ok=True)
    save(path,result)
    print(path)
    for task,s in result["tasks"].items():
        print(task,s["arms"],s["paired"]["fixed_vs_baseline"])
    print("Cross-task criterion",result["support_general_schedule"])
