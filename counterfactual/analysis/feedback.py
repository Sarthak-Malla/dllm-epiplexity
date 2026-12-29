"""Run python -m counterfactual.analysis.feedback first|full --fit job-ID-r0 [--jobs ...] on CPU."""
import argparse
from collections import Counter
import json
import math
import re

from .runs import RESULTS, rows, save, digest, now
from .landscape import effects
from ..decoding.response import ARMS, VARIANTS, budget, schedule, charge
from ..tasks.feedback import COHORT, SIZES, SHARDS, SPLITS, fingerprint, grade


def require(ok,what):
    if not ok:
        raise ValueError(what)


def provenance(folder,m):
    require(m["cohort_sha256"]==fingerprint(),"Changed E15 data")
    actual = {p.name:digest(p) for p in folder.iterdir() if p.name in ("setup.json","bridge.pt")
              or p.suffix==".jsonl"}
    require(actual==m["outputs"],"Changed E15 artifacts")
    meta = json.loads((folder/"setup.json").read_text())
    require(meta["cohort"]==m["cohort_sha256"],"Cohort mismatch")
    return meta


def validate_fit(folder,m):
    meta = provenance(folder,m)
    require(m["mode"]=="feedback-fit" and (m["first"],m["count"])==(0,SPLITS["fit"])
            and set(m["outputs"])=={"fit.jsonl","setup.json","bridge.pt"},"Unexpected fit")
    result, = rows(folder/"fit.jsonl")
    require(result["bridge"]==m["outputs"]["bridge.pt"] and (folder/"bridge.pt").stat().st_size>0,
            "Wrong connector")
    require(set(result["variants"])==set(VARIANTS) and result["probe"]["different"]>result["probe"]["repeat"],
            "Incomplete controls or insensitive reader")
    for v in result["variants"].values():
        for field in ("heldout","null","shuffled"):
            require(len(v[field])==SPLITS["holdout"] and all(math.isfinite(a) for a in v[field]),"Loss coverage")
        require(sum(v["gate"]["counts"].get(k,0) for k in ("1","-1","0","no_message"))==SPLITS["gate"],
                "Incomplete signed gate calibration")
    return meta


def fitted(root,name,manifest=None):
    require(re.fullmatch(r"job-\d+-r\d+",name),"Expected job-ID-rN fit directory")
    folder = root/name
    m = json.loads((folder/"manifest.json").read_text())
    require(m["state"]=="complete" and m["exit_code"]==0,"Fit did not complete")
    if manifest is not None:
        require(m["fingerprint"]==manifest["fingerprint"],"Training and evaluation source mismatch")
    validate_fit(folder,m)
    return folder


def check_row(r,row,i,size):
    require((r["index"],r["doc"],r["task"])==(i,row["doc"],row["task"]),"Wrong prompt")
    plan = budget(size,r["nb"],r["nd"])
    require(plan==r["budget"] and set(r["arms"])==set(ARMS),"Budget or arm mismatch")
    require(1<=r["control_reads"]<=plan["reads"],"Missing diagnostic cost")
    answers = {}
    for name,a in r["arms"].items():
        require(a["grade"] in (0,1) and answers.setdefault(a["answer"],a["grade"])==a["grade"],"Grade conflict")
        require(len(a["output"])==size and a["seconds"]>=0,"Invalid generation")
        kind = name if name in ("llada","dream") else "live"
        steps = plan["steps"][kind]
        calls,reads = a["calls"],a["reads"]
        require(0<calls<=steps and calls==len(a["commits"]),"Invalid call count")
        expected = [(j,k) for j,cs in schedule(size,steps) for k in cs][:calls]
        used = set()
        for (j,k),slots in zip(expected,a["commits"],strict=True):
            require(len(slots)==len(set(slots))==k and not used.intersection(slots)
                    and all(j<=x<j+16 for x in slots),"Invalid commitment")
            used.update(slots)
        mask,stop = (151666,{151643,151645}) if name=="dream" else (126336,{126081})
        require(used=={j for j,v in enumerate(a["output"]) if v!=mask},"Trace/output mismatch")
        end = min((j for j in range(size) if j not in used),default=size)
        require(calls==steps or stop.intersection(a["output"][:end]),"Premature termination")
        events = a["events"]
        starts = sorted({j for j,_ in expected if j%32==16}) if kind=="live" else []
        require([e["start"] for e in events]==starts,"Incorrect message schedule")
        require(reads==int(kind=="live")+sum(e["status"]=="accepted" for e in events),"Uncharged read")
        for e in events:
            require(e["status"] in ("accepted","invalid","mismatch","overflow"),"Invalid refresh")
            if e["status"]!="accepted":
                require(not e["write"],"Stale write")
            elif name=="held" and events[0]["status"]!="accepted":
                require(not e["write"],"Missing first message")
            else:
                expected_write = (name!="null" and (name!="early" or e["start"]==16) and
                                  (name!="late" or e["start"]==16+32*math.ceil((size/2-16)/32)))
                require(e["write"]==expected_write,"Wrong intervention")
        require(charge(plan,name,calls,reads)==a["estimated"]<=plan["cap"],"Budget exceeded")
        if kind=="live":
            require(a["output"][:16]==r["arms"]["null"]["output"][:16],"First block contaminated")


def validate(folder,m):
    if m["mode"]=="feedback-fit":
        return validate_fit(folder,m)
    meta = provenance(folder,m)
    first = m["first"]
    require(m["mode"]=="feedback-eval" and SHARDS[first]==m["count"],"Invalid E15 shard")
    fit = fitted(folder.parent,meta["fit"],m)
    setup = json.loads((fit/"setup.json").read_text())
    require(all(setup[k]==meta[k] for k in ("llada","dream","torch")) and
            digest(fit/"bridge.pt")==meta["bridge"],"Evaluation did not use the frozen fit")
    require(set(m["outputs"])=={"setup.json",*(t+".jsonl" for t in SIZES)},"Missing task outputs")
    data = json.loads(COHORT.read_text())
    result = {}
    for task,size in SIZES.items():
        batch = rows(folder/f"{task}.jsonl")
        for i,r in zip(range(first,first+SHARDS[first]),batch,strict=True):
            check_row(r,data[task][i],i,size)
        result[task] = batch
    return result


def summarize(batch):
    totals,paired = {},{}
    for name in ARMS:
        items = [r["arms"][name] for r in batch]
        events = [e for a in items for e in a["events"]]
        totals[name] = dict(correct=sum(a["grade"] for a in items),seconds=sum(a["seconds"] for a in items),
             calls=sum(a["calls"] for a in items),reads=sum(a["reads"] for a in items),
             peak_device_bytes=[max(a.get("peak_bytes",[0,0])[i] for a in items) for i in range(2)],
             refresh_bytes=sum(e.get("bytes",0) for e in events),
             estimated=sum(a["estimated"] for a in items),refreshes=dict(Counter(e["status"] for e in events)),
             written=sum(e["write"] for e in events),substitutions=sum(e.get("control")=="substituted" for e in events),
             repeated=sum(sum(e["write"] for e in a["events"])>=2 for a in items),
             changed_vs_null=sum(a["answer"]!=r["arms"]["null"]["answer"] for r,a in zip(batch,items)))
        if name!="live":
            paired[name] = effects([(r["index"],r["arms"]["live"]["grade"]-a["grade"])
                                    for r,a in zip(batch,items)])
    groups = Counter()
    for r in batch:
        a = r["arms"]
        groups["".join(str(a[k]["grade"]) for k in ("llada","dream","live"))]+=1
    ratios = {k:totals["live"]["estimated"]/totals[k]["estimated"] for k in ("llada","dream")}
    return dict(prompts=len(batch),arms=totals,live_vs=paired,estimated_ratios=ratios,
                extra_control_reads=sum(r["control_reads"] for r in batch),
                extra_control_estimate=sum(r["control_reads"]*r["budget"]["read"] for r in batch),
                llada_dream_live=dict(groups),within_one_percent=all(abs(r-1)<=.01 for r in ratios.values()))


def report(root,scope,fit,jobs=None,regrade=False):
    trained = fitted(root,fit)
    requested = {0} if scope=="first" else set(SHARDS)
    parts,inputs = {},{}
    data = json.loads(COHORT.read_text())
    for p in sorted(root.glob("job-*/manifest.json")):
        folder = p.parent
        if jobs and folder.name not in jobs:
            continue
        m = json.loads(p.read_text())
        if m["mode"]!="feedback-eval" or m["first"] not in requested or not (folder/"setup.json").exists():
            continue
        if json.loads((folder/"setup.json").read_text()).get("fit")!=fit:
            continue
        require(m["state"]=="complete" and m["exit_code"]==0 and m["first"] not in parts,
                "Failed, incomplete or duplicate shard. Select explicit --jobs.")
        parts[m["first"]] = validate(folder,m)
        inputs[folder.name] = m["outputs"]
    require(set(parts)==requested and (not jobs or set(jobs)==set(inputs)),"Missing or unmatched shards")
    tasks = {}
    for task in SIZES:
        batch = [r for i in sorted(parts) for r in parts[i][task]]
        if regrade:
            for r in batch:
                seen = {}
                for arm in r["arms"].values():
                    if arm["answer"] not in seen:
                        seen[arm["answer"]] = grade(data[task][r["index"]],arm["answer"])
                    require(seen[arm["answer"]]==arm["grade"],"Regrade mismatch")
        tasks[task] = summarize(batch)
    def net(t,k):
        d = tasks[t]["live_vs"][k]
        return d["fixes"]-d["breaks"]
    wins = [t for t in tasks if all(net(t,k)>0 for k in ("llada","dream"))]
    checks = {k:sum(net(t,k) for t in tasks)>0 for k in
              ("llada","dream","null","shuffled","wrong","early","late","held","static","placebo")}
    fit_info, = rows(trained/"fit.jsonl")
    return dict(fit=fit,bridge=digest(trained/"bridge.pt"),cohort=fingerprint(),scope=scope,
                training_manifest=digest(trained/"manifest.json"),
                fit_diagnostics={k:dict(heldout_minus_shuffled=sum(a-b for a,b in zip(
                    v["heldout"],v["shuffled"]))/len(v["heldout"]),gate=v["gate"]["counts"])
                    for k,v in fit_info["variants"].items()},
                within_estimated_budget_tolerance=all(t["within_one_percent"] for t in tasks.values()),
                inputs=inputs,tasks=tasks,regraded=regrade,positive_tasks=wins,pooled_positive=checks,
                development_screen=scope=="full" and len(wins)>=2 and all(checks.values()))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("scope",choices=("first","full"))
    cli.add_argument("--fit",required=True)
    cli.add_argument("--jobs",nargs="+")
    cli.add_argument("--regrade",action="store_true")
    args = cli.parse_args()
    result = report(RESULTS/"E15",args.scope,args.fit,args.jobs,args.regrade)
    path = RESULTS/"reports/E15"/(args.scope+"-"+now().replace(":","-")+".json")
    path.parent.mkdir(parents=True,exist_ok=True)
    save(path,result)
    for t,summary in result["tasks"].items():
        print(t,summary["prompts"],{k:v["correct"] for k,v in summary["arms"].items()},summary["estimated_ratios"])
    print("Development screen",result["development_screen"] if args.scope=="full" else "first shard only",path)
