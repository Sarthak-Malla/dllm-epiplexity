"""Run python -m counterfactual.analysis.collaboration first|full [--jobs job-ID-r0 ...]."""
import argparse
from collections import Counter
import json
import math

from scipy.stats import binomtest
import torch
from .runs import RESULTS, rows, save, now, digest
from .landscape import effects
from ..decoding.canvas import active, put, MASK, EOS
from ..decoding.compatibility import trial
from ..tasks.compatibility import COHORT, TASKS, SHARDS, SIZES, fingerprint, assignment


def check_row(r,size):
    stages = {}
    seen = {}

    def replay(name,model,state,until,k):
        trace = r["traces"][name]
        stages[name] = model,len(trace)
        for action in trace:
            slots = active(state)
            move = dict(action)
            if (not slots or slots[0]>=until or len(action)!=k or len(move)!=k or
                    not set(move)<=set(slots) or MASK in move.values()):
                raise ValueError("Invalid action")
            key = model,k,tuple(state)
            if seen.setdefault(key,move)!=move:
                raise ValueError("Non-deterministic replay")
            state = put(state,move)
        if (slots:=active(state)) and slots[0]<until:
            raise ValueError("Short trace")
        return state

    def evaluate(model,state,blocks):
        stages["score_"+model] = model,2*len(blocks)
        return torch.tensor(r["matrices"][model],dtype=torch.double)

    expected = trial(size,r["block"],replay,evaluate)
    if any(r[k]!=v for k,v in expected.items()) or set(stages)!=set(r["costs"]):
        raise ValueError("Invalid outputs, matrices, routing or stages")
    if set(r["traces"])!={k for k in stages if not k.startswith("score_")}:
        raise ValueError("Unexpected trace")
    if set(r["grades"])!=set(r["outputs"]):
        raise ValueError("Missing grades")
    grades = {}
    for key,out in r["outputs"].items():
        g = r["grades"][key]
        visible = tuple(out[:out.index(EOS)] if EOS in out else out)
        if g not in (0,1) or grades.setdefault(visible,g)!=g:
            raise ValueError("Grade mismatch")
    if r["hardware"]["A"]["device"]==r["hardware"]["B"]["device"]:
        raise ValueError("Shared device")
    totals = Counter()
    times = [r["seconds"],r["device_seconds"]["A"],r["device_seconds"]["B"]]
    for key,(model,calls) in stages.items():
        stage = r["costs"][key]
        totals[model] += calls
        if (stage["model"],stage["calls"])!=(model,calls):
            raise ValueError("Stage cost mismatch")
        times.append(stage["seconds"])
    if dict(totals)!=r["calls"] or not all(math.isfinite(t) and t>=0 for t in times):
        raise ValueError("Invalid costs")


def validate(folder,m):
    start = m["first"]
    data = json.loads(COHORT.read_text())
    sha = fingerprint()
    if (m["count"]!=SHARDS[start] or m["cohort_sha256"]!=sha or
            set(folder.glob("*.jsonl"))!={folder/f"{t}.jsonl" for t in TASKS}):
        raise ValueError("Invalid shard")
    result = {}
    for t in TASKS:
        path = folder/f"{t}.jsonl"
        if digest(path)!=m["outputs"][path.name]:
            raise ValueError("Changed output")
        result[t] = rows(path)
        for i,r in zip(range(start,start+m["count"]),result[t],strict=True):
            item = data[t][i]
            if (r["index"],r["task"],r["doc"],r["block"],r["source"])!=(i,t,item["doc"],assignment()[i],sha):
                raise ValueError("Invalid prompt")
            check_row(r,SIZES[t])
    return result


def policies(r):
    g = r["grades"]
    choices = r["choices"]
    values = {k:g[str(i)] for k,i in choices.items()}
    values.update({"k"+k:g[str(i)] for k,i in r["mapping"].items()})
    values.update({k:g[k] for k in ("native","budget","standalone")})
    candidates = [g[str(i)] for i in set(r["mapping"].values())]
    values["oracle"] = max(candidates) if r["reason"]=="eligible" else g["native"]
    values["all_oracle"] = max(candidates)
    return values,sum(candidates)/len(candidates),len(set(candidates))>1


def cost(r,policy):
    if policy in ("native","standalone"):
        names = [policy]
    elif policy=="budget":
        names = ["prefix","slow","tail"]
    else:
        names = ["prefix"]+[s for s in r["costs"] if s.startswith("proposal_")]
        names += ["score_"+policy, "suffix_"+str(r["choices"][policy])]
    return {k:sum(r["costs"][s][k] for s in names if s in r["costs"]) for k in ("calls","seconds")}


def summarize(batch,task,cohort):
    if len({r["doc"] for r in batch})!=len(batch):
        raise ValueError("Duplicate prompts")
    values,uniform,variation = zip(*(policies(r) for r in batch))
    paired = {}
    for x,y in [("A",k) for k in values[0] if k!="A"]+[("B","native"),("oracle","native"),
                                                        ("all_oracle","native"),("raw_A","raw_B")]:
        s = effects([(r["index"],v[x]-v[y]) for r,v in zip(batch,values)])
        n = s["fixes"]+s["breaks"]
        s["p"] = binomtest(s["fixes"],n).pvalue if n else 1.
        paired[x+"_vs_"+y] = s
    diagnostics = dict(seconds=sum(r["seconds"] for r in batch))
    for model in ("A","B"):
        diagnostics[model] = dict(calls=sum(r["calls"][model] for r in batch),
                                  device_seconds=sum(r["device_seconds"][model] for r in batch),
                                  peak_observed_residency=max(r["hardware"][model]["resident_bytes"] for r in batch),
                                  devices=sorted({r["hardware"][model]["name"] for r in batch}))
    diagnostic_tokens = [SIZES[task]+cohort[r["index"]]["length"] for r in batch]
    diagnostics["tokens"] = sum(n*sum(r["calls"].values()) for n,r in zip(diagnostic_tokens,batch))
    estimates = {}
    for policy in ("native","standalone","A","B","budget"):
        stages = [cost(r,policy) for r in batch]
        estimates[policy] = dict(calls=sum(s["calls"] for s in stages),
                                 stage_seconds=sum(s["seconds"] for s in stages),
                                 tokens=sum(n*s["calls"] for n,s in zip(diagnostic_tokens,stages)))
    return dict(prompts=len(batch),reasons=dict(Counter(r["reason"] for r in batch)),
                by_block={b:dict(Counter(r["reason"] for r in batch if r["block"]==b)) for b in (3,5,7,9)},
                different_choice=sum(r["choices"]["A"]!=r["choices"]["B"] for r in batch),
                different_grades=sum(variation),
                eligible_different_grades=sum(v and r["reason"]=="eligible" for v,r in zip(variation,batch)),
                correct={k:sum(v[k] for v in values) for k in values[0]},
                uniform_expected_correct=sum(uniform),paired=paired,diagnostic=diagnostics,estimates=estimates)


def report(scope,jobs):
    wanted = {0} if scope=="first" else set(SHARDS)
    shards,sources,versions = {},{},set()
    for path in sorted((RESULTS/"E13").glob("*/manifest.json")):
        m = json.loads(path.read_text())
        first = m["first"]
        if first not in wanted or (jobs and path.parent.name not in jobs):
            continue
        if (first in shards or m["state"]!="complete" or m["mode"]!="compatibility"
                or m["exit_code"]!=0):
            raise ValueError("Select unique complete attempts via --jobs")
        shards[first] = validate(path.parent,m)
        sources[path.parent.name] = m["outputs"]
        versions.add(m["fingerprint"])
    if set(shards)!=wanted or len(versions)!=1 or (jobs and set(jobs)!=set(sources)):
        raise ValueError("Missing or incompatible attempts")
    data = json.loads(COHORT.read_text())
    tables = {t:summarize([r for i in sorted(shards) for r in shards[i][t]],t,data[t]) for t in TASKS}
    if scope=="full":
        a,b = sorted([tables[t]["paired"]["A_vs_B"] for t in TASKS],key=lambda s:s["p"])
        a["holm_p"] = min(1.,2*a["p"])
        b["holm_p"] = max(a["holm_p"],b["p"])
    return dict(scope=scope,inputs=sources,cohort=fingerprint(),fingerprint=versions.pop(),tasks=tables)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scope",choices=("first","full"))
    parser.add_argument("--jobs",nargs="+")
    args = parser.parse_args()
    result = report(args.scope,args.jobs)
    path = RESULTS/"reports"/"E13"/(args.scope+"-"+now().replace(":","-")+".json")
    path.parent.mkdir(parents=True,exist_ok=True)
    save(path,result)
    print(path)
    for task,d in result["tasks"].items():
        print(task,d["reasons"],d["correct"],d["paired"]["A_vs_B"])
