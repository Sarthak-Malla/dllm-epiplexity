"""Run python -m counterfactual.analysis.exposure first|full [--jobs job-ID-r0 ...]."""
import argparse
import json
import math
from collections import Counter
from scipy.stats import binomtest
import numpy as np

from .runs import RESULTS, digest, rows, now, save
from .landscape import effects
from ..tasks.exposure import TASKS, SHARDS, SIZES, KINDS, COHORT, fingerprint
from ..decoding.exposure import ARMS, DURATIONS
from ..decoding.canvas import active, MASK, EOS, put

PRIMARY = ("base","unrelated_4","incorrect_4","correct_always")


def check_row(row,size,plans=ARMS,matched=KINDS,offsets=None):
    arms = row["arms"]
    if set(arms)!=set(plans) or not math.isfinite(row["seconds"]) or row["seconds"]<0:
        raise ValueError("Invalid arms or time")
    if len({row["lengths"][k] for k in matched})!=1 or row["lengths"]["base"]>=row["lengths"]["correct"]:
        raise ValueError("Unmatched note length")
    seen,grades = {},{}
    for name,(kind,limit) in plans.items():
        start = (offsets or {}).get(name,0)
        a = arms[name]
        state = [MASK]*size
        for step,(ctx,action) in enumerate(a["trace"]):
            move = {int(i):v for i,v in action.items()}
            expected = kind if limit=="always" or start<=step<start+limit else "base"
            if (ctx!=expected or len(move)!=4 or not set(move)<=set(active(state))
                    or MASK in move.values() or seen.setdefault((ctx,tuple(state)),move)!=move):
                raise ValueError("Context, action or deterministic replay mismatch")
            state = put(state,move)
        if (active(state) or a["output"]!=state or a["grade"] not in (0,1)
                or grades.setdefault(tuple(state),a["grade"])!=a["grade"]):
            raise ValueError("Incomplete or inconsistent grade")
    if len(seen)!=row["forwards"]:
        raise ValueError("Invalid call accounting")


def validate(folder,m):
    first = m["first"]
    data = json.loads(COHORT.read_text())
    sha = fingerprint()
    if (SHARDS[first]!=m["count"] or m["cohort_sha256"]!=sha or
            set(folder.glob("*.jsonl"))!={folder/f"{t}.jsonl" for t in TASKS}):
        raise ValueError("Unexpected shard or cohort")
    result = {}
    for task in TASKS:
        path = folder/f"{task}.jsonl"
        if digest(path)!=m["outputs"][path.name]:
            raise ValueError("Changed output")
        result[task] = rows(path)
        for i,r in zip(range(first,first+m["count"]),result[task],strict=True):
            if (r["index"],r["task"],r["doc"],r["source"])!=(i,task,data[task][i]["doc"],sha):
                raise ValueError("Unexpected prompt")
            check_row(r,SIZES[task])
    return result


def visible(out):
    return out[:out.index(EOS)] if EOS in out else out


def downstream(a,b,n):
    # Compare only slots still masked in both branches at the withdrawal boundary.
    if min(len(a["trace"]),len(b["trace"]))<=n:
        return None
    used = {int(k) for branch in (a,b) for _,move in branch["trace"][:n] for k in move}
    return any(x!=y and i not in used for i,(x,y) in enumerate(zip(visible(a["output"]),visible(b["output"]))))


def paired_clusters(deltas):
    # Reciprocal unrelated hints link two prompts. Resample/sign-flip whole donor pairs.
    totals = Counter()
    for group,delta in deltas:
        totals[group] += delta
    distribution = Counter({0:1})
    for x in totals.values():
        update = Counter()
        for key,count in distribution.items():
            update[key+x] += count
            update[key-x] += count
        distribution = update
    observed = abs(sum(totals.values()))
    p = sum(c for v,c in distribution.items() if abs(v)>=observed)/sum(distribution.values())
    x = np.array(list(totals.values()))
    boot = np.random.default_rng(1101).choice(x,(5000,len(x))).sum(1)/len(deltas)
    return dict(clusters=len(x), p=p, pair_bootstrap95_pp=(100*np.quantile(boot,[.025,.975])).tolist())


def summarize(batch,donors):
    if any(len({r[k] for r in batch})!=len(batch) for k in ("index","doc")):
        raise ValueError("Duplicate prompts")
    arms,paired = {},{}
    for name,(kind,n) in ARMS.items():
        items = [r["arms"][name] for r in batch]
        table = dict(correct=sum(a["grade"] for a in items),logical_calls=sum(len(a["trace"]) for a in items))
        if kind!="base" and n!="always":
            d = [downstream(a,r["arms"]["base"],n) for a,r in zip(items,batch)]
            table.update(first_unassisted_move_changed=sum(
                a["trace"][n][1]!=r["arms"]["base"]["trace"][n][1]
                for a,r,v in zip(items,batch,d) if v is not None),
                         post_removal_calls_observed=sum(len(a["trace"])>n for a in items),
                         comparable=sum(v is not None for v in d),changed_uncommitted=sum(v is True for v in d))
        arms[name]=table
        controls = [] if name=="base" else ["base"]
        if kind=="correct":
            controls += [f"unrelated_{n}",f"incorrect_{n}"]
            if n!="always":
                controls.append("correct_always")
        for control in controls:
            s = effects([(r["index"],r["arms"][name]["grade"]-r["arms"][control]["grade"]) for r in batch])
            count = s["fixes"]+s["breaks"]
            s["prompt_p"] = binomtest(s["fixes"],count).pvalue if count else 1.
            if len(batch)==64:
                s.update(paired_clusters([(min(r["doc"],donors[r["doc"]]),
                                           r["arms"][name]["grade"]-r["arms"][control]["grade"]) for r in batch]))
            s["sparse"] = count<5
            paired[name+"_vs_"+control] = s
    return dict(prompts=len(batch),arms=arms,paired=paired,
                forwards=sum(r["forwards"] for r in batch),seconds=sum(r["seconds"] for r in batch))


def report(scope,jobs):
    wanted = {0} if scope=="first" else set(SHARDS)
    versions,shards,sources = set(),{},{}
    for path in sorted((RESULTS/"E11").glob("*/manifest.json")):
        m = json.loads(path.read_text())
        first = m["first"]
        if first not in wanted or (jobs and path.parent.name not in jobs):
            continue
        if m["state"]!="complete" or m["mode"]!="exposure" or first in shards:
            raise ValueError("Select unique complete attempts via --jobs")
        versions.add(m["fingerprint"])
        shards[first]=validate(path.parent,m)
        sources[path.parent.name]=m["outputs"]
    if set(shards)!=wanted or len(versions)!=1 or (jobs and set(jobs)!=set(sources)):
        raise ValueError("Missing or incompatible attempts")
    cohort = json.loads(COHORT.read_text())
    tables = {t:summarize([r for i in sorted(shards) for r in shards[i][t]],
                          {x["doc"]:x["donor"] for x in cohort[t]}) for t in TASKS}
    if scope=="full":
        primary = [tables[t]["paired"]["correct_4_vs_"+c] for t in TASKS for c in PRIMARY]
        last = 0.
        for i,s in enumerate(sorted(primary,key=lambda x:x["p"])):
            last = min(1.,max(last,s["p"]*(len(primary)-i)))
            s["holm_p"]=last
    return dict(scope=scope,inputs=sources,cohort=fingerprint(),fingerprint=versions.pop(),tasks=tables)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scope",choices=("first","full"))
    parser.add_argument("--jobs",nargs="+")
    args = parser.parse_args()
    result = report(args.scope,args.jobs)
    path = RESULTS/"reports"/"E11"/(args.scope+"-"+now().replace(":","-")+".json")
    path.parent.mkdir(parents=True,exist_ok=True)
    save(path,result)
    print(path)
    for t,d in result["tasks"].items():
        print(t,d["prompts"],d["arms"]["correct_4"],d["paired"]["correct_4_vs_base"])
