"""Run python -m counterfactual.analysis.timing first|full [--jobs job-ID-r0 ...]."""
import argparse
from collections import Counter, defaultdict
import json
import math
from statistics import mean

from .landscape import SHARDS, load, effects
from .runs import TASKS, RESULTS, digest, now, rows, save
from ..decoding.canvas import MASK, active, put
from ..decoding.timing import ARMS, integer_keys, initial, commit

CONTRASTS = (("forced","reference"), ("refresh","forced"), ("free","refresh"),
             ("free","reference"), ("swap","reference"), ("other","reference"),
             ("forced","other"))


def check_row(row, src):
    if any(row[k]!=src[k] for k in ("index","doc","task","prompt_hash")):
        raise ValueError("Mismatched prompt")
    nodes = row["nodes"]
    if row["calls"]!=len(nodes) or len(row["trials"])!=len(src["trials"]):
        raise ValueError("Wrong event or call count")
    seen, grades = {}, {}
    prefix = [MASK]*len(src["base"])
    offset = 0
    for t,orig in zip(row["trials"],src["trials"]):
        step = orig["step"]
        if (t["step"]!=step or t["quarter"]!=orig["quarter"] or set(t["arms"])!=set(ARMS)):
            raise ValueError("Mismatched sampled state")
        for f in src["frames"][offset:step]:
            prefix = put(prefix,integer_keys(f["B"]))
        offset = step
        frame = src["frames"][step]
        actions, other = initial(frame,orig,910000+src["index"]*1000+step)
        for arm,r in t["arms"].items():
            target = other if arm=="other" else frame["i"]
            if r["target"]!=target or integer_keys(r["initial"])!=actions[arm]:
                raise ValueError("Wrong initial edit")
            state = put(prefix,actions[arm])
            for j,entry in enumerate(r["trace"]):
                idx = entry["node"]
                if not 0<=idx<len(nodes):
                    raise ValueError("Invalid trace index")
                node = nodes[idx]
                if idx not in seen:
                    slots = active(state)
                    if (not slots or node["slots"]!=slots or sorted(node["rank"])!=slots
                            or any(len(node[k])!=len(slots) for k in ("ids","confidence","entropy"))
                            or not all(math.isfinite(x) for k in ("confidence","entropy") for x in node[k])):
                        raise ValueError("Invalid prediction record")
                    seen[idx]=state
                elif seen[idx]!=state:
                    raise ValueError("Inconsistent cached prefix")
                action = commit(node,target,actions["reference"],arm if j==0 else None)
                if integer_keys(entry["action"])!=action:
                    raise ValueError("Unexpected continuation")
                state = put(state,action)
            if (not r["trace"] or active(state) or state!=r["output"] or r["grade"] not in (0,1)
                    or grades.setdefault(tuple(state),r["grade"])!=r["grade"]):
                raise ValueError("Incomplete branch or inconsistent grade")
    if len(seen)!=len(nodes):
        raise ValueError("Unreferenced prediction")


def validate(folder, manifest, cohort=None):
    data, sources, fingerprint = cohort or load("full",None)
    first = manifest["first"]
    if (json.loads((folder/"reference.json").read_text())!=dict(inputs=sources,fingerprint=fingerprint)
            or manifest["count"]!=SHARDS[first]
            or set(folder.glob("*.jsonl"))!={folder/f"{t}.jsonl" for t in TASKS}):
        raise ValueError("Unexpected source or task coverage")
    result = {}
    for task in TASKS:
        path = folder/f"{task}.jsonl"
        if digest(path)!=manifest["outputs"][path.name]:
            raise ValueError("Changed output")
        result[task] = rows(path)
        for row,src in zip(result[task],data[task][first:first+SHARDS[first]],strict=True):
            check_row(row,src)
    return result


def propagation(nodes, ref, branch):
    # Equal offsets compare predictions before each subsequent commitment.
    first_change = rejoin = None
    changes = comparisons = 0
    entropy = {}
    for lag,(a,b) in enumerate(zip(ref["trace"],branch["trace"]),1):
        if a["node"]==b["node"]:
            rejoin = lag
            break
        left,right = nodes[a["node"]], nodes[b["node"]]
        x,y = [{k:(v,h) for k,v,h in zip(n["slots"],n["ids"],n["entropy"])} for n in (left,right)]
        common = x.keys() & y.keys()
        diff = sum(x[k][0]!=y[k][0] for k in common)
        if diff and first_change is None:
            first_change = lag
        if common:
            entropy[lag] = mean(y[k][1]-x[k][1] for k in common)
        comparisons += len(common)
        changes += diff
    return dict(first_flip=first_change,rejoin=rejoin,changed=changes,compared=comparisons,
                entropy_gap=entropy.get(1), entropy=entropy,final_equal=ref["output"]==branch["output"])


def summarize(pairs):
    contrasts = defaultdict(list)
    traces = defaultdict(list)
    drift = Counter()
    contrasts_changed = Counter()
    calls = seconds = 0
    for row,src in pairs:
        calls += row["calls"]
        seconds += row["seconds"]
        for t,old in zip(row["trials"],src["trials"],strict=True):
            arms = t["arms"]
            ref = arms["reference"]
            for name,key in (("reference",None),("free","delay"),("swap","swap")):
                output = src["base"] if key is None else old["outputs"][key]
                grade = src["base_grade"] if key is None else old["grades"][key]
                drift[name+"_tokens"] += int(arms[name]["output"]!=output)
                drift[name+"_grade"] += int(arms[name]["grade"]!=grade)
            for arm,control in CONTRASTS:
                left, right = arms[arm],arms[control]
                contrasts_changed[arm+"_vs_"+control] += int(
                    left["initial"]!=right["initial"] or
                    left["trace"][0]["action"]!=right["trace"][0]["action"])
                d = arms[arm]["grade"]-arms[control]["grade"]
                contrasts[arm+"_vs_"+control].append((row["index"],d))
            for arm in ARMS[1:]:
                outcome = {0:"same",1:"fix",-1:"break"}[arms[arm]["grade"]-ref["grade"]]
                traces[arm+"/"+outcome].append(propagation(row["nodes"],ref,arms[arm]))
    propagation_stats = {}
    for key,items in traces.items():
        def values(field):
            return [d[field] for d in items if d[field] is not None]
        by_lag = defaultdict(list)
        for item in items:
            for lag,value in item["entropy"].items():
                by_lag[lag].append(value)
        propagation_stats[key]=dict(events=len(items),
            entropy_by_lag={lag:dict(n=len(vals),gap=mean(vals)) for lag,vals in by_lag.items()}, first_flip=dict(Counter(values("first_flip"))),
            rejoin=dict(Counter(values("rejoin"))),same_final=sum(values("final_equal")),
            changed=sum(values("changed")),compared=sum(values("compared")),
            mean_initial_entropy_gap=mean(values("entropy_gap")) if values("entropy_gap") else None)
    return dict(prompts=len(pairs),calls=calls,seconds=seconds,replay_mismatches=drift,
                distinct_actions=contrasts_changed,
                effects={k:effects(v) for k,v in contrasts.items()},propagation=propagation_stats)


def report(scope,jobs):
    cohort = load("full",None)
    wanted = {0} if scope=="first" else set(SHARDS)
    versions, shards, inputs = set(), set(), {}
    tables = {task:[] for task in TASKS}
    for path in sorted((RESULTS/"E09ef").glob("*/manifest.json")):
        m = json.loads(path.read_text())
        first = m["first"]
        if first not in wanted or (jobs and path.parent.name not in jobs):
            continue
        if m["state"]!="complete" or m["mode"]!="timing" or first in shards:
            raise ValueError("Specify complete, unique attempts with --jobs")
        batch = validate(path.parent,m,cohort)
        versions.add(m["fingerprint"])
        inputs[path.parent.name]=m["outputs"]
        shards.add(first)
        for task in TASKS:
            tables[task].extend((r,cohort[0][task][r["index"]]) for r in batch[task])
    if shards!=wanted or len(versions)!=1 or (jobs and set(jobs)!=set(inputs)):
        raise ValueError("Missing shards, mixed versions or unknown jobs")
    return dict(inputs=inputs,reference=cohort[1],fingerprint=versions.pop(),
                tasks={t:summarize(pairs) for t,pairs in tables.items()})


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scope",choices=("first","full"))
    parser.add_argument("--jobs",nargs="+")
    args = parser.parse_args()
    result = report(args.scope,args.jobs)
    path = RESULTS/"reports"/"E09ef"/(args.scope+"-"+now().replace(":","-")+".json")
    path.parent.mkdir(parents=True,exist_ok=True)
    save(path,result)
    print(path)
    for task,table in result["tasks"].items():
        print(task,dict(table["replay_mismatches"]),table["effects"].get("forced_vs_reference"))
