"""CPU descriptive analysis: python -m counterfactual.analysis.influence."""
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from .landscape import load, SHARDS
from .timing import validate
from .runs import RESULTS, TASKS, now, save, digest, json


def immediate(nodes, ref, arm):
    def slots(branch):
        node = nodes[branch["trace"][0]["node"]]
        return dict(zip(node["slots"],zip(node["ids"],node["entropy"],node["confidence"])))
    x,y = slots(ref),slots(arm)
    if set(y)!=set(x)|{arm["target"]}:
        raise ValueError("Unmatched comparison")
    return [(abs(k-arm["target"]),int(y[k][0]!=v),y[k][1]-h,y[k][2]-p)
            for k,(v,h,p) in x.items()]


def stats(items):
    groups = defaultdict(list)
    for doc,values in items:
        groups[doc].append(np.mean(values,axis=0))
    x = np.array([np.mean(v,axis=0) for v in groups.values()])
    samples = np.random.default_rng(909).integers(len(x),size=(3000,len(x)))
    lo,hi = np.quantile(x[samples].mean(axis=1),[.025,.975],axis=0)
    return dict(events=len(items),prompts=len(x),**{key:[avg,a,b] for key,avg,a,b in
                zip(("flip","entropy","confidence"),x.mean(0),lo,hi)})


def analyze(batch):
    subsets = defaultdict(list)
    concordance = []
    for r in batch:
        for t in r["trials"]:
            a = t["arms"]
            ref = a["reference"]
            gaps = []
            for name in ("forced","other"):
                d = immediate(r["nodes"],ref,a[name])
                gaps.append(mean(v[2] for v in d))
                result = {0:"same",1:"fix",-1:"break"}[a[name]["grade"]-ref["grade"]]
                for key in ("all",result,"near","far"):
                    vals = [v[1:] for v in d if key not in ("near","far") or (v[0]<=4)==(key=="near")]
                    if vals:
                        subsets[name+"/"+key].append((r["doc"],vals))
                if result=="break" and not (name=="forced" and r["task"]=="gsm8k" and r["doc"]==519 and t["step"]==5):
                    subsets[name+"/break_no_format"].append((r["doc"],[v[1:] for v in d]))
            concordance.append(int(np.sign(gaps[0])==np.sign(gaps[1])))
    return dict(same_entropy_sign=sum(concordance),states=len(concordance),
                groups={k:stats(v) for k,v in subsets.items()})


def main():
    cohort = load("full",None)
    batches = {t:[] for t in TASKS}
    sources, starts, versions = {},set(),set()
    for path in sorted((RESULTS/"E09ef").glob("*/manifest.json")):
        m = json.loads(path.read_text())
        if m["state"]!="complete" or m["first"] in starts or m["mode"]!="timing":
            raise ValueError("Incomplete or duplicate timing shard")
        starts.add(m["first"])
        versions.add(m["fingerprint"])
        sources[path.parent.name]=m["outputs"]
        for task,batch in validate(path.parent,m,cohort).items():
            batches[task].extend(batch)
    if starts!=set(SHARDS) or len(versions)!=1:
        raise ValueError("Missing or incompatible timing shards")
    stamp = now()
    out = RESULTS/"reports"/"E09g"/(stamp.replace(":","-")+".json")
    out.parent.mkdir(parents=True,exist_ok=True)
    save(out,dict(inputs=sources,reference=cohort[1],fingerprint=versions.pop(),created=stamp,
                  analysis=digest(Path(__file__)), tasks={t:analyze(rs) for t,rs in batches.items()}))
    print(out)


if __name__=="__main__":
    main()
