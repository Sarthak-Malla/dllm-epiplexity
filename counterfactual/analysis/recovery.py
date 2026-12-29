"""CPU follow-up: python -m counterfactual.analysis.recovery from the worktree root."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from .landscape import ARMS, load
from .incremental import predict
from .runs import RESULTS, digest, now, save
from ..decoding.canvas import EOS


def prefix(tokens):
    return tokens[:tokens.index(EOS)] if EOS in tokens else tokens


def divergence(base, branch, target):
    """Compare aligned final slots. Count inserted or lost suffix positions once."""
    a, b = prefix(base), prefix(branch)
    n = min(len(a), len(b))
    end = max(len(a), len(b))
    boundary = (target//16+1)*16
    changes = [i for i in range(n) if a[i] != b[i]] + list(range(n,end))
    return dict(changed=bool(changes), slots=len(changes), length=len(a)!=len(b),
                target_visible=target<n, target_changed=target<n and a[target]!=b[target],
                later_visible=end>boundary, later=any(i>=boundary for i in changes),
                later_common=any(boundary<=i<n for i in changes))


def overlap(batch, baseline):
    docs, states = defaultdict(list), Counter()
    for r in batch:
        if r["base_grade"] != baseline:
            continue
        union = set()
        for t in r["trials"]:
            flips = [arm for arm in ARMS if t["grades"][arm] != baseline]
            if flips:
                states["+".join(flips)] += 1
                union.update(flips)
        docs["+".join(a for a in ARMS if a in union) or "none"].append(r["doc"])
    return dict(docs=docs, states=states)


def early(frames):
    if len(frames)<8:
        raise ValueError("Need eight reference steps")
    window = frames[:8]
    def features(m):
        return [mean(v for f in window for v in f[m][k] if v is not None)
                for k in ("confidence","entropy","margin","flips")]
    b = features("b")
    return b, b+features("a")+[mean(v for f in window for v in f["jsd"]),
                               mean(f["kind"]!="D0" for f in window)]


def losses(features, y, ids):
    # An all-zero column recovers the training-fold intercept.
    designs = [np.zeros((len(y),1)), *features]
    return np.array([(np.clip(predict(x,y,ids),0,1)-y)**2 for x in designs])


def score(batch, first):
    xs, labels, indices = [], [], []
    for r in batch:
        future = sorted((t for t in r["trials"] if t["step"]>=8), key=lambda t:t["step"])
        if not future:
            continue
        xs.append(early(r["frames"]))
        indices.append(r["index"])
        labels.append(int(any(g>r["base_grade"] for t in (future[:1] if first else future)
                              for g in t["grades"].values())))
    out = dict(prompts=len(labels), positive=sum(labels), excluded=len(batch)-len(labels))
    if min(sum(labels),len(labels)-sum(labels))<5:
        return dict(out,status="too few outcomes")
    features = [np.array(x) for x in zip(*xs)]
    ids, y = np.array(indices), np.array(labels)
    if min(np.bincount(ids%4,minlength=4))<2:
        return dict(out,status="too few prompts per fold")
    err = losses(features,y,ids)
    sensitivity = []
    for i in ids:
        keep = ids!=i
        _, b, ab = losses([x[keep] for x in features],y[keep],ids[keep]).mean(1)
        sensitivity.append(b-ab)
    return dict(out,status="exploratory", brier=dict(zip(("prevalence","B","AB"),err.mean(1))),
                fold_gain=[(err[1]-err[2])[ids%4==j].mean() for j in range(4)],
                deletion_range=[min(sensitivity),max(sensitivity)])


def analyze(batch):
    groups = defaultdict(list)
    flipped = defaultdict(set)
    diversity = Counter()
    for r in batch:
        for t in r["trials"]:
            f = r["frames"][t["step"]]
            diversity[str(len({tuple(prefix(t["outputs"][arm])) for arm in ARMS}))] += 1
            for arm in ARMS:
                d = divergence(r["base"],t["outputs"][arm],f["i"])
                if not d["changed"] and t["grades"][arm]!=r["base_grade"]:
                    raise ValueError("Inconsistent grades for identical prefixes")
                outcome = {0:"same",1:"fix",-1:"break"}[t["grades"][arm]-r["base_grade"]]
                if outcome != "same":
                    flipped[outcome].add(r["doc"])
                    if d["target_visible"] and not d["target_changed"]:
                        flipped[outcome+"_target_retained"].add(r["doc"])
                for group in (arm, outcome, "all",arm+"/"+outcome):
                    groups[group].append(d)
    propagation = {k:dict(events=len(v), median_slots=float(np.median([d["slots"] for d in v])),
                          **{key:sum(d[key] for d in v) for key in v[0] if key!="slots"})
                   for k,v in groups.items()}
    return dict(distinct_branch_outputs=diversity,flipped_docs={k:sorted(v) for k,v in flipped.items()},
                fixes=overlap(batch,0), breaks=overlap(batch,1), propagation=propagation,
                prediction={name:score(rows,first) for name,rows,first in (
                    ("failures",[r for r in batch if not r["base_grade"]],False),
                    ("all",batch,False),("first_only",batch,True))})


if __name__ == "__main__":
    data, sources, version = load("full", None)
    stamp = now()
    output = RESULTS/"reports"/"E09"/("recovery-"+stamp.replace(":","-")+".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    save(output,dict(created=stamp,inputs=sources,fingerprint=version,analysis=digest(Path(__file__)),
                     tasks={k:analyze(v) for k,v in data.items()}))
    print(output)
