"""CPU analysis from the worktree root: python -m counterfactual.analysis.conditional E07_ATTEMPT."""
import argparse
from itertools import combinations
from math import comb
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import rankdata

from .complement import references, verified
from .runs import digest, now, save

WINDOWS = {"early": slice(8), "next": slice(8,16), "full": slice(None)}
SIGNED = ("confidence", "margin", "entropy", "stability")


def features(frames):
    clean = [f for f in frames if not f["terminal_involved"]]
    adjacent = [(a,b) for a,b in zip(frames, frames[1:])
                if not a["terminal_involved"] and not b["terminal_involved"]]
    values = dict(disagreement=mean(f["kind"] != "D0" for f in clean),
                  consecutive=mean(a["kind"] != "D0" and b["kind"] != "D0" for a,b in adjacent),
                  js=mean(v for f in clean for v in f["jsd"]))
    for name in SIGNED:
        key = "flips" if name == "stability" else name
        source = [b for _,b in adjacent] if key == "flips" else clean
        gap = mean(a-b for f in source for a,b in zip(f["a"][key], f["b"][key], strict=True)
                   if a is not None and b is not None)
        values[name] = -gap if key in ("entropy","flips") else gap
    return values


def ranks(x, labels):
    # Average ranks give half credit for tied cross-group pairs.
    k, n = sum(labels), len(labels)
    def auc(mask):
        return (mask @ rankdata(x, axis=0)-k*(k+1)/2)/(k*(n-k))
    observed = auc(labels)
    if comb(n,k) > 100000:
        raise ValueError("Too many exact permutations for this small-cohort analysis")
    masks = np.zeros((comb(n,k),n))
    for mask, idx in zip(masks,combinations(range(n),k)):
        mask[list(idx)] = 1
    null = abs(auc(masks)-.5)
    delta = abs(observed-.5)-1e-12
    pairs = x[labels.astype(bool),None,:]-x[~labels.astype(bool)][None,:,:]
    wins = (np.sign(pairs)+1)/2
    loo = np.array([np.delete(wins,i,axis).mean((0,1)) for axis in (0,1)
                    for i in range(wins.shape[axis])])
    return zip(observed, (null>=delta).mean(0), (null.max(1)[:,None]>=delta).mean(0),
               loo.min(0), loo.max(0))


def audit(batch, table):
    prompts, events = [], []
    group = {doc:key for key,docs in table["docs"].items() for doc in docs}
    for row in batch:
        doc = row["doc"]
        values = {w+"."+key:v for w,s in WINDOWS.items()
                  for key,v in features(row["frames"][s]).items()}
        prompts.append(dict(doc=doc, group=group[doc], values=values))
        for t in row["trials"]:
            grades = t["grades"]
            if grades["context"] != row["base_grade"]:
                events.append(dict(doc=doc, group=group[doc], step=t["step"],
                                   base=row["base_grade"], grades=grades))
    discordant = [p for p in prompts if p["group"].endswith("_only")]
    labels = np.array([int(p["group"]=="a_only") for p in discordant])
    x = np.array([list(p["values"].values()) for p in discordant])
    if not np.isfinite(x).all() or min(sum(labels),len(labels)-sum(labels)) < 2:
        raise ValueError("Need finite features and two or more prompts per group")
    stats = {}
    for i,(key,result) in enumerate(zip(prompts[0]["values"],ranks(x,labels))):
        entry = dict(zip(("auc","p","p_max","loo_min","loo_max"), result))
        entry.update(a_only_mean=x[labels==1,i].mean(), b_only_mean=x[labels==0,i].mean())
        if key.split(".")[1] in SIGNED:
            pick = x[:,i] > 0
            entry.update(pick_a_discordant=int(pick.sum()),
                         pick_a_all=sum(p["values"][key]>0 for p in prompts), correct=table["counts"]["both"]+int((pick==labels).sum()),
                         fixes=int(labels[pick].sum()), breaks=int((1-labels[pick]).sum()))
        stats[key] = entry
    return dict(counts=table["counts"], stats=stats, context_changes=events, prompts=prompts,
                trials=sum(len(r["trials"]) for r in batch))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder.resolve()
    summary = verified(folder)
    root = folder.parents[1]
    data = references(root, summary["reference"])
    stamp = now()
    output = root/"reports"/"E08"/(stamp.replace(":","-")+".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    tasks = {task:audit(batch, summary["tasks"][task]) for task,batch in data.items()}
    save(output,dict(created=stamp, source=str(folder), sha256=digest(folder/"summary.json"),
                     analysis=digest(Path(__file__)), tasks=tasks))
    print(output)


if __name__ == "__main__":
    main()
