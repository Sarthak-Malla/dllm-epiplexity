"""Shared-state proposals. Run python -m counterfactual.tests.diagnostic."""
import random

import torch

from .canvas import STOP, order


def classify(x, y):
    different = any(x[k] != y[k] for k in x.keys() & y.keys())
    return "D" + str(int(x.keys() != y.keys()) + 2 * int(different))


def frame(a, b, slots, size, previous, seed):
    ao, at = order(a, slots, size)
    bo, bt = order(b, slots, size)
    x = {i: at[i] for i in ao[:4]}
    y = {i: bt[i] for i in bo[:4]}
    kind = classify(x, y)
    edits = [v for u, w in ((x,y),(y,x)) for i,v in u.items() if w.get(i) != v]
    info = dict(kind=kind, A=x, B=y, terminal_only=bool(edits) and all(v in STOP for v in edits),
                terminal_involved=any(v in STOP for v in edits),
                outside_disputes=sum(at[k] != bt[k] for k in slots if k not in y))
    ent = lambda p: torch.special.entr(p).sum(-1)
    ea, eb = ent(a), ent(b)
    js = ent((a+b)/2) - (ea+eb)/2
    info["slots"] = slots
    info["jsd"] = js.tolist()
    for label, p, e, tokens in (("a",a,ea,at),("b",b,eb,bt)):
        top = p.topk(2).values
        info[label] = dict(ids=list(tokens.values()), entropy=e.tolist(), confidence=top[:,0].tolist(),
                           margin=(top[:,0]-top[:,1]).tolist(),
                           flips=[int(previous[label][k]!=v) if k in previous[label] else None
                                  for k,v in tokens.items()])
        previous[label] = tokens
    valid = lambda k: at[k] not in STOP and bt[k] not in STOP
    candidates = [k for k in y if valid(k) and
                  (k not in x if kind == "D1" else k in x and at[k]!=bt[k])]
    outside = [k for k in bo[4:] if valid(k)]
    if kind == "D0" or not candidates or not outside:
        return info, None
    i = candidates[-1]
    j = next(k for k in ao if k in outside)
    r = random.Random(seed).choice(outside)
    common = {k:v for k,v in y.items() if k != i}
    fo, ft = order((a+b)/2, slots, size)
    acts = dict(delay=common, random={**common, r:bt[r]}, b_self={**common, outside[0]:bt[outside[0]]},
                position={**common, j:bt[j]}, context={**common, j:at[j]},
                pool={k:ft[k] for k in fo[:4]})
    if at[i] != bt[i]:
        acts["direct"] = {**common, i:at[i]}
    info.update(i=i,j=j,ai=at[i],bi=bt[i],aj=at[j],bj=bt[j])
    return info, acts
