"""One prospective delay per arm. CPU fixtures: python -m counterfactual.tests.validation."""
import random
import torch

from .canvas import MASK, STOP, active, order, put

ARMS = ("baseline","fixed","random","entropy")


def schedule(index,arm):
    rng = random.Random(910000+index)
    rank = rng.randrange(4)
    step = rng.choice((0,4,8,12))
    return (None if arm=="baseline" else step if arm=="random" else 4),rank


def generate(predict,size,index,arm):
    step,rank = schedule(index,arm)
    state = [MASK]*size
    pending = edit = None
    calls = 0
    while slots := active(state):
        p = predict(state,slots)
        ranked,tokens = order(p,slots,size)
        action = {k:tokens[k] for k in ranked[:4]}
        if pending is not None:
            i,v = pending
            others = [k for k in ranked if k!=i][:4]
            action = {i:v,**{k:tokens[k] for k in others}}
            pending = None
        elif calls==step and not STOP.intersection(action.values()):
            i = ranked[rank]
            if arm=="entropy":
                entropy = torch.special.entr(p).sum(-1).tolist()
                i = max(ranked[:4],key=lambda k:entropy[slots.index(k)])
            pending = i,action.pop(i)
            edit = dict(step=step,position=i,token=pending[1],rank=ranked.index(i))
        state = put(state,action)
        calls += 1
    if pending is not None:
        raise RuntimeError("Target never restored")
    return dict(output=state,edit=edit,calls=calls)
